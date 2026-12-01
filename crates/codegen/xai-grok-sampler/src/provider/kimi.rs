//! Kimi Platform (`api.moonshot.{ai,cn}`) and Kimi Code
//! (`api.kimi.{com,ai}/coding`) transport policy.

use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::Value;
use xai_grok_sampling_types::messages::{
    CacheControl, ContentBlock, MessageContent, MessagesRequest, SystemParam, ThinkingConfig,
    ToolResultContent,
};
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ModelProvider, ReasoningEffort, decode_reasoning_origin_id,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, ResponsesRequestPolicy, backfill_missing_reasoning_content,
    ensure_reasoning_object, strip_unsigned_anthropic_thinking_blocks,
};

#[derive(Debug)]
pub struct KimiProvider;

impl ProviderAdapter for KimiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Kimi
    }

    /// Supply `anthropic-version` on Kimi's Anthropic-compatible Messages
    /// endpoints (`/anthropic/v1/messages` on Platform, `/coding/v1/messages`
    /// on Code) without overwriting an explicitly pinned `extra_headers` value.
    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);
        if config.api_backend != ApiBackend::Messages {
            return;
        }
        headers
            .entry("anthropic-version")
            .or_insert_with(|| HeaderValue::from_static(ANTHROPIC_VERSION));
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        // Kimi's reasoning and coding models own their sampling policy.
        // Moonshot documents temperature/top_p/penalties as fixed (non-default
        // values trigger HTTP 400 invalid_request_error), and Grok-internal
        // `service_tier` is unsupported.
        request.temperature = None;
        request.top_p = None;
        request.frequency_penalty = None;
        request.presence_penalty = None;
        request.service_tier = None;

        // K3 / K3.1 Pro / K2.8 do not accept a `thinking` object (and Z AI's
        // `clear_thinking` schema must never reach Moonshot/Kimi).
        request.thinking = None;

        // Moonshot deprecates `max_tokens` on Chat Completions in favor of
        // `max_completion_tokens`, which budgets reasoning + output tokens.
        if let Some(max_tokens) = request.max_tokens.take() {
            request.max_completion_tokens.get_or_insert(max_tokens);
        }

        // Normalize `reasoning_effort` onto Kimi's `low | high | max` set and
        // never transmit `"none"` / `"off"` (HTTP 400 on K3.1 Pro or silent
        // non-thinking downgrade on K3). Legacy/fixed-effort models omit it.
        if model_supports_reasoning_effort(request.model.as_deref()) {
            request.reasoning_effort = request
                .reasoning_effort
                .and_then(normalize_kimi_reasoning_effort);
        } else {
            request.reasoning_effort = None;
        }

        // Preserve non-empty `prompt_cache_key` (required for reliable Kimi
        // Code cache hit rates) and fall back to session/affinity metadata.
        request.prompt_cache_key = request
            .prompt_cache_key
            .take()
            .filter(|key| !key.trim().is_empty())
            .or_else(|| {
                request
                    .x_grok_cache_affinity_id
                    .as_deref()
                    .or(request.x_grok_session_id.as_deref())
                    .filter(|key| !key.trim().is_empty())
                    .map(str::to_owned)
            });

        // Validate/normalize explicit `prompt_cache_options`
        // (`{"mode": "implicit", "ttl": "5m" | "1h"}`).
        request.prompt_cache_options = request
            .prompt_cache_options
            .as_ref()
            .and_then(normalize_kimi_prompt_cache_options);

        // Strip Open Grok internal per-message `model_id` and backfill missing
        // `reasoning_content` on replayed assistant tool-call turns after a
        // cross-provider model swap (preventing HTTP 400 on Kimi Code).
        for message in &mut request.messages {
            message.model_id = None;
        }
        backfill_missing_reasoning_content(request);
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        patch_kimi_responses_request(request_body, policy);
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        strip_unsigned_anthropic_thinking_blocks(request);

        // Kimi owns sampling parameters on thinking/coding models, and
        // Anthropic-compatible Messages rejects temperature/top_p with
        // thinking enabled.
        request.temperature = None;
        request.top_p = None;
        request.top_k = None;
        // Kimi does not support Anthropic server-side context compaction.
        request.context_management = None;

        // Never request disabled thinking on Kimi (400 on K3.1 Pro, silent
        // non-thinking downgrade on K3), and clear `thinking` on K3/K3.1/K2.8
        // where thinking is always-on and controlled via `output_config.effort`.
        if matches!(request.thinking, Some(ThinkingConfig::Disabled))
            || is_always_on_k3_family(&request.model)
        {
            request.thinking = None;
        }

        // Normalize `output_config.effort` onto Kimi's `low | high | max` set.
        if let Some(output_config) = request.output_config.as_mut() {
            if model_supports_reasoning_effort(Some(&request.model)) {
                output_config.effort = output_config
                    .effort
                    .as_deref()
                    .and_then(normalize_kimi_effort_str)
                    .map(str::to_owned);
            } else {
                output_config.effort = None;
            }
            if output_config.effort.is_none() && output_config.format.is_none() {
                request.output_config = None;
            }
        }

        // Kimi Messages reads top-level `cache_control` (`5m` | `1h`) and
        // ignores nested per-block `cache_control` markers. Strip nested
        // breakpoints and ensure top-level ephemeral cache control is valid.
        let nested_ttl = strip_nested_messages_cache_control(request);
        let ttl = request
            .cache_control
            .as_ref()
            .and_then(|cc| cc.ttl.as_deref())
            .and_then(normalize_kimi_cache_ttl)
            .or(nested_ttl)
            .unwrap_or("5m");
        request.cache_control = Some(CacheControl::ephemeral_with_ttl(ttl));
    }
}

/// Normalize Open Grok's effort ladder onto Kimi's documented
/// `low | high | max` set. `ReasoningEffort::None` maps to `None` (omit) so we
/// never emit `"none"` / `"off"`, which triggers HTTP 400 on K3.1 Pro or a
/// silent non-thinking downgrade on K3.
fn normalize_kimi_reasoning_effort(effort: ReasoningEffort) -> Option<ReasoningEffort> {
    match effort {
        ReasoningEffort::None => None,
        ReasoningEffort::Minimal | ReasoningEffort::Low => Some(ReasoningEffort::Low),
        ReasoningEffort::Medium | ReasoningEffort::High => Some(ReasoningEffort::High),
        ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra => {
            Some(ReasoningEffort::Max)
        }
    }
}

fn normalize_kimi_effort_str(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" | "minimal" | "minimum" | "light" => Some("low"),
        "high" | "medium" => Some("high"),
        "max" | "xhigh" | "ultra" => Some("max"),
        _ => None,
    }
}

/// Whether this Kimi model accepts `reasoning_effort` / `reasoning.effort`.
///
/// K3, K3.1 Pro, and K2.8 Preview (`kimi-for-coding`) accept `low | high | max`.
/// Legacy K2.x (`kimi-k2.6`, `kimi-k2.7*`, `kimi-k2*`, `moonshot-v1*`) and
/// `kimi-for-coding-highspeed` (K2.7 Code Highspeed) do not accept effort levels.
fn model_supports_reasoning_effort(model: Option<&str>) -> bool {
    let Some(model) = model.map(|value| value.trim().to_ascii_lowercase()) else {
        return true;
    };
    if model.is_empty() {
        return true;
    }
    let unsupported = model == "kimi-for-coding-highspeed"
        || model.starts_with("kimi-for-coding-highspeed-")
        || model.starts_with("kimi-k2.7")
        || model.starts_with("kimi-k2.6")
        || model.starts_with("kimi-k2.5")
        || model.starts_with("kimi-k2-")
        || model == "kimi-k2"
        || model.starts_with("moonshot-v1");
    !unsupported
}

/// Whether `model` belongs to Kimi's always-on-thinking K3 / K3.1 / K2.8
/// coding lineup where `thinking` parameters are unsupported.
fn is_always_on_k3_family(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.starts_with("kimi-k3")
        || lower == "k3"
        || lower.starts_with("k3-")
        || lower.starts_with("k3.")
        || lower.starts_with("kimi-for-coding")
}

fn normalize_kimi_cache_ttl(ttl: &str) -> Option<&'static str> {
    match ttl.trim().to_ascii_lowercase().as_str() {
        "5m" => Some("5m"),
        "1h" => Some("1h"),
        _ => None,
    }
}

fn normalize_kimi_prompt_cache_options(value: &Value) -> Option<Value> {
    let obj = value.as_object()?;
    let mode = obj
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("implicit")
        .trim();
    if !mode.eq_ignore_ascii_case("implicit") {
        return None;
    }
    let ttl = match obj.get("ttl") {
        None | Some(Value::Null) => "5m",
        Some(raw) => normalize_kimi_cache_ttl(raw.as_str()?)?,
    };
    Some(serde_json::json!({
        "mode": "implicit",
        "ttl": ttl,
    }))
}

fn strip_nested_content_block_cache_control(blocks: &mut [ContentBlock]) -> Option<&'static str> {
    let mut found_ttl = None;
    for block in blocks {
        match block {
            ContentBlock::Text { cache_control, .. }
            | ContentBlock::Image { cache_control, .. }
            | ContentBlock::Document { cache_control, .. }
            | ContentBlock::ToolUse { cache_control, .. } => {
                if let Some(ttl) = cache_control
                    .take()
                    .and_then(|cc| cc.ttl)
                    .and_then(|ttl| normalize_kimi_cache_ttl(&ttl))
                {
                    found_ttl = Some(ttl);
                }
            }
            ContentBlock::ToolResult {
                cache_control,
                content,
                ..
            } => {
                if let Some(ttl) = cache_control
                    .take()
                    .and_then(|cc| cc.ttl)
                    .and_then(|ttl| normalize_kimi_cache_ttl(&ttl))
                {
                    found_ttl = Some(ttl);
                }
                if let ToolResultContent::Blocks(nested) = content
                    && let Some(ttl) = strip_nested_content_block_cache_control(nested)
                {
                    found_ttl = Some(ttl);
                }
            }
            ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ServerToolUse { .. }
            | ContentBlock::WebSearchToolResult { .. }
            | ContentBlock::ToolSearchToolResult { .. }
            | ContentBlock::Compaction { .. }
            | ContentBlock::Unknown => {}
        }
    }
    found_ttl
}

fn strip_nested_messages_cache_control(request: &mut MessagesRequest) -> Option<&'static str> {
    let mut found_ttl = None;
    if let Some(SystemParam::Blocks(blocks)) = request.system.as_mut() {
        for block in blocks {
            if let Some(ttl) = block
                .cache_control
                .take()
                .and_then(|cc| cc.ttl)
                .and_then(|ttl| normalize_kimi_cache_ttl(&ttl))
            {
                found_ttl = Some(ttl);
            }
        }
    }
    if let Some(tools) = request.tools.as_mut() {
        for tool in tools {
            if let Some(ttl) = tool
                .cache_control
                .take()
                .and_then(|cc| cc.ttl)
                .and_then(|ttl| normalize_kimi_cache_ttl(&ttl))
            {
                found_ttl = Some(ttl);
            }
        }
    }
    for message in &mut request.messages {
        if let MessageContent::Blocks(blocks) = &mut message.content
            && let Some(ttl) = strip_nested_content_block_cache_control(blocks)
        {
            found_ttl = Some(ttl);
        }
    }
    found_ttl
}

/// Shape a Responses API request for Kimi Platform & Kimi Code
/// (`ResponsesDialect::Kimi`).
///
/// Kimi Responses is strictly stateless (`store: false`), owns sampling
/// parameters on K3 / K3.1 Pro, supports `prompt_cache_key` +
/// `prompt_cache_options`, bare hosted `web_search`, and freeform
/// `apply_patch` (`type: "custom", name: "apply_patch"`), while keeping Code
/// Mode `exec` on `FunctionEnvelope`.
pub(crate) fn patch_kimi_responses_request(
    request_body: &mut Value,
    policy: ResponsesRequestPolicy,
) {
    let effective_effort: Option<&'static str>;
    let effective_summary = policy
        .reasoning_summary
        .and_then(|summary| summary.wire_value());

    {
        let Some(body) = request_body.as_object_mut() else {
            return;
        };

        for field in [
            "background",
            "client_metadata",
            "context_management",
            "conversation",
            "metadata",
            "previous_response_id",
            "prompt",
            "prompt_cache_retention",
            "safety_identifier",
            "service_tier",
            "stream_options",
            "temperature",
            "top_p",
            "truncation",
        ] {
            body.remove(field);
        }

        // Kimi Responses is strictly stateless.
        body.insert("store".to_owned(), Value::Bool(false));

        // Remove OpenAI/Codex-only `text.verbosity`; drop empty `text` object.
        if let Some(text) = body.get_mut("text").and_then(Value::as_object_mut) {
            text.remove("verbosity");
        }
        if body
            .get("text")
            .and_then(Value::as_object)
            .is_some_and(serde_json::Map::is_empty)
        {
            body.remove("text");
        }

        // Keep non-empty `prompt_cache_key`; strip null or blank keys.
        let valid_cache_key = body
            .get("prompt_cache_key")
            .and_then(Value::as_str)
            .is_some_and(|key| !key.trim().is_empty());
        if !valid_cache_key {
            body.remove("prompt_cache_key");
        }

        // Normalize explicit `prompt_cache_options` or derive from model
        // `wire_capabilities.prompt_cache_ttl` (`"5m"` | `"1h"`).
        let normalized_cache_options = body
            .get("prompt_cache_options")
            .and_then(normalize_kimi_prompt_cache_options)
            .or_else(|| {
                policy
                    .wire_capabilities
                    .prompt_cache_ttl
                    .as_deref()
                    .and_then(normalize_kimi_cache_ttl)
                    .map(|ttl| serde_json::json!({ "mode": "implicit", "ttl": ttl }))
            });
        match normalized_cache_options {
            Some(options) => {
                body.insert("prompt_cache_options".to_owned(), options);
            }
            None => {
                body.remove("prompt_cache_options");
            }
        }

        // Keep bare `{"type": "web_search"}` (no Codex `external_web_access`),
        // freeform `apply_patch`, and function/namespace tools intact.
        let has_tools_array = body.get("tools").and_then(Value::as_array).is_some();
        let mut has_native_web_search = false;
        if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
            for tool in tools.iter_mut() {
                if tool.get("type").and_then(Value::as_str) == Some("web_search") {
                    has_native_web_search = true;
                    if let Some(obj) = tool.as_object_mut() {
                        obj.remove("external_web_access");
                    }
                }
            }
        }

        // When client tools replace native `web_search` (e.g. xAI or Perplexity),
        // prune stale `web_search_call.action.sources` from `include`.
        if let Some(include) = body.get_mut("include").and_then(Value::as_array_mut)
            && has_tools_array
            && !has_native_web_search
        {
            include.retain(|entry| entry.as_str() != Some("web_search_call.action.sources"));
        }
        if body
            .get("include")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
        {
            body.remove("include");
        }

        // Defense-in-depth: strip foreign `encrypted_content` on replayed
        // `reasoning` input items via `__og_origin__` provenance.
        strip_foreign_kimi_responses_reasoning(body);

        let model = body.get("model").and_then(Value::as_str);
        effective_effort = if !model_supports_reasoning_effort(model) {
            None
        } else if let Some(local_effort) = policy.local_effort {
            normalize_kimi_reasoning_effort(local_effort).map(ReasoningEffort::as_str)
        } else {
            body.get("reasoning")
                .and_then(|reasoning| reasoning.get("effort"))
                .and_then(Value::as_str)
                .and_then(normalize_kimi_effort_str)
        };
    }

    if effective_effort.is_some() || effective_summary.is_some() {
        ensure_reasoning_object(request_body);
    }
    if let Some(reasoning) = request_body
        .get_mut("reasoning")
        .and_then(Value::as_object_mut)
    {
        match effective_effort {
            Some(effort) => {
                reasoning.insert("effort".to_owned(), Value::String(effort.to_owned()));
            }
            None => {
                reasoning.remove("effort");
            }
        }
        match effective_summary {
            Some(summary) => {
                reasoning.insert("summary".to_owned(), Value::String(summary.to_owned()));
            }
            None => {
                reasoning.remove("summary");
            }
        }
    }
    if request_body
        .get("reasoning")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
        && let Some(body) = request_body.as_object_mut()
    {
        body.remove("reasoning");
    }
}

fn strip_foreign_kimi_responses_reasoning(body: &mut serde_json::Map<String, Value>) {
    let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    let mut sanitized = Vec::with_capacity(input.len());
    for mut item in std::mem::take(input) {
        if item.get("type").and_then(Value::as_str) != Some("reasoning") {
            sanitized.push(item);
            continue;
        }
        let Some(obj) = item.as_object_mut() else {
            sanitized.push(item);
            continue;
        };
        let encoded_id = obj
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let (origin_provider, origin_backend, raw_id) = decode_reasoning_origin_id(&encoded_id);
        let foreign_provider =
            origin_provider.is_some_and(|provider| provider != ModelProvider::Kimi);
        let foreign_backend =
            origin_backend.is_some_and(|backend| backend != ApiBackend::Responses);
        let legacy_xai_tco = origin_provider.is_none() && raw_id.starts_with("tco_");

        if foreign_provider || foreign_backend || legacy_xai_tco {
            obj.remove("encrypted_content");
            obj.remove("id");
            let has_visible_summary = obj
                .get("summary")
                .and_then(Value::as_array)
                .is_some_and(|summary| !summary.is_empty());
            let has_visible_content = match obj.get("content") {
                Some(Value::Array(parts)) => !parts.is_empty(),
                Some(Value::String(text)) => !text.is_empty(),
                _ => false,
            };
            if !has_visible_summary && !has_visible_content {
                continue;
            }
        } else if origin_provider.is_some() {
            // Unwrap Kimi's own `__og_origin__:kimi:responses:<raw_id>` so the
            // wire sees only Moonshot's item id while keeping `encrypted_content`.
            if raw_id.is_empty() {
                obj.remove("id");
            } else {
                obj.insert("id".to_owned(), Value::String(raw_id.to_owned()));
            }
        }
        sanitized.push(item);
    }
    *input = sanitized;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::messages::{
        Message, MessageRole, OutputConfig, TextBlock, ThinkingDisplay, ToolParam,
    };
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest};
    use xai_grok_sampling_types::{
        ChatThinkingMode, ModelWireCapabilities, ReasoningSummary, encode_reasoning_origin_id,
    };

    #[test]
    fn kimi_omits_sampling_parameters_owned_by_the_model() {
        let mut request = ChatCompletionRequest::new("kimi-k3", Vec::new());
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.frequency_penalty = Some(0.2);
        request.presence_penalty = Some(0.3);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());

        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut request);

        assert_eq!(request.temperature, None);
        assert_eq!(request.top_p, None);
        assert_eq!(request.frequency_penalty, None);
        assert_eq!(request.presence_penalty, None);
        assert_eq!(request.service_tier, None);
        assert_eq!(request.thinking, None);
    }

    #[test]
    fn kimi_chat_normalizes_effort_migrates_max_tokens_and_strips_legacy_effort() {
        for (input, expected) in [
            (ReasoningEffort::None, None),
            (ReasoningEffort::Minimal, Some(ReasoningEffort::Low)),
            (ReasoningEffort::Low, Some(ReasoningEffort::Low)),
            (ReasoningEffort::Medium, Some(ReasoningEffort::High)),
            (ReasoningEffort::High, Some(ReasoningEffort::High)),
            (ReasoningEffort::Xhigh, Some(ReasoningEffort::Max)),
            (ReasoningEffort::Max, Some(ReasoningEffort::Max)),
            (ReasoningEffort::Ultra, Some(ReasoningEffort::Max)),
        ] {
            let mut request = ChatCompletionRequest::new("k3.1-pro", Vec::new());
            request.reasoning_effort = Some(input);
            request.max_tokens = Some(131_072);

            provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut request);

            assert_eq!(request.reasoning_effort, expected, "input={input:?}");
            assert_eq!(request.max_tokens, None);
            assert_eq!(request.max_completion_tokens, Some(131_072));
        }

        // Explicit `max_completion_tokens` wins over `max_tokens`, and `max_tokens` is still cleared.
        let mut explicit_cap = ChatCompletionRequest::new("kimi-k3.1-pro", Vec::new());
        explicit_cap.max_tokens = Some(4_096);
        explicit_cap.max_completion_tokens = Some(65_536);
        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut explicit_cap);
        assert_eq!(explicit_cap.max_tokens, None);
        assert_eq!(explicit_cap.max_completion_tokens, Some(65_536));

        // Models without effort control drop `reasoning_effort`.
        for legacy_model in [
            "kimi-for-coding-highspeed",
            "kimi-k2.7-code",
            "kimi-k2.7-code-highspeed",
            "kimi-k2.6",
            "moonshot-v1-128k",
        ] {
            let mut request = ChatCompletionRequest::new(legacy_model, Vec::new());
            request.reasoning_effort = Some(ReasoningEffort::High);
            provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut request);
            assert_eq!(
                request.reasoning_effort, None,
                "{legacy_model} must omit reasoning_effort"
            );
        }
    }

    #[test]
    fn kimi_chat_preserves_cache_key_and_validates_cache_options() {
        let mut request = ChatCompletionRequest::new("k3.1-pro", Vec::new());
        request.x_grok_session_id = Some("sess-fallback".to_owned());
        request.x_grok_cache_affinity_id = Some("sess-affinity".to_owned());
        request.prompt_cache_options = Some(serde_json::json!({"ttl": "1h"}));

        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut request);

        assert_eq!(request.prompt_cache_key.as_deref(), Some("sess-affinity"));
        assert_eq!(
            request.prompt_cache_options,
            Some(serde_json::json!({"mode": "implicit", "ttl": "1h"}))
        );

        // Explicit key wins; unsupported TTL (e.g. "24h") fails closed to omitted.
        let mut invalid_opts = ChatCompletionRequest::new("kimi-k3.1-pro", Vec::new());
        invalid_opts.prompt_cache_key = Some("explicit-key".to_owned());
        invalid_opts.prompt_cache_options =
            Some(serde_json::json!({"mode": "implicit", "ttl": "24h"}));
        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut invalid_opts);
        assert_eq!(
            invalid_opts.prompt_cache_key.as_deref(),
            Some("explicit-key")
        );
        assert_eq!(invalid_opts.prompt_cache_options, None);

        // Blank cache key falls back cleanly to None when no session affinity exists.
        let mut blank_key = ChatCompletionRequest::new("kimi-k3", Vec::new());
        blank_key.prompt_cache_key = Some("   ".to_owned());
        blank_key.prompt_cache_options = Some(serde_json::json!({"mode": "explicit", "ttl": "5m"}));
        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut blank_key);
        assert_eq!(blank_key.prompt_cache_key, None);
        assert_eq!(blank_key.prompt_cache_options, None);
    }

    #[test]
    fn kimi_chat_preserves_native_thinking_and_backfills_cross_provider_tool_calls() {
        let mut native_tool_turn =
            ChatRequestMessage::assistant("", "k3.1-pro", Some("native kimi reasoning".to_owned()));
        native_tool_turn
            .tool_calls
            .push(ToolCallRequest::function("read_file", r#"{"path":"a.rs"}"#).with_id("call_1"));

        let mut foreign_tool_turn = ChatRequestMessage::assistant("", "gpt-5.4", None);
        foreign_tool_turn
            .tool_calls
            .push(ToolCallRequest::function("read_file", r#"{"path":"b.rs"}"#).with_id("call_2"));

        let plain_assistant = ChatRequestMessage::assistant("Done.", "grok-4.5", None);

        let mut request = ChatCompletionRequest::new(
            "k3.1-pro",
            vec![
                ChatRequestMessage::user("inspect files"),
                native_tool_turn,
                ChatRequestMessage::tool("call_1", "fn a() {}"),
                foreign_tool_turn,
                ChatRequestMessage::tool("call_2", "fn b() {}"),
                plain_assistant,
            ],
        );

        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut request);

        assert!(request.messages.iter().all(|m| m.model_id.is_none()));
        assert_eq!(
            request.messages[1].reasoning_content.as_deref(),
            Some("native kimi reasoning"),
            "native Kimi reasoning_content must survive byte-identical"
        );
        assert_eq!(
            request.messages[3].reasoning_content.as_deref(),
            Some(""),
            "cross-provider assistant tool-call turn must backfill reasoning_content"
        );
        assert_eq!(
            request.messages[5].reasoning_content, None,
            "plain assistant message without tool calls should stay untouched"
        );
    }

    #[test]
    fn kimi_responses_patches_stateless_wire_effort_cache_and_tools() {
        let mut request = serde_json::json!({
            "model": "k3.1-pro",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix it"}]}
            ],
            "store": true,
            "temperature": 0.5,
            "top_p": 0.9,
            "service_tier": "priority",
            "truncation": "auto",
            "previous_response_id": "resp_1",
            "conversation": "conv_1",
            "background": true,
            "prompt_cache_key": "sess-kimi-code-1",
            "prompt_cache_retention": "24h",
            "client_metadata": {"x-codex-turn-metadata": "secret"},
            "text": {"verbosity": "low", "format": {"type": "text"}},
            "reasoning": {"effort": "xhigh", "summary": "concise"},
            "include": ["reasoning.encrypted_content", "web_search_call.action.sources"],
            "tools": [
                {"type": "web_search", "external_web_access": true},
                {"type": "custom", "name": "apply_patch", "format": {"type": "grammar", "syntax": "lark", "definition": "start: /p/"}},
                {"type": "function", "name": "exec", "parameters": {"type": "object"}}
            ]
        });

        provider_adapter(ModelProvider::Kimi).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::Medium),
                reasoning_summary: Some(ReasoningSummary::Auto),
                wire_capabilities: ModelWireCapabilities {
                    prompt_cache_ttl: Some("1h".to_owned()),
                    ..Default::default()
                },
                ..Default::default()
            },
        );

        assert_eq!(request["store"], false);
        assert_eq!(request["prompt_cache_key"], "sess-kimi-code-1");
        assert_eq!(
            request["prompt_cache_options"],
            serde_json::json!({"mode": "implicit", "ttl": "1h"})
        );
        assert_eq!(request["reasoning"]["effort"], "high");
        assert_eq!(request["reasoning"]["summary"], "auto");
        assert!(request["text"].get("verbosity").is_none());
        assert_eq!(request["text"]["format"]["type"], "text");
        assert_eq!(
            request["tools"][0],
            serde_json::json!({"type": "web_search"})
        );
        assert_eq!(request["tools"][1]["type"], "custom");
        assert_eq!(request["tools"][1]["name"], "apply_patch");
        assert_eq!(request["tools"][2]["type"], "function");
        assert_eq!(request["tools"][2]["name"], "exec");
        assert_eq!(
            request["include"],
            serde_json::json!([
                "reasoning.encrypted_content",
                "web_search_call.action.sources"
            ])
        );
        for removed in [
            "background",
            "client_metadata",
            "conversation",
            "previous_response_id",
            "prompt_cache_retention",
            "service_tier",
            "temperature",
            "top_p",
            "truncation",
        ] {
            assert!(request.get(removed).is_none(), "{removed} must be omitted");
        }

        // ReasoningEffort::None omits effort entirely; client-only tools drop web_search_call sources.
        let mut client_only = serde_json::json!({
            "model": "kimi-k3.1-pro",
            "input": [],
            "reasoning": {"effort": "none", "summary": "concise"},
            "include": ["reasoning.encrypted_content", "web_search_call.action.sources"],
            "tools": [{"type": "function", "name": "web_search", "parameters": {"type": "object"}}]
        });
        provider_adapter(ModelProvider::Kimi).patch_responses_request(
            &mut client_only,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::None),
                reasoning_summary: None,
                ..Default::default()
            },
        );
        assert!(client_only.get("reasoning").is_none());
        assert_eq!(
            client_only["include"],
            serde_json::json!(["reasoning.encrypted_content"])
        );
    }

    #[test]
    fn kimi_responses_strips_foreign_encrypted_reasoning_and_keeps_kimi_origin() {
        let codex_empty = serde_json::json!({
            "type": "reasoning",
            "id": encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex_1"),
            "encrypted_content": "codex-opaque",
            "summary": []
        });
        let xai_with_summary = serde_json::json!({
            "type": "reasoning",
            "id": encode_reasoning_origin_id(ModelProvider::Xai, ApiBackend::Responses, "rs_xai_1"),
            "encrypted_content": "xai-opaque",
            "summary": [{"type": "summary_text", "text": "visible summary"}]
        });
        let legacy_xai_tco = serde_json::json!({
            "type": "reasoning",
            "id": "tco_legacy_1",
            "encrypted_content": "legacy-xai-opaque"
        });
        let kimi_chat_origin = serde_json::json!({
            "type": "reasoning",
            "id": encode_reasoning_origin_id(ModelProvider::Kimi, ApiBackend::ChatCompletions, ""),
            "encrypted_content": "wrong-backend-opaque",
            "summary": []
        });
        let kimi_native_stamped = serde_json::json!({
            "type": "reasoning",
            "id": encode_reasoning_origin_id(ModelProvider::Kimi, ApiBackend::Responses, "rs_kimi_1"),
            "encrypted_content": "kimi-opaque-1",
            "summary": [{"type": "summary_text", "text": "kimi plan"}]
        });
        let kimi_native_unwrapped = serde_json::json!({
            "type": "reasoning",
            "id": "rs_kimi_2",
            "encrypted_content": "kimi-opaque-2"
        });

        let mut request = serde_json::json!({
            "model": "kimi-k3.1-pro",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                codex_empty,
                xai_with_summary,
                legacy_xai_tco,
                kimi_chat_origin,
                kimi_native_stamped,
                kimi_native_unwrapped,
            ]
        });

        provider_adapter(ModelProvider::Kimi)
            .patch_responses_request(&mut request, ResponsesRequestPolicy::default());

        let input = request["input"].as_array().expect("input array");
        assert_eq!(input.len(), 4);
        assert_eq!(input[0]["role"], "user");
        // xAI item kept its visible summary, stripped id and encrypted_content.
        assert_eq!(input[1]["type"], "reasoning");
        assert!(input[1].get("encrypted_content").is_none());
        assert!(input[1].get("id").is_none());
        assert_eq!(input[1]["summary"][0]["text"], "visible summary");
        // Native Kimi stamped item unwrapped its id and kept encrypted_content.
        assert_eq!(input[2]["id"], "rs_kimi_1");
        assert_eq!(input[2]["encrypted_content"], "kimi-opaque-1");
        // Native unwrapped item stayed intact.
        assert_eq!(input[3]["id"], "rs_kimi_2");
        assert_eq!(input[3]["encrypted_content"], "kimi-opaque-2");

        // Patching twice is idempotent.
        let once = request.clone();
        provider_adapter(ModelProvider::Kimi)
            .patch_responses_request(&mut request, ResponsesRequestPolicy::default());
        assert_eq!(request, once);
    }

    #[test]
    fn kimi_messages_headers_and_sanitization() {
        let headers_for = |backend: ApiBackend, pinned: Option<&str>| {
            let mut headers = HeaderMap::new();
            headers.insert("x-grok-session-id", HeaderValue::from_static("private"));
            if let Some(pinned) = pinned {
                headers.insert(
                    "anthropic-version",
                    HeaderValue::from_str(pinned).expect("valid header"),
                );
            }
            provider_adapter(ModelProvider::Kimi).apply_default_headers(
                &mut headers,
                &SamplerConfig {
                    api_backend: backend,
                    provider: ModelProvider::Kimi,
                    ..Default::default()
                },
            );
            headers
        };

        let messages_headers = headers_for(ApiBackend::Messages, None);
        assert_eq!(
            messages_headers
                .get("anthropic-version")
                .and_then(|v| v.to_str().ok()),
            Some(ANTHROPIC_VERSION)
        );
        assert!(messages_headers.get("x-grok-session-id").is_none());
        assert_eq!(
            headers_for(ApiBackend::Messages, Some("2024-10-22"))
                .get("anthropic-version")
                .and_then(|v| v.to_str().ok()),
            Some("2024-10-22")
        );
        for backend in [ApiBackend::ChatCompletions, ApiBackend::Responses] {
            let headers = headers_for(backend, None);
            assert!(headers.get("anthropic-version").is_none());
            assert!(headers.get("x-grok-session-id").is_none());
        }

        let mut tool = ToolParam::client(
            "read_file".to_owned(),
            Some("Read a file".to_owned()),
            serde_json::json!({"type": "object"}),
        );
        tool.cache_control = Some(CacheControl::ephemeral_with_ttl("1h"));

        let mut request = MessagesRequest {
            model: "k3.1-pro".to_owned(),
            max_tokens: 16_384,
            temperature: Some(0.5),
            top_p: Some(0.9),
            top_k: Some(40),
            system: Some(SystemParam::Blocks(vec![TextBlock {
                r#type: "text".to_owned(),
                text: "You are Open Grok".to_owned(),
                cache_control: Some(CacheControl::ephemeral()),
            }])),
            tools: Some(vec![tool]),
            thinking: Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Summarized),
            }),
            output_config: Some(OutputConfig {
                effort: Some("medium".to_owned()),
                format: None,
            }),
            context_management: Some(serde_json::json!({"edits": []})),
            messages: vec![Message {
                role: MessageRole::Assistant,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Thinking {
                        thinking: "unsigned cross-provider thought".to_owned(),
                        signature: String::new(),
                    },
                    ContentBlock::Thinking {
                        thinking: "signed thought".to_owned(),
                        signature: "sig_valid".to_owned(),
                    },
                    ContentBlock::Text {
                        text: "answer".to_owned(),
                        cache_control: Some(CacheControl::ephemeral()),
                    },
                ]),
            }],
            ..Default::default()
        };

        provider_adapter(ModelProvider::Kimi).sanitize_messages_request(&mut request);

        assert_eq!(request.temperature, None);
        assert_eq!(request.top_p, None);
        assert_eq!(request.top_k, None);
        assert_eq!(request.context_management, None);
        assert!(request.thinking.is_none());
        assert_eq!(
            request
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref()),
            Some("high")
        );
        assert_eq!(
            request.cache_control,
            Some(CacheControl::ephemeral_with_ttl("1h"))
        );
        if let Some(SystemParam::Blocks(blocks)) = &request.system {
            assert!(blocks.iter().all(|b| b.cache_control.is_none()));
        }
        assert!(
            request
                .tools
                .as_ref()
                .unwrap()
                .iter()
                .all(|t| t.cache_control.is_none())
        );
        let MessageContent::Blocks(blocks) = &request.messages[0].content else {
            panic!("expected block content");
        };
        assert_eq!(blocks.len(), 2);
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { signature, .. } if signature == "sig_valid"
        ));
        assert!(matches!(
            &blocks[1],
            ContentBlock::Text {
                cache_control: None,
                ..
            }
        ));
    }
}
