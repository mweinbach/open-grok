//! User-supplied custom endpoint transport policy (`provider = "custom"`).

use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::Value;
use xai_grok_sampling_types::google_ai_studio::{GenerateContentRequest, GenerationConfig};
use xai_grok_sampling_types::messages::{
    MessageContent, MessageRole, MessagesRequest, ThinkingConfig,
};
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ModelProvider, ReasoningEffort, ReasoningSummary, Role,
    decode_reasoning_origin_id,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, ResponsesRequestPolicy, strip_foreign_chat_extensions,
    strip_unsigned_anthropic_thinking_blocks,
};

/// Safe universal `max_tokens` default for user-supplied Anthropic Messages
/// endpoints when no per-model `max_completion_tokens` was configured.
///
/// Many Claude 3.5/4.x models and third-party Messages proxies cap output
/// tokens at 8,192–64,000 and reject the upstream `128_000` fallback with HTTP 400.
const CUSTOM_MESSAGES_DEFAULT_MAX_TOKENS: u32 = 8_192;
/// Sentinel value injected by `SamplingClient::apply_message_defaults` when no
/// model-specific `max_completion_tokens` was configured.
const UPSTREAM_ANTHROPIC_FALLBACK_MAX_TOKENS: u32 = 128_000;

/// A user-supplied server address (custom-provider wizard, `[model.*]` with
/// `provider = "custom"`). The endpoint is untrusted third-party infrastructure
/// and its wire support is unknown, so this adapter sends only the plain
/// protocol it was configured for: OpenAI Chat Completions, vanilla OpenAI
/// Responses, Anthropic Messages, or Google AI Studio.
///
/// Nothing provider-private leaves the process on this route: no `x-grok-*`
/// headers (standard metadata policy), no session-id cache keys by default,
/// no hosted tools, no Code Mode transport, no cross-origin 3xx redirects,
/// and no built-in credentials.
#[derive(Debug)]
pub struct CustomProvider;

impl ProviderAdapter for CustomProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Custom
    }

    fn requires_no_redirect_http_client(&self) -> bool {
        true
    }

    /// Keep the Chat Completions body to the portable OpenAI surface. The
    /// endpoint's actual grammar is unknown, so a strict server must never see
    /// Grok-internal routing (`service_tier`), per-message `model_id`, foreign
    /// provider extensions (`thinking`, OpenRouter `reasoning`/`reasoning_details`,
    /// Gemini `extra_content`), internal `Ultra` effort, or conflicting
    /// `max_tokens` + `max_completion_tokens`.
    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        strip_foreign_chat_extensions(request, ModelProvider::Custom);
        request.service_tier = None;

        // OpenAI Chat Completions rejects requests that carry both legacy
        // `max_tokens` and modern `max_completion_tokens`.
        if request.max_completion_tokens.is_some() {
            request.max_tokens = None;
        }

        if let Some(effort) = request.reasoning_effort {
            request.reasoning_effort = Some(normalize_custom_chat_effort(effort));
        }

        for message in &mut request.messages {
            message.model_id = None;
            // Only preserve non-empty assistant `reasoning_content`; strip
            // non-assistant or blank fields that strict gateways reject.
            if message.role != Role::Assistant
                || message
                    .reasoning_content
                    .as_deref()
                    .is_some_and(|text| text.trim().is_empty())
            {
                message.reasoning_content = None;
            }
        }
    }

    /// Harden Anthropic Messages requests for both native Anthropic endpoints
    /// and third-party Messages proxies:
    /// - Strip unsigned `thinking` blocks (and any assistant message left empty).
    /// - Normalize `output_config.effort`, avoid forcing `ThinkingConfig::Adaptive`
    ///   without an active effort, and strip `temperature`/`top_p`/`top_k`
    ///   whenever thinking is active.
    /// - Guard against oversized `128_000` default `max_tokens` and ensure
    ///   `max_tokens > budget_tokens` for manual thinking.
    /// - Preserve explicit `cache_control` safely while stripping illegal
    ///   `cache_control` on `defer_loading: true` tools.
    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        strip_unsigned_anthropic_thinking_blocks(request);

        // Drop assistant messages left with an empty block array after
        // stripping unsigned/foreign thinking blocks.
        request.messages.retain(|msg| {
            !(matches!(msg.role, MessageRole::Assistant)
                && matches!(&msg.content, MessageContent::Blocks(blocks) if blocks.is_empty()))
        });

        if let Some(output_config) = request.output_config.as_mut() {
            let effort_action = output_config
                .effort
                .as_deref()
                .map(normalize_custom_messages_effort);
            match effort_action {
                Some(Some(normalized)) => {
                    output_config.effort = Some(normalized.to_owned());
                }
                Some(None) => {
                    output_config.effort = None;
                    // Omit `thinking` rather than forcing `Disabled`, which
                    // newer Claude and proxy models may reject with HTTP 400.
                    if matches!(request.thinking, Some(ThinkingConfig::Adaptive { .. })) {
                        request.thinking = None;
                    }
                }
                None => {}
            }
        }

        if matches!(request.thinking, Some(ThinkingConfig::Disabled))
            && let Some(output_config) = request.output_config.as_mut()
        {
            output_config.effort = None;
        }

        // Do not force `ThinkingConfig::Adaptive` when no effort is active:
        // Claude 4.0–4.5, Haiku 4.5, and non-Anthropic Messages proxies 400 on
        // unexpected `thinking: { type: "adaptive" }`.
        let has_effort = request
            .output_config
            .as_ref()
            .and_then(|cfg| cfg.effort.as_deref())
            .is_some();
        if matches!(request.thinking, Some(ThinkingConfig::Adaptive { .. })) && !has_effort {
            request.thinking = None;
        }

        if request
            .output_config
            .as_ref()
            .is_some_and(|cfg| cfg.effort.is_none() && cfg.format.is_none())
        {
            request.output_config = None;
        }

        // Avoid sending 0 or the oversized 128k upstream fallback to unknown
        // Messages endpoints whose model cap may be 8k–64k.
        if request.max_tokens == 0 || request.max_tokens == UPSTREAM_ANTHROPIC_FALLBACK_MAX_TOKENS {
            request.max_tokens = match request.thinking {
                Some(ThinkingConfig::Enabled { budget_tokens }) => budget_tokens
                    .saturating_add(4_096)
                    .max(CUSTOM_MESSAGES_DEFAULT_MAX_TOKENS),
                _ => CUSTOM_MESSAGES_DEFAULT_MAX_TOKENS,
            };
        }
        if let Some(ThinkingConfig::Enabled { budget_tokens }) = request.thinking
            && request.max_tokens <= budget_tokens
        {
            request.max_tokens = budget_tokens.saturating_add(1_024);
        }

        // Anthropic Messages rejects sampling knobs alongside active thinking.
        if matches!(
            request.thinking,
            Some(ThinkingConfig::Enabled { .. } | ThinkingConfig::Adaptive { .. })
        ) {
            request.temperature = None;
            request.top_p = None;
            request.top_k = None;
        }

        if let Some(tools) = request.tools.as_mut() {
            for tool in tools.iter_mut() {
                // Anthropic returns HTTP 400 when `cache_control` is placed on
                // a deferred tool definition.
                if tool.defer_loading == Some(true) {
                    tool.cache_control = None;
                }
            }
            if tools.is_empty() {
                request.tools = None;
            }
        }
    }

    /// Guard Google AI Studio `thinkingConfig` for user-supplied endpoints:
    /// - Never send conflicting `thinkingLevel` and `thinkingBudget` together.
    /// - Normalize and clamp invalid `thinkingLevel` values to the portable
    ///   Google AI Studio set (`MINIMAL` | `LOW` | `MEDIUM` | `HIGH`).
    /// - Never send invalid `thinkingBudget: 0` (especially paired with
    ///   `includeThoughts: true`) or invalid negative budgets (`< -1`).
    /// - Drop empty `generation_config` objects.
    fn sanitize_google_ai_studio_request(
        &self,
        request: &mut GenerateContentRequest,
        _model: &str,
    ) {
        request.service_tier = None;

        let Some(generation_config) = request.generation_config.as_mut() else {
            return;
        };

        if let Some(mut thinking) = generation_config.thinking_config.take() {
            let level_action = thinking
                .thinking_level
                .as_deref()
                .map(normalize_custom_google_thinking_level);
            let keep = if let Some(normalized) = level_action {
                // Google AI Studio rejects requests specifying both
                // `thinkingLevel` and `thinkingBudget`.
                thinking.thinking_budget = None;
                match normalized {
                    Some(level) => {
                        thinking.thinking_level = Some(level.to_owned());
                        true
                    }
                    None => false,
                }
            } else if let Some(budget) = thinking.thinking_budget {
                // `-1` requests dynamic thinking budget; `> 0` is an explicit
                // token budget. `0` (notably paired with `includeThoughts: true`)
                // and values `< -1` cause HTTP 400 on thinking-mandatory models.
                budget == -1 || budget > 0
            } else {
                thinking.include_thoughts.is_some()
            };
            if keep {
                generation_config.thinking_config = Some(thinking);
            }
        }

        if *generation_config == GenerationConfig::default() {
            request.generation_config = None;
        }
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        patch_openai_responses_request(request_body, policy);
    }

    /// Anthropic-compatible servers require `anthropic-version`; it is a wire
    /// requirement, not a preference. Supply the current stable version on the
    /// Messages backend only, and only when the model entry did not already
    /// pin one through `extra_headers` — the user's value must keep winning.
    ///
    /// This runs after `extra_headers` are applied, so it must never
    /// overwrite: `entry().or_insert()` is load-bearing here.
    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);
        if config.api_backend != ApiBackend::Messages {
            return;
        }
        headers
            .entry("anthropic-version")
            .or_insert_with(|| HeaderValue::from_static(ANTHROPIC_VERSION));
    }
}

fn normalize_custom_chat_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::Ultra => ReasoningEffort::Max,
        other => other,
    }
}

fn normalize_custom_messages_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "none" => None,
        "minimal" | "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" => Some("xhigh"),
        "max" | "ultra" => Some("max"),
        _ => None,
    }
}

/// Normalize Google AI Studio `thinkingConfig.thinkingLevel` to the portable
/// documented set (`MINIMAL` | `LOW` | `MEDIUM` | `HIGH`), dropping off/invalid
/// values so untrusted gateways and Gemini 3.x endpoints never return HTTP 400.
fn normalize_custom_google_thinking_level(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "off" | "disabled" => None,
        "minimal" => Some("MINIMAL"),
        "low" => Some("LOW"),
        "medium" => Some("MEDIUM"),
        "high" | "xhigh" | "max" | "ultra" => Some("HIGH"),
        _ => None,
    }
}

/// Map a [`ReasoningEffort`] onto the vanilla OpenAI Responses effort set
/// (`none` / `minimal` / `low` / `medium` / `high` / `xhigh`). Preserves `None`
/// and `Xhigh` directly and clamps Open Grok's internal `Max`/`Ultra` tiers to
/// `xhigh` so strict OpenAI Responses servers never 400 on unknown effort labels.
fn openai_responses_effort(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::None => "none",
        ReasoningEffort::Minimal => "minimal",
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra => "xhigh",
    }
}

fn normalize_wire_openai_responses_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" => Some("none"),
        "minimal" => Some("minimal"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "max" | "ultra" => Some("xhigh"),
        _ => None,
    }
}

/// Derive a deterministic endpoint-salted prompt-cache key (`ogc:<32-hex>`) so
/// opted-in Custom endpoints get stable shard affinity without ever receiving
/// Open Grok's raw internal session ID or cross-endpoint correlatable tokens.
fn derive_custom_prompt_cache_key(base_url: Option<&str>, session_id: &str) -> String {
    fn fnv1a_64(domain: &[u8], origin: &str, session_id: &str) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for chunk in [
            domain,
            b"\0",
            origin.as_bytes(),
            b"\0",
            session_id.as_bytes(),
        ] {
            for &byte in chunk {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }
    let origin = base_url.unwrap_or_default().trim().trim_end_matches('/');
    let hi = fnv1a_64(b"open-grok:custom-cache-key:v1:hi", origin, session_id);
    let lo = fnv1a_64(b"open-grok:custom-cache-key:v1:lo", origin, session_id);
    format!("ogc:{hi:016x}{lo:016x}")
}

fn ensure_include_contains(body: &mut serde_json::Map<String, Value>, entry: &str) {
    let include = body
        .entry("include".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    if !include.is_array() {
        *include = Value::Array(Vec::new());
    }
    if let Some(items) = include.as_array_mut()
        && !items.iter().any(|item| item.as_str() == Some(entry))
    {
        items.push(Value::String(entry.to_owned()));
    }
}

fn remove_include_entry(body: &mut serde_json::Map<String, Value>, entry: &str) {
    let should_remove = if let Some(items) = body.get_mut("include").and_then(Value::as_array_mut) {
        items.retain(|item| item.as_str() != Some(entry));
        items.is_empty()
    } else {
        false
    };
    if should_remove {
        body.remove("include");
    }
}

/// Strip foreign-origin encrypted reasoning items (and fail-closed strip all
/// `encrypted_content` when the Custom endpoint has not opted into encrypted
/// reasoning replay), unwrapping any internal `__og_origin__` prefix.
fn sanitize_custom_responses_input_reasoning(input: &mut Vec<Value>, allow_encrypted: bool) {
    input.retain_mut(|item| {
        if item.get("type").and_then(Value::as_str) != Some("reasoning") {
            return true;
        }
        let Some(obj) = item.as_object_mut() else {
            return true;
        };
        // `status` is output-only on Responses reasoning items.
        obj.remove("status");

        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let (origin_provider, origin_backend, raw_id) = decode_reasoning_origin_id(&id);
        let raw_id = raw_id.to_owned();

        let foreign_provider = origin_provider.is_some_and(|p| p != ModelProvider::Custom);
        let foreign_backend = origin_backend.is_some_and(|b| b != ApiBackend::Responses);
        let legacy_xai_tco = origin_provider.is_none() && raw_id.starts_with("tco_");
        let empty_id_encrypted =
            origin_provider.is_none() && raw_id.is_empty() && obj.contains_key("encrypted_content");

        if foreign_provider || foreign_backend || legacy_xai_tco || empty_id_encrypted {
            obj.remove("encrypted_content");
            obj.remove("id");
            return has_visible_reasoning(obj);
        }

        if origin_provider.is_some() {
            if raw_id.is_empty() {
                obj.remove("id");
            } else {
                obj.insert("id".to_owned(), Value::String(raw_id));
            }
        }

        if !allow_encrypted && obj.contains_key("encrypted_content") {
            obj.remove("encrypted_content");
            if !has_visible_reasoning(obj) {
                return false;
            }
        }

        true
    });
}

fn has_visible_reasoning(obj: &serde_json::Map<String, Value>) -> bool {
    let has_summary = obj
        .get("summary")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    let has_content = match obj.get("content") {
        Some(Value::Array(arr)) => !arr.is_empty(),
        Some(Value::String(s)) => !s.is_empty(),
        _ => false,
    };
    has_summary || has_content
}

/// Shape a Responses request for a user-supplied endpoint that speaks the
/// vanilla OpenAI Responses protocol.
///
/// Defaults are strictly fail-closed for untrusted/generic gateways:
/// - Strips Codex/xAI-private fields (`client_metadata`, `previous_response_id`,
///   `conversation`, `service_tier`, etc.).
/// - Strips `include: ["reasoning.encrypted_content"]` unless opted in via
///   `policy.wire_capabilities.supports_encrypted_reasoning == Some(true)`.
/// - Strips `prompt_cache_key` / `prompt_cache_retention` unless opted in via
///   `policy.wire_capabilities.supports_prompt_cache_key == Some(true)` (and
///   salts raw session IDs against the endpoint URL).
/// - Strips foreign encrypted reasoning items via `decode_reasoning_origin_id`.
/// - Preserves `none` and `xhigh` reasoning efforts cleanly.
/// - Strips `temperature` and `top_p` when
///   `policy.wire_capabilities.supports_temperature == Some(false)`.
pub(crate) fn patch_openai_responses_request(
    request_body: &mut Value,
    policy: ResponsesRequestPolicy,
) {
    let Some(body) = request_body.as_object_mut() else {
        return;
    };
    for field in [
        "background",
        "client_metadata",
        "conversation",
        "metadata",
        "previous_response_id",
        "prompt",
        "safety_identifier",
        "service_tier",
        "stream_options",
        "stream_tool_calls",
        "truncation",
    ] {
        body.remove(field);
    }
    // `store: false` deliberately survives: it is the fork's
    // zero-data-retention default, and dropping it would let a vanilla OpenAI
    // endpoint persist the conversation server-side.

    let allow_prompt_cache_key = policy.wire_capabilities.supports_prompt_cache_key == Some(true);
    if allow_prompt_cache_key {
        let existing_key = body
            .get("prompt_cache_key")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
        let session_id = policy
            .session_id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty());
        match (existing_key, session_id) {
            (Some(existing), Some(sid)) if existing == sid => {
                // Never forward Open Grok's raw session ID directly to a
                // third-party server; derive an endpoint-salted key instead.
                body.insert(
                    "prompt_cache_key".to_owned(),
                    Value::String(derive_custom_prompt_cache_key(
                        policy.base_url.as_deref(),
                        sid,
                    )),
                );
            }
            (Some(existing), _) => {
                body.insert("prompt_cache_key".to_owned(), Value::String(existing));
            }
            (None, Some(sid)) => {
                body.insert(
                    "prompt_cache_key".to_owned(),
                    Value::String(derive_custom_prompt_cache_key(
                        policy.base_url.as_deref(),
                        sid,
                    )),
                );
            }
            (None, None) => {
                body.remove("prompt_cache_key");
            }
        }

        let retention = policy
            .wire_capabilities
            .prompt_cache_ttl
            .as_deref()
            .map(str::trim)
            .filter(|ttl| matches!(*ttl, "in_memory" | "24h"));
        match retention {
            Some(ttl) => {
                body.insert(
                    "prompt_cache_retention".to_owned(),
                    Value::String(ttl.to_owned()),
                );
            }
            None => {
                body.remove("prompt_cache_retention");
            }
        }
    } else {
        body.remove("prompt_cache_key");
        body.remove("prompt_cache_retention");
    }

    let allow_encrypted_reasoning =
        policy.wire_capabilities.supports_encrypted_reasoning == Some(true);
    if allow_encrypted_reasoning {
        ensure_include_contains(body, "reasoning.encrypted_content");
    } else {
        remove_include_entry(body, "reasoning.encrypted_content");
    }

    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        sanitize_custom_responses_input_reasoning(input, allow_encrypted_reasoning);
    }

    let resolved_effort = policy
        .local_effort
        .map(openai_responses_effort)
        .or_else(|| {
            body.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(Value::as_str)
                .and_then(normalize_wire_openai_responses_effort)
        });
    let resolved_summary = policy
        .reasoning_summary
        .and_then(ReasoningSummary::wire_value);

    if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
        match resolved_summary {
            Some(summary) => {
                reasoning.insert("summary".to_owned(), Value::String(summary.to_owned()));
            }
            None => {
                reasoning.remove("summary");
            }
        }
        match resolved_effort {
            Some(effort) => {
                reasoning.insert("effort".to_owned(), Value::String(effort.to_owned()));
            }
            None => {
                reasoning.remove("effort");
            }
        }
    } else if resolved_effort.is_some() || resolved_summary.is_some() {
        let mut reasoning = serde_json::Map::new();
        if let Some(effort) = resolved_effort {
            reasoning.insert("effort".to_owned(), Value::String(effort.to_owned()));
        }
        if let Some(summary) = resolved_summary {
            reasoning.insert("summary".to_owned(), Value::String(summary.to_owned()));
        }
        body.insert("reasoning".to_owned(), Value::Object(reasoning));
    }

    if body
        .get("reasoning")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
    {
        body.remove("reasoning");
    }

    if policy.wire_capabilities.supports_temperature == Some(false) {
        body.remove("temperature");
        body.remove("top_p");
    }

    if body
        .get("include")
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty)
    {
        body.remove("include");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::google_ai_studio::ThinkingConfig as GoogleThinkingConfig;
    use xai_grok_sampling_types::messages::{
        CacheControl, ContentBlock, Message, OutputConfig, SystemParam, TextBlock, ThinkingDisplay,
        ToolParam,
    };
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest, ToolDefinition};
    use xai_grok_sampling_types::{
        ChatReasoningConfig, ChatThinkingMode, ModelWireCapabilities, ResponsesDialect,
        encode_reasoning_origin_id,
    };

    #[test]
    fn custom_provider_policy_is_fail_closed_for_untrusted_endpoints() {
        let custom = provider_adapter(ModelProvider::Custom);
        for backend in [
            ApiBackend::ChatCompletions,
            ApiBackend::Responses,
            ApiBackend::Messages,
            ApiBackend::GoogleAiStudio,
        ] {
            assert!(
                custom.validate_backend(&backend).is_ok(),
                "a custom endpoint must accept {backend:?}"
            );
            assert!(
                !custom.supports_turn_state(&backend),
                "a custom endpoint cannot carry Codex turn state on {backend:?}"
            );
        }
        assert_eq!(custom.prompt_cache_key(Some("session")), None);
        assert!(!custom.sends_doom_loop_opt_in());
        assert!(custom.normalizes_response_events());
        assert!(custom.requires_no_redirect_http_client());
        let profile = custom.profile();
        assert_eq!(
            profile.code_mode_transport,
            xai_grok_sampling_types::CodeModeTransport::Unsupported
        );
        assert_eq!(profile.hosted_tool_dialect, None);
        assert!(!profile.has_native_web_search());
        assert!(!profile.allows_xai_services());
        assert!(profile.session_auth.is_api_key_only());
        assert_eq!(profile.responses_dialect(), Some(ResponsesDialect::OpenAi));
        assert!(profile.tolerates_unknown_response_events());
    }

    #[test]
    fn custom_chat_request_keeps_only_the_portable_openai_surface() {
        let mut assistant = ChatRequestMessage::assistant(
            "previous turn",
            "byo-model",
            Some("portable thoughts".to_owned()),
        );
        assistant.reasoning = Some("gateway thoughts".to_owned());
        assistant.reasoning_details = Some(vec![serde_json::json!({"type": "reasoning.text"})]);
        assistant.tool_calls = vec![
            ToolCallRequest::function("lookup", "{}")
                .with_id("call_1")
                .with_extra_content(serde_json::json!({"google": {"thought_signature": "sig"}})),
        ];
        let mut user = ChatRequestMessage::user("hello");
        user.reasoning_content = Some("foreign user reasoning".to_owned());

        let mut request = ChatCompletionRequest::new("byo-model", vec![assistant, user]);
        request.temperature = Some(0.7);
        request.max_tokens = Some(1024);
        request.max_completion_tokens = Some(4096);
        request.reasoning_effort = Some(ReasoningEffort::Ultra);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
        request.reasoning = Some(ChatReasoningConfig::effort(ReasoningEffort::High));
        request.prompt_cache_key = Some("leak-session".to_owned());
        request.prompt_cache_retention = Some("24h".to_owned());
        request.plugins = Some(vec![serde_json::json!({"id": "web"})]);
        request.tools = Some(vec![ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({"type": "object", "properties": {"key": {"type": "string"}}}),
        )]);

        provider_adapter(ModelProvider::Custom).sanitize_chat_request(&mut request);

        assert_eq!(request.service_tier, None);
        assert!(request.thinking.is_none());
        assert!(request.reasoning.is_none());
        assert!(request.plugins.is_none());
        assert!(request.prompt_cache_key.is_none());
        assert!(request.prompt_cache_retention.is_none());
        assert_eq!(request.max_tokens, None);
        assert_eq!(request.max_completion_tokens, Some(4096));
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Max));
        assert_eq!(request.temperature, Some(0.7));
        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(
            request.messages[0].reasoning_content.as_deref(),
            Some("portable thoughts")
        );
        assert!(request.messages[0].reasoning.is_none());
        assert!(request.messages[0].reasoning_details.is_none());
        assert!(request.messages[0].tool_calls[0].extra_content.is_none());
        assert!(request.messages[1].reasoning_content.is_none());

        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire.get("reasoning").is_none());
        assert!(wire.get("max_tokens").is_none());
        assert_eq!(wire["max_completion_tokens"], 4096);
        assert!(wire["messages"][0].get("reasoning").is_none());
        assert_eq!(wire["tools"][0]["type"], "function");
    }

    #[test]
    fn custom_messages_pins_anthropic_version_without_overriding_an_explicit_one() {
        fn headers_for(backend: ApiBackend, pinned: Option<&str>) -> HeaderMap {
            let mut headers = HeaderMap::new();
            headers.insert("x-grok-session-id", HeaderValue::from_static("private"));
            if let Some(pinned) = pinned {
                headers.insert(
                    "anthropic-version",
                    HeaderValue::from_str(pinned).expect("valid header"),
                );
            }
            provider_adapter(ModelProvider::Custom).apply_default_headers(
                &mut headers,
                &SamplerConfig {
                    max_request_bytes: None,
                    api_key: Some("test-key".to_owned()),
                    base_url: "https://byo.example/v1".to_owned(),
                    model: "byo-model".to_owned(),
                    max_completion_tokens: None,
                    temperature: None,
                    top_p: None,
                    api_backend: backend,
                    provider: ModelProvider::Custom,
                    auth_scheme: crate::config::AuthScheme::Bearer,
                    extra_headers: indexmap::IndexMap::new(),
                    query_params: indexmap::IndexMap::new(),
                    env_http_headers: indexmap::IndexMap::new(),
                    context_window: 8192,
                    force_http1: false,
                    max_retries: None,
                    stream_tool_calls: false,
                    idle_timeout_secs: None,
                    reasoning_effort: None,
                    service_tier: None,
                    reasoning_summary: None,
                    origin_client: None,
                    client_identifier: None,
                    deployment_id: None,
                    user_id: None,
                    client_version: None,
                    attribution_callback: None,
                    bearer_resolver: None,
                    supports_backend_search: false,
                    supports_standalone_web_search: false,
                    codex_multi_agent_v2: false,
                    codex_model: Default::default(),
                    use_responses_lite: false,
                    experimental_supported_tools: Vec::new(),
                    codex_permissions: None,
                    compactions_remaining: None,
                    compaction_at_tokens: None,
                    doom_loop_recovery: None,
                    header_injector: None,
                },
            );
            headers
        }

        let version = |headers: &HeaderMap| {
            headers
                .get("anthropic-version")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };

        let messages = headers_for(ApiBackend::Messages, None);
        assert_eq!(version(&messages).as_deref(), Some(ANTHROPIC_VERSION));
        assert!(
            messages.get("x-grok-session-id").is_none(),
            "private x-grok headers must never reach a user-operated address"
        );
        assert_eq!(
            version(&headers_for(ApiBackend::Messages, Some("2026-10-21"))).as_deref(),
            Some("2026-10-21"),
            "an explicitly pinned version on the model entry must win"
        );
        for backend in [
            ApiBackend::ChatCompletions,
            ApiBackend::Responses,
            ApiBackend::GoogleAiStudio,
        ] {
            assert!(
                version(&headers_for(backend, None)).is_none(),
                "{backend:?} must not carry an Anthropic header"
            );
        }
    }

    #[test]
    fn custom_messages_sanitizes_unsigned_thinking_sampling_caps_and_cache_control() {
        let mut deferred_tool = ToolParam::client(
            "mcp_search".to_owned(),
            Some("Search".to_owned()),
            serde_json::json!({"type": "object"}),
        );
        deferred_tool.defer_loading = Some(true);
        deferred_tool.cache_control = Some(CacheControl::ephemeral());

        let mut direct_tool = ToolParam::client(
            "read_file".to_owned(),
            Some("Read".to_owned()),
            serde_json::json!({"type": "object"}),
        );
        direct_tool.cache_control = Some(CacheControl::ephemeral_with_ttl("1h"));

        let mut request = MessagesRequest {
            model: "byo-claude".to_owned(),
            messages: vec![
                Message {
                    role: MessageRole::User,
                    content: MessageContent::Text("hi".to_owned()),
                },
                // Assistant message with only an unsigned thinking block should be dropped.
                Message {
                    role: MessageRole::Assistant,
                    content: MessageContent::Blocks(vec![ContentBlock::Thinking {
                        thinking: "foreign unsigned thought".to_owned(),
                        signature: String::new(),
                    }]),
                },
                // Assistant message mixing signed and unsigned thinking keeps only signed + text.
                Message {
                    role: MessageRole::Assistant,
                    content: MessageContent::Blocks(vec![
                        ContentBlock::Thinking {
                            thinking: "signed thought".to_owned(),
                            signature: "sig-valid".to_owned(),
                        },
                        ContentBlock::Thinking {
                            thinking: "unsigned thought".to_owned(),
                            signature: String::new(),
                        },
                        ContentBlock::Text {
                            text: "answer".to_owned(),
                            cache_control: Some(CacheControl::ephemeral()),
                        },
                    ]),
                },
            ],
            max_tokens: UPSTREAM_ANTHROPIC_FALLBACK_MAX_TOKENS,
            system: Some(SystemParam::Blocks(vec![TextBlock {
                r#type: "text".to_owned(),
                text: "sys".to_owned(),
                cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
            }])),
            tools: Some(vec![deferred_tool, direct_tool]),
            temperature: Some(0.5),
            top_p: Some(0.9),
            top_k: Some(40),
            thinking: Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Summarized),
            }),
            output_config: Some(OutputConfig {
                effort: Some("ultra".to_owned()),
                format: None,
            }),
            cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
            ..Default::default()
        };

        provider_adapter(ModelProvider::Custom).sanitize_messages_request(&mut request);

        assert_eq!(request.messages.len(), 2);
        let MessageContent::Blocks(blocks) = &request.messages[1].content else {
            panic!("expected blocks");
        };
        assert_eq!(blocks.len(), 2);
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { signature, .. } if signature == "sig-valid"
        ));
        assert_eq!(request.max_tokens, CUSTOM_MESSAGES_DEFAULT_MAX_TOKENS);
        assert_eq!(request.temperature, None);
        assert_eq!(request.top_p, None);
        assert_eq!(request.top_k, None);
        assert_eq!(
            request
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref()),
            Some("max")
        );
        assert!(matches!(
            request.thinking,
            Some(ThinkingConfig::Adaptive { .. })
        ));
        // Explicit cache_control survives on top-level, system, and direct tools,
        // while deferred tools drop cache_control to avoid Anthropic HTTP 400.
        assert_eq!(
            request.cache_control,
            Some(CacheControl::ephemeral_with_ttl("1h"))
        );
        let tools = request.tools.as_ref().expect("tools preserved");
        assert!(tools[0].cache_control.is_none());
        assert_eq!(
            tools[1].cache_control,
            Some(CacheControl::ephemeral_with_ttl("1h"))
        );

        // Forced Adaptive thinking without an active effort must be stripped
        // so non-Anthropic Messages proxies and older Claude models do not 400.
        let mut bare_adaptive = MessagesRequest {
            model: "byo-proxy".to_owned(),
            max_tokens: 0,
            temperature: Some(0.3),
            thinking: Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Summarized),
            }),
            output_config: Some(OutputConfig {
                effort: Some("none".to_owned()),
                format: None,
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Custom).sanitize_messages_request(&mut bare_adaptive);
        assert!(bare_adaptive.thinking.is_none());
        assert!(bare_adaptive.output_config.is_none());
        assert_eq!(bare_adaptive.temperature, Some(0.3));
        assert_eq!(bare_adaptive.max_tokens, CUSTOM_MESSAGES_DEFAULT_MAX_TOKENS);

        // Manual thinking ensures max_tokens > budget_tokens.
        let mut manual_thinking = MessagesRequest {
            model: "claude-sonnet-4-5".to_owned(),
            max_tokens: 4_096,
            thinking: Some(ThinkingConfig::Enabled {
                budget_tokens: 4_096,
            }),
            temperature: Some(0.7),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Custom).sanitize_messages_request(&mut manual_thinking);
        assert!(manual_thinking.max_tokens > 4_096);
        assert_eq!(manual_thinking.temperature, None);
    }

    #[test]
    fn custom_responses_sends_only_the_vanilla_openai_surface() {
        let foreign_codex_id =
            encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex");
        let own_custom_id =
            encode_reasoning_origin_id(ModelProvider::Custom, ApiBackend::Responses, "rs_custom");
        let mut request = serde_json::json!({
            "model": "byo-model",
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "hello"}
                ]},
                {"type": "reasoning", "id": foreign_codex_id, "encrypted_content": "codex-opaque"},
                {"type": "reasoning", "id": own_custom_id, "encrypted_content": "custom-opaque"}
            ],
            "include": ["reasoning.encrypted_content"],
            "store": false,
            "temperature": 0.4,
            "top_p": 0.9,
            "reasoning": {"effort": "ultra", "summary": "concise"},
            "service_tier": "priority",
            "prompt_cache_key": "session-identity",
            "prompt_cache_retention": "24h",
            "previous_response_id": "resp_1",
            "conversation": "conv_1",
            "background": true,
            "truncation": "auto",
            "safety_identifier": "user-1",
            "client_metadata": {"x-codex-turn-metadata": "opaque"},
        });
        provider_adapter(ModelProvider::Custom).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::Ultra),
                ..Default::default()
            },
        );

        // Fail-closed: both foreign and unopted-in encrypted-only reasoning items are dropped,
        // and `include: ["reasoning.encrypted_content"]` is omitted by default.
        assert_eq!(request["input"].as_array().expect("input").len(), 1);
        assert_eq!(request["store"], false);
        assert!(request.get("include").is_none());
        assert_eq!(request["reasoning"]["effort"], "xhigh");
        assert!(request["reasoning"].get("summary").is_none());
        assert_eq!(request["temperature"], 0.4);
        assert_eq!(request["top_p"], 0.9);
        for field in [
            "background",
            "client_metadata",
            "conversation",
            "previous_response_id",
            "prompt_cache_key",
            "prompt_cache_retention",
            "safety_identifier",
            "service_tier",
            "truncation",
        ] {
            assert!(
                request.get(field).is_none(),
                "{field} must not reach a user-operated endpoint"
            );
        }

        // `ReasoningEffort::None` is preserved as `"none"` (supported by OpenAI GPT-5.1+/6.x).
        let mut explicit_none = serde_json::json!({
            "input": [],
            "include": [],
            "reasoning": {"summary": "concise"},
        });
        provider_adapter(ModelProvider::Custom).patch_responses_request(
            &mut explicit_none,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::None),
                ..Default::default()
            },
        );
        assert_eq!(explicit_none["reasoning"]["effort"], "none");
        assert!(explicit_none["reasoning"].get("summary").is_none());
        assert!(explicit_none.get("include").is_none());

        // When no effort or summary is active, an empty `reasoning` object is removed.
        let mut bare = serde_json::json!({
            "input": [],
            "include": [],
            "reasoning": {"summary": "concise"},
        });
        provider_adapter(ModelProvider::Custom)
            .patch_responses_request(&mut bare, ResponsesRequestPolicy::default());
        assert!(bare.get("reasoning").is_none());
        assert!(bare.get("include").is_none());
    }

    #[test]
    fn custom_responses_honors_opt_in_wire_capabilities_and_isolates_foreign_reasoning() {
        let foreign_xai_id =
            encode_reasoning_origin_id(ModelProvider::Xai, ApiBackend::Responses, "rs_xai");
        let own_custom_id =
            encode_reasoning_origin_id(ModelProvider::Custom, ApiBackend::Responses, "rs_custom");
        let mut request = serde_json::json!({
            "model": "gpt-5.4",
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {
                    "type": "reasoning",
                    "id": foreign_xai_id,
                    "encrypted_content": "xai-ciphertext",
                    "summary": [{"type": "summary_text", "text": "visible summary"}]
                },
                {
                    "type": "reasoning",
                    "id": "tco_legacy_xai",
                    "encrypted_content": "legacy-xai"
                },
                {
                    "type": "reasoning",
                    "id": own_custom_id,
                    "status": "completed",
                    "encrypted_content": "custom-ciphertext"
                }
            ],
            "temperature": 0.7,
            "top_p": 0.95,
            "prompt_cache_key": "raw-session-123"
        });

        let policy = ResponsesRequestPolicy {
            local_effort: Some(ReasoningEffort::Xhigh),
            reasoning_summary: Some(ReasoningSummary::Auto),
            session_id: Some("raw-session-123".to_owned()),
            base_url: Some("https://api.openai.com/v1".to_owned()),
            wire_capabilities: ModelWireCapabilities {
                supports_encrypted_reasoning: Some(true),
                supports_prompt_cache_key: Some(true),
                prompt_cache_ttl: Some("24h".to_owned()),
                supports_temperature: Some(false),
                ..Default::default()
            },
            ..Default::default()
        };

        provider_adapter(ModelProvider::Custom).patch_responses_request(&mut request, policy);

        assert_eq!(request["reasoning"]["effort"], "xhigh");
        assert_eq!(request["reasoning"]["summary"], "auto");
        assert_eq!(
            request["include"],
            serde_json::json!(["reasoning.encrypted_content"])
        );
        assert!(request.get("temperature").is_none());
        assert!(request.get("top_p").is_none());
        assert_eq!(request["prompt_cache_retention"], "24h");
        let cache_key = request["prompt_cache_key"]
            .as_str()
            .expect("salted prompt_cache_key");
        assert!(cache_key.starts_with("ogc:"), "{cache_key}");
        assert!(
            !cache_key.contains("raw-session-123"),
            "raw session ID must never leak to custom endpoint: {cache_key}"
        );
        // Salted key is endpoint-scoped: another endpoint gets a different key.
        assert_ne!(
            cache_key,
            derive_custom_prompt_cache_key(Some("https://other.example/v1"), "raw-session-123")
        );

        let input = request["input"].as_array().expect("input array");
        assert_eq!(
            input.len(),
            3,
            "legacy tco_ foreign item without summary is dropped"
        );
        // Foreign xAI item had ciphertext + id stripped, preserving visible summary.
        assert!(input[1].get("encrypted_content").is_none());
        assert!(input[1].get("id").is_none());
        assert_eq!(input[1]["summary"][0]["text"], "visible summary");
        // Same-origin Custom item keeps ciphertext, unwraps origin prefix, and strips `status`.
        assert_eq!(input[2]["id"], "rs_custom");
        assert_eq!(input[2]["encrypted_content"], "custom-ciphertext");
        assert!(input[2].get("status").is_none());
    }

    #[test]
    fn custom_google_ai_studio_guards_thinking_config_and_drops_empty_generation_config() {
        // Conflicting thinkingLevel + thinkingBudget: keeps normalized level and strips budget.
        let mut conflicting = GenerateContentRequest {
            service_tier: Some("PRIORITY".to_owned()),
            generation_config: Some(GenerationConfig {
                thinking_config: Some(GoogleThinkingConfig {
                    thinking_budget: Some(4096),
                    thinking_level: Some("xhigh".to_owned()),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Custom)
            .sanitize_google_ai_studio_request(&mut conflicting, "gemini-3.5-flash");
        assert!(conflicting.service_tier.is_none());
        let tc = conflicting
            .generation_config
            .as_ref()
            .and_then(|g| g.thinking_config.as_ref())
            .expect("thinking config kept");
        assert_eq!(tc.thinking_level.as_deref(), Some("HIGH"));
        assert_eq!(tc.thinking_budget, None);
        assert_eq!(tc.include_thoughts, Some(true));

        // Invalid `thinkingBudget: 0` paired with `includeThoughts: true` drops thinking_config
        // and removes the resulting empty generation_config.
        let mut zero_budget = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(GoogleThinkingConfig {
                    thinking_budget: Some(0),
                    thinking_level: None,
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Custom)
            .sanitize_google_ai_studio_request(&mut zero_budget, "gemini-2.5-pro");
        assert!(zero_budget.generation_config.is_none());

        // Unknown/disabled level drops thinking_config while preserving other generation_config fields.
        let mut bad_level = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                max_output_tokens: Some(8192),
                thinking_config: Some(GoogleThinkingConfig {
                    thinking_budget: None,
                    thinking_level: Some("turbo".to_owned()),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Custom)
            .sanitize_google_ai_studio_request(&mut bad_level, "custom-gemini");
        let gc = bad_level
            .generation_config
            .as_ref()
            .expect("non-empty generation_config survives");
        assert_eq!(gc.max_output_tokens, Some(8192));
        assert!(gc.thinking_config.is_none());

        // Valid positive budget and `-1` (dynamic) budget survive cleanly.
        for budget in [-1, 2048] {
            let mut valid = GenerateContentRequest {
                generation_config: Some(GenerationConfig {
                    thinking_config: Some(GoogleThinkingConfig {
                        thinking_budget: Some(budget),
                        thinking_level: None,
                        include_thoughts: Some(true),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            };
            provider_adapter(ModelProvider::Custom)
                .sanitize_google_ai_studio_request(&mut valid, "gemini-2.5-flash");
            assert_eq!(
                valid
                    .generation_config
                    .as_ref()
                    .and_then(|g| g.thinking_config.as_ref())
                    .and_then(|t| t.thinking_budget),
                Some(budget)
            );
        }
    }
}
