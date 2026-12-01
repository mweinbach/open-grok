//! OpenCode Go transport policy (`opencode.ai/inference/go`).
//!
//! OpenCode Go routes individual models across four native wire protocols
//! (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and Google
//! AI Studio) while requiring `x-opencode-session` on every inference request.

use std::sync::OnceLock;

use reqwest::RequestBuilder;
use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::Value;
use xai_grok_sampling_types::google_ai_studio::{GenerateContentRequest, GenerationConfig};
use xai_grok_sampling_types::messages::{
    CacheControl, ContentBlock, MessageContent, MessagesRequest, SystemParam, ThinkingConfig,
};
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ModelProvider, ReasoningEffort, decode_reasoning_origin_id,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, ProviderRequestHeaders, ResponsesRequestPolicy,
    backfill_missing_reasoning_content, strip_foreign_chat_extensions,
    strip_unsigned_anthropic_thinking_blocks,
};

/// Required OpenCode Go session-affinity header (HTTP 400 `MissingSessionID`
/// when omitted or empty on inference routes).
pub(crate) const OPENCODE_SESSION_HEADER: &str = "x-opencode-session";

/// Process-stable non-empty fallback session token used only when a caller
/// (e.g. a sessionless one-shot or auxiliary prompt) does not supply a session
/// or cache-affinity ID.
fn fallback_opencode_session_id() -> &'static str {
    static FALLBACK_SESSION_ID: OnceLock<String> = OnceLock::new();
    FALLBACK_SESSION_ID
        .get_or_init(|| format!("open-grok-{}", uuid::Uuid::new_v4()))
        .as_str()
}

#[derive(Debug)]
pub struct OpenCodeGoProvider;

impl ProviderAdapter for OpenCodeGoProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::OpenCodeGo
    }

    /// Supply `anthropic-version: 2023-06-01` on Anthropic Messages requests
    /// without overriding an explicit value from `extra_headers`, and strip
    /// private `x-grok-*` headers.
    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);
        if config.api_backend != ApiBackend::Messages {
            return;
        }
        headers
            .entry("anthropic-version")
            .or_insert_with(|| HeaderValue::from_static(ANTHROPIC_VERSION));
    }

    fn apply_request_headers(
        &self,
        builder: RequestBuilder,
        headers: ProviderRequestHeaders<'_>,
    ) -> RequestBuilder {
        // Prefer cache_affinity_id (preserves fork prompt-cache sharing), then
        // session_id, then conv_id; `apply_session_affinity_headers` still
        // guarantees a non-empty fallback if all three are missing.
        let affinity_id = headers
            .cache_affinity_id
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .or_else(|| {
                let trimmed = headers.session_id.trim();
                (!trimmed.is_empty()).then_some(trimmed)
            })
            .or_else(|| {
                let trimmed = headers.conv_id.trim();
                (!trimmed.is_empty()).then_some(trimmed)
            });
        self.apply_parent_session_affinity_headers(builder, affinity_id, headers.parent_session_id)
    }

    /// Always attach a non-empty `x-opencode-session` header so no OpenCode Go
    /// request (across Chat, Responses, Messages, or Gemini, including
    /// auxiliary/sessionless calls) can hit HTTP 400 `MissingSessionID`.
    fn apply_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
    ) -> RequestBuilder {
        let value: &str = session_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .filter(|id| HeaderValue::from_str(id).is_ok())
            .unwrap_or_else(|| fallback_opencode_session_id());
        builder.header(OPENCODE_SESSION_HEADER, value)
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        strip_foreign_chat_extensions(request, ModelProvider::OpenCodeGo);
        request.service_tier = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
        if let Some(effort) = request.reasoning_effort {
            request.reasoning_effort = Some(normalize_opencode_go_chat_effort(effort));
        }
        if request
            .model
            .as_deref()
            .is_some_and(model_rejects_temperature)
        {
            request.temperature = None;
            request.top_p = None;
        }
        if requires_chat_reasoning_content_backfill(request) {
            backfill_missing_reasoning_content(request);
        }
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        strip_unsigned_anthropic_thinking_blocks(request);

        // OpenCode Go currently strips incoming `anthropic-beta` headers while
        // forwarding the JSON body (`anomalyco/opencode#58989`), so
        // beta-gated `context_management` triggers HTTP 400. Non-Claude
        // Messages routes (Qwen, MiniMax) also reject top-level `cache_control`.
        request.context_management = None;
        request.cache_control = None;

        if let Some(output_config) = request.output_config.as_mut() {
            let effort_action = output_config.effort.as_deref().and_then(|effort| {
                if effort.eq_ignore_ascii_case("none") {
                    Some(None)
                } else if effort.eq_ignore_ascii_case("ultra") {
                    Some(Some("max"))
                } else if effort.eq_ignore_ascii_case("minimal") {
                    Some(Some("low"))
                } else {
                    None
                }
            });
            match effort_action {
                Some(None) => {
                    output_config.effort = None;
                    request.thinking = Some(ThinkingConfig::Disabled);
                }
                Some(Some(normalized)) => {
                    output_config.effort = Some(normalized.to_owned());
                }
                None => {}
            }
        }
        if matches!(request.thinking, Some(ThinkingConfig::Disabled))
            && let Some(output_config) = request.output_config.as_mut()
        {
            output_config.effort = None;
        }
        if request
            .output_config
            .as_ref()
            .is_some_and(|cfg| cfg.effort.is_none() && cfg.format.is_none())
        {
            request.output_config = None;
        }

        let thinking_enabled = matches!(
            request.thinking,
            Some(ThinkingConfig::Enabled { .. } | ThinkingConfig::Adaptive { .. })
        );
        if thinking_enabled || model_rejects_temperature(&request.model) {
            request.temperature = None;
            request.top_p = None;
        }

        let is_claude = is_anthropic_claude_model(&request.model);
        if let Some(tools) = request.tools.as_mut() {
            if !is_claude {
                // Anthropic server tools (`tool_search_tool_*`,
                // `web_search_20250305`) and `defer_loading` are valid only on
                // canonical Anthropic Claude models, never Qwen/MiniMax.
                tools.retain(|tool| tool.tool_type.is_none());
                for tool in tools.iter_mut() {
                    tool.defer_loading = None;
                }
            }
            for tool in tools.iter_mut() {
                // Anthropic rejects `cache_control` on deferred tools (HTTP 400).
                if tool.defer_loading == Some(true) {
                    tool.cache_control = None;
                }
                if !is_claude {
                    strip_cache_control_ttl(tool.cache_control.as_mut());
                }
            }
            if tools.is_empty() {
                request.tools = None;
            }
        }

        // Preserve block-level `cache_control` across system/messages while
        // omitting Anthropic-only `ttl` on non-Claude Messages routes.
        if !is_claude {
            if let Some(SystemParam::Blocks(blocks)) = request.system.as_mut() {
                for block in blocks {
                    strip_cache_control_ttl(block.cache_control.as_mut());
                }
            }
            for message in &mut request.messages {
                if let MessageContent::Blocks(blocks) = &mut message.content {
                    for block in blocks {
                        strip_content_block_cache_ttl(block);
                    }
                }
            }
        }
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        patch_opencode_go_responses_request(request_body, policy);
    }

    fn sanitize_google_ai_studio_request(&self, request: &mut GenerateContentRequest, model: &str) {
        request.service_tier = None;
        request.cached_content = None;

        let Some(generation_config) = request.generation_config.as_mut() else {
            return;
        };

        if let Some(mut thinking) = generation_config.thinking_config.take() {
            let keep = if let Some(level) = thinking.thinking_level.as_deref() {
                match normalize_opencode_go_gemini_thinking_level(level) {
                    Some(normalized) => {
                        thinking.thinking_level = Some(normalized.to_owned());
                        thinking.thinking_budget = None;
                        true
                    }
                    None => false,
                }
            } else if let Some(budget) = thinking.thinking_budget
                && is_gemini_level_model(model)
            {
                if budget <= 0 {
                    false
                } else {
                    let level = if budget <= 2048 {
                        "LOW"
                    } else if budget <= 8192 {
                        "MEDIUM"
                    } else {
                        "HIGH"
                    };
                    thinking.thinking_level = Some(level.to_owned());
                    thinking.thinking_budget = None;
                    true
                }
            } else {
                true
            };
            if keep {
                generation_config.thinking_config = Some(thinking);
            }
        }

        if model_rejects_temperature(model) {
            generation_config.temperature = None;
            generation_config.top_p = None;
        }

        if *generation_config == GenerationConfig::default() {
            request.generation_config = None;
        }
    }
}

fn normalize_model_slug(model: &str) -> String {
    let lower = model.trim().to_ascii_lowercase();
    lower
        .rsplit(['/', ':'])
        .next()
        .unwrap_or(lower.as_str())
        .to_owned()
}

fn is_anthropic_claude_model(model: &str) -> bool {
    let slug = normalize_model_slug(model);
    slug.starts_with("claude-") || slug.starts_with("claude_")
}

fn is_gemini_level_model(model: &str) -> bool {
    let slug = normalize_model_slug(model);
    slug.starts_with("gemini-3") || slug.starts_with("gemini-4")
}

fn model_rejects_temperature(model: &str) -> bool {
    let slug = normalize_model_slug(model);
    slug.starts_with("kimi-k2.5")
        || slug.starts_with("kimi-k2.7")
        || slug.starts_with("kimi-k3")
        || slug.starts_with("longcat-2.5")
        || slug.starts_with("claude-haiku-5-5")
        || slug.starts_with("claude-haiku-5.5")
        || slug.starts_with("gemini-4-argon")
        || slug.starts_with("gpt-5")
        || slug.starts_with("gpt-6")
        || matches!(slug.as_str(), "o1" | "o3" | "o4-mini")
        || slug.starts_with("o1-")
        || slug.starts_with("o3-")
        || slug.starts_with("o4-")
}

fn model_requires_reasoning_content_backfill(model: &str) -> bool {
    let slug = normalize_model_slug(model);
    slug.starts_with("kimi-k2.5")
        || slug.starts_with("kimi-k2.7")
        || slug.starts_with("kimi-k3")
        || slug.starts_with("deepseek-v4")
        || slug.starts_with("deepseek-reasoner")
        || slug.starts_with("deepseek-r1")
        || slug.starts_with("glm-5")
}

fn requires_chat_reasoning_content_backfill(request: &ChatCompletionRequest) -> bool {
    if request.reasoning_effort == Some(ReasoningEffort::None) {
        return false;
    }
    request.reasoning_effort.is_some()
        || request
            .model
            .as_deref()
            .is_some_and(model_requires_reasoning_content_backfill)
}

fn normalize_opencode_go_chat_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::Ultra => ReasoningEffort::Max,
        other => other,
    }
}

fn opencode_go_responses_effort(effort: ReasoningEffort) -> Option<&'static str> {
    match effort {
        ReasoningEffort::None => None,
        ReasoningEffort::Minimal => Some("minimal"),
        ReasoningEffort::Low => Some("low"),
        ReasoningEffort::Medium => Some("medium"),
        ReasoningEffort::High => Some("high"),
        ReasoningEffort::Xhigh => Some("xhigh"),
        ReasoningEffort::Max | ReasoningEffort::Ultra => Some("max"),
    }
}

fn normalize_wire_responses_effort(effort: &str) -> Option<&'static str> {
    match effort.trim().to_ascii_lowercase().as_str() {
        "none" | "" => None,
        "minimal" => Some("minimal"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" => Some("xhigh"),
        "max" | "ultra" => Some("max"),
        _ => None,
    }
}

fn normalize_opencode_go_gemini_thinking_level(level: &str) -> Option<&'static str> {
    match level.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "off" | "disabled" => None,
        // Gemini 4 Argon on OpenCode Go rejects MINIMAL (senpi#3377).
        "minimal" | "low" => Some("LOW"),
        "medium" => Some("MEDIUM"),
        "high" | "xhigh" | "max" | "ultra" => Some("HIGH"),
        _ => None,
    }
}

fn strip_cache_control_ttl(cache_control: Option<&mut CacheControl>) {
    if let Some(cc) = cache_control {
        cc.ttl = None;
    }
}

fn strip_content_block_cache_ttl(block: &mut ContentBlock) {
    match block {
        ContentBlock::Text { cache_control, .. }
        | ContentBlock::Image { cache_control, .. }
        | ContentBlock::Document { cache_control, .. }
        | ContentBlock::ToolUse { cache_control, .. }
        | ContentBlock::ToolResult { cache_control, .. } => {
            strip_cache_control_ttl(cache_control.as_mut());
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

/// Shape an OpenCode Go `/openai/v1/responses` request body: preserve
/// `store: false`, `prompt_cache_key`, and `include`, normalize
/// `reasoning.effort`, strip xAI/Codex-only fields, strip unsupported
/// temperature/top_p, and strip foreign `encrypted_content` reasoning items.
pub(crate) fn patch_opencode_go_responses_request(
    request_body: &mut Value,
    policy: ResponsesRequestPolicy,
) {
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
        "stream_tool_calls",
        "truncation",
    ] {
        body.remove(field);
    }

    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        sanitize_responses_input_reasoning(input);
    }

    let resolved_effort = policy
        .local_effort
        .map(opencode_go_responses_effort)
        .unwrap_or_else(|| {
            body.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(Value::as_str)
                .and_then(normalize_wire_responses_effort)
        });
    let resolved_summary = policy
        .reasoning_summary
        .and_then(|summary| summary.wire_value());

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

    let reasoning_active = body
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
        .is_some_and(|e| !e.eq_ignore_ascii_case("none"));
    let rejects_temp = policy.wire_capabilities.supports_temperature == Some(false)
        || body
            .get("model")
            .and_then(Value::as_str)
            .is_some_and(model_rejects_temperature);
    if reasoning_active || rejects_temp {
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

fn sanitize_responses_input_reasoning(input: &mut Vec<Value>) {
    input.retain_mut(|item| {
        if item.get("type").and_then(Value::as_str) != Some("reasoning") {
            return true;
        }
        let Some(obj) = item.as_object_mut() else {
            return true;
        };
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let (origin_provider, origin_backend, raw_id) = decode_reasoning_origin_id(&id);
        let raw_id = raw_id.to_owned();
        let foreign_provider = origin_provider.is_some_and(|p| p != ModelProvider::OpenCodeGo);
        let foreign_backend = origin_backend.is_some_and(|b| b != ApiBackend::Responses);
        let legacy_xai_tco = origin_provider.is_none() && raw_id.starts_with("tco_");
        let empty_id_encrypted =
            origin_provider.is_none() && raw_id.is_empty() && obj.contains_key("encrypted_content");

        if foreign_provider || foreign_backend || legacy_xai_tco || empty_id_encrypted {
            obj.remove("encrypted_content");
            obj.remove("id");
            let has_visible_summary = obj
                .get("summary")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
            let has_visible_content = match obj.get("content") {
                Some(Value::Array(arr)) => !arr.is_empty(),
                Some(Value::String(s)) => !s.is_empty(),
                _ => false,
            };
            return has_visible_summary || has_visible_content;
        }

        if origin_provider.is_some() {
            if raw_id.is_empty() {
                obj.remove("id");
            } else {
                obj.insert("id".to_owned(), Value::String(raw_id));
            }
        }
        true
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::google_ai_studio::ThinkingConfig as GoogleThinkingConfig;
    use xai_grok_sampling_types::messages::{
        Message, MessageRole, OutputConfig, OutputFormat, TextBlock, ThinkingDisplay, ToolParam,
    };
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest, ToolDefinition};
    use xai_grok_sampling_types::{
        ChatReasoningConfig, ChatThinkingMode, ModelWireCapabilities, ReasoningSummary,
        ResponsesDialect, encode_reasoning_origin_id,
    };

    fn test_request_headers<'a>(
        session_id: &'a str,
        cache_affinity_id: Option<&'a str>,
        conv_id: &'a str,
    ) -> ProviderRequestHeaders<'a> {
        ProviderRequestHeaders {
            conv_id,
            req_id: "req-1",
            model_id: "claude-haiku-5-5",
            session_id,
            turn_idx: Some("1"),
            transient_retry: None,
            agent_id: "agent-1",
            deployment_id: Some("dep-1"),
            user_id: Some("user-1"),
            cache_affinity_id,
            parent_session_id: None,
        }
    }

    #[test]
    fn opencode_go_profile_supports_all_four_backends_and_denies_xai() {
        let adapter = provider_adapter(ModelProvider::OpenCodeGo);
        for backend in [
            ApiBackend::ChatCompletions,
            ApiBackend::Responses,
            ApiBackend::Messages,
            ApiBackend::GoogleAiStudio,
        ] {
            assert!(
                adapter.validate_backend(&backend).is_ok(),
                "OpenCode Go must support {backend:?}"
            );
            assert!(!adapter.supports_turn_state(&backend));
        }
        let profile = adapter.profile();
        assert_eq!(
            profile.responses_dialect(),
            Some(ResponsesDialect::OpenCodeGo)
        );
        assert_eq!(profile.hosted_tool_dialect, None);
        assert!(!profile.has_native_web_search());
        assert!(!profile.allows_xai_services());
        assert!(profile.session_auth.is_api_key_only());
        assert!(profile.prompt_cache.uses_session_affinity_headers);
        assert!(profile.prompt_cache.explicit_messages_cache_control);
        assert_eq!(
            adapter.prompt_cache_key(Some("affinity-1")),
            Some("affinity-1".to_owned())
        );
    }

    #[test]
    fn opencode_go_applies_anthropic_version_on_messages_and_preserves_override() {
        fn headers_for(backend: ApiBackend, pinned: Option<&str>) -> HeaderMap {
            let mut headers = HeaderMap::new();
            headers.insert("x-grok-session-id", HeaderValue::from_static("private"));
            if let Some(pinned) = pinned {
                headers.insert(
                    "anthropic-version",
                    HeaderValue::from_str(pinned).expect("valid header"),
                );
            }
            provider_adapter(ModelProvider::OpenCodeGo).apply_default_headers(
                &mut headers,
                &SamplerConfig {
                    api_backend: backend,
                    provider: ModelProvider::OpenCodeGo,
                    ..Default::default()
                },
            );
            headers
        }

        let version = |headers: &HeaderMap| {
            headers
                .get("anthropic-version")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned)
        };

        let messages = headers_for(ApiBackend::Messages, None);
        assert_eq!(version(&messages).as_deref(), Some(ANTHROPIC_VERSION));
        assert!(messages.get("x-grok-session-id").is_none());

        assert_eq!(
            version(&headers_for(ApiBackend::Messages, Some("2025-01-01"))).as_deref(),
            Some("2025-01-01"),
            "explicit extra_headers anthropic-version must win"
        );

        for backend in [
            ApiBackend::ChatCompletions,
            ApiBackend::Responses,
            ApiBackend::GoogleAiStudio,
        ] {
            assert!(
                version(&headers_for(backend, None)).is_none(),
                "{backend:?} must not carry anthropic-version"
            );
        }
    }

    #[test]
    fn opencode_go_always_emits_non_empty_session_header_without_x_grok_leak() {
        let client = reqwest::Client::new();
        let adapter = provider_adapter(ModelProvider::OpenCodeGo);

        // Prefers cache_affinity_id over session_id and strips x-grok-* headers.
        let req = adapter
            .apply_request_headers(
                client.post("https://opencode.ai/inference/go/openai/v1/chat/completions"),
                test_request_headers("session-1", Some("affinity-fork-1"), "conv-1"),
            )
            .build()
            .expect("builds");
        assert_eq!(
            req.headers()
                .get(OPENCODE_SESSION_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("affinity-fork-1")
        );
        assert!(
            req.headers()
                .keys()
                .all(|k| !k.as_str().starts_with("x-grok-")),
            "x-grok-* headers must never reach OpenCode Go"
        );

        // Falls back to session_id when cache_affinity_id is absent.
        let req = adapter
            .apply_request_headers(
                client.post("https://opencode.ai/inference/go/anthropic/v1/messages"),
                test_request_headers("session-2", None, "conv-2"),
            )
            .build()
            .expect("builds");
        assert_eq!(
            req.headers()
                .get(OPENCODE_SESSION_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("session-2")
        );

        // Falls back to conv_id if both affinity and session_id are empty.
        let req = adapter
            .apply_request_headers(
                client.post("https://opencode.ai/inference/go/openai/v1/responses"),
                test_request_headers("", Some("  "), "conv-fallback"),
            )
            .build()
            .expect("builds");
        assert_eq!(
            req.headers()
                .get(OPENCODE_SESSION_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("conv-fallback")
        );

        // Guaranteed non-empty fallback even when session_id, affinity, and conv_id are all empty.
        let req1 = adapter
            .apply_request_headers(
                client.post("https://opencode.ai/inference/go/google/v1beta/models/gemini-4-argon:streamGenerateContent"),
                test_request_headers("", None, ""),
            )
            .build()
            .expect("builds");
        let req2 = adapter
            .apply_session_affinity_headers(
                client.post("https://opencode.ai/inference/go/openai/v1/chat/completions"),
                None,
            )
            .build()
            .expect("builds");
        let fallback1 = req1
            .headers()
            .get(OPENCODE_SESSION_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("fallback x-opencode-session header must be present");
        let fallback2 = req2
            .headers()
            .get(OPENCODE_SESSION_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("direct affinity call must also emit fallback header");
        assert!(!fallback1.is_empty());
        assert_eq!(
            fallback1, fallback2,
            "fallback session id is process-stable"
        );
    }

    #[test]
    fn opencode_go_chat_strips_foreign_fields_temperature_and_backfills_reasoning_content() {
        let mut assistant_with_tool = ChatRequestMessage::assistant("", "kimi-k3", None);
        assistant_with_tool.tool_calls = vec![ToolCallRequest::function("read_file", "{}")];
        assistant_with_tool.reasoning = Some("openrouter-only".to_owned());

        let mut request = ChatCompletionRequest::new(
            "kimi-k3",
            vec![
                ChatRequestMessage::user("hello"),
                assistant_with_tool,
                ChatRequestMessage::tool("call-1", "ok"),
            ],
        );
        request.temperature = Some(0.7);
        request.top_p = Some(0.9);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
        request.reasoning = Some(ChatReasoningConfig::effort(ReasoningEffort::High));
        request.reasoning_effort = Some(ReasoningEffort::Ultra);
        request.tools = Some(vec![ToolDefinition::function(
            "read_file",
            Some("Read a file"),
            serde_json::json!({"type": "object"}),
        )]);

        provider_adapter(ModelProvider::OpenCodeGo).sanitize_chat_request(&mut request);

        assert_eq!(request.service_tier, None);
        assert!(request.thinking.is_none());
        assert!(request.reasoning.is_none());
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Max));
        assert_eq!(
            request.temperature, None,
            "kimi-k3 rejects temperature overrides"
        );
        assert_eq!(request.top_p, None, "kimi-k3 rejects top_p overrides");
        assert!(request.messages.iter().all(|m| m.model_id.is_none()));
        assert!(request.messages.iter().all(|m| m.reasoning.is_none()));
        assert_eq!(
            request.messages[1].reasoning_content.as_deref(),
            Some(""),
            "thinking-mode assistant tool_calls must carry reasoning_content"
        );

        // Temperature-capable chat model preserves temperature and skips backfill
        // when reasoning is explicitly disabled.
        let mut tool_msg = ChatRequestMessage::assistant("", "deepseek-v4.1-flash", None);
        tool_msg.tool_calls = vec![ToolCallRequest::function("read_file", "{}")];
        let mut temp_ok = ChatCompletionRequest::new("deepseek-v4.1-flash", vec![tool_msg]);
        temp_ok.temperature = Some(0.3);
        temp_ok.top_p = Some(0.95);
        temp_ok.reasoning_effort = Some(ReasoningEffort::None);

        provider_adapter(ModelProvider::OpenCodeGo).sanitize_chat_request(&mut temp_ok);
        assert_eq!(temp_ok.temperature, Some(0.3));
        assert_eq!(temp_ok.top_p, Some(0.95));
        assert_eq!(temp_ok.messages[0].reasoning_content, None);
    }

    #[test]
    fn opencode_go_messages_sanitizes_thinking_temperature_cache_control_and_tools() {
        let mut claude_req = MessagesRequest {
            model: "claude-haiku-5-5".to_owned(),
            messages: vec![Message {
                role: MessageRole::Assistant,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Thinking {
                        thinking: "unsigned from chat".to_owned(),
                        signature: String::new(),
                    },
                    ContentBlock::Thinking {
                        thinking: "signed claude thought".to_owned(),
                        signature: "sig_valid".to_owned(),
                    },
                    ContentBlock::Text {
                        text: "answer".to_owned(),
                        cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
                    },
                ]),
            }],
            max_tokens: 65_536,
            system: Some(SystemParam::Blocks(vec![TextBlock {
                r#type: "text".to_owned(),
                text: "system".to_owned(),
                cache_control: Some(CacheControl::ephemeral()),
            }])),
            tools: Some(vec![
                ToolParam::server("tool_search_tool_bm25_20251119", "tool_search_tool_bm25"),
                ToolParam {
                    cache_control: Some(CacheControl::ephemeral()),
                    defer_loading: Some(true),
                    ..ToolParam::client(
                        "deferred_mcp".to_owned(),
                        None,
                        serde_json::json!({"type": "object"}),
                    )
                },
                ToolParam {
                    cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
                    ..ToolParam::client(
                        "read_file".to_owned(),
                        None,
                        serde_json::json!({"type": "object"}),
                    )
                },
            ]),
            temperature: Some(0.5),
            top_p: Some(0.9),
            thinking: Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Summarized),
            }),
            output_config: Some(OutputConfig {
                effort: Some("ultra".to_owned()),
                format: None,
            }),
            cache_control: Some(CacheControl::ephemeral()),
            context_management: Some(serde_json::json!({"edits": [{"type": "compact_20260112"}]})),
            ..Default::default()
        };

        provider_adapter(ModelProvider::OpenCodeGo).sanitize_messages_request(&mut claude_req);

        assert!(
            claude_req.context_management.is_none(),
            "context_management must be stripped while #58989 strips anthropic-beta"
        );
        assert!(claude_req.cache_control.is_none());
        assert_eq!(claude_req.temperature, None);
        assert_eq!(claude_req.top_p, None);
        assert_eq!(
            claude_req
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref()),
            Some("max")
        );

        let MessageContent::Blocks(blocks) = &claude_req.messages[0].content else {
            panic!("expected blocks");
        };
        assert_eq!(
            blocks.len(),
            2,
            "unsigned thinking stripped, signed + text kept"
        );
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { signature, .. } if signature == "sig_valid"
        ));
        assert!(matches!(
            &blocks[1],
            ContentBlock::Text { cache_control: Some(cc), .. } if cc.ttl.as_deref() == Some("1h")
        ));

        let tools = claude_req.tools.as_ref().expect("tools kept on Claude");
        assert_eq!(tools.len(), 3);
        assert!(
            tools[1].cache_control.is_none(),
            "deferred tool must never carry cache_control"
        );
        assert_eq!(
            tools[2]
                .cache_control
                .as_ref()
                .and_then(|c| c.ttl.as_deref()),
            Some("1h"),
            "non-deferred Claude tool preserves 1h cache_control"
        );

        // Effort "none" maps to ThinkingConfig::Disabled, strips non-Claude server tools
        // and TTLs while preserving ephemeral block-level cache_control and format.
        let mut qwen_req = MessagesRequest {
            model: "qwen4-max".to_owned(),
            messages: vec![Message {
                role: MessageRole::User,
                content: MessageContent::Blocks(vec![ContentBlock::Text {
                    text: "hi".to_owned(),
                    cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
                }]),
            }],
            max_tokens: 65_536,
            system: Some(SystemParam::Blocks(vec![TextBlock {
                r#type: "text".to_owned(),
                text: "sys".to_owned(),
                cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
            }])),
            tools: Some(vec![
                ToolParam::server("web_search_20250305", "web_search"),
                ToolParam {
                    defer_loading: Some(true),
                    cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
                    ..ToolParam::client(
                        "read_file".to_owned(),
                        None,
                        serde_json::json!({"type": "object"}),
                    )
                },
            ]),
            temperature: Some(0.2),
            output_config: Some(OutputConfig {
                effort: Some("none".to_owned()),
                format: Some(OutputFormat::JsonSchema {
                    schema: serde_json::json!({"type": "object"}),
                }),
            }),
            ..Default::default()
        };

        provider_adapter(ModelProvider::OpenCodeGo).sanitize_messages_request(&mut qwen_req);

        assert!(matches!(qwen_req.thinking, Some(ThinkingConfig::Disabled)));
        assert_eq!(qwen_req.temperature, Some(0.2));
        assert!(
            qwen_req
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_ref())
                .is_none()
        );
        assert!(
            qwen_req
                .output_config
                .as_ref()
                .and_then(|c| c.format.as_ref())
                .is_some(),
            "structured output format survives when effort is cleared"
        );
        let qwen_tools = qwen_req.tools.as_ref().expect("client tool survives");
        assert_eq!(qwen_tools.len(), 1);
        assert_eq!(qwen_tools[0].name, "read_file");
        assert_eq!(qwen_tools[0].defer_loading, None);
        if let Some(SystemParam::Blocks(sys)) = &qwen_req.system {
            assert_eq!(sys[0].cache_control, Some(CacheControl::ephemeral()));
        } else {
            panic!("expected system blocks");
        }
    }

    #[test]
    fn opencode_go_responses_preserves_cache_key_strips_foreign_reasoning_and_normalizes_effort() {
        let native_id =
            encode_reasoning_origin_id(ModelProvider::OpenCodeGo, ApiBackend::Responses, "rs_ok");
        let foreign_provider_id =
            encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex");
        let foreign_backend_id =
            encode_reasoning_origin_id(ModelProvider::OpenCodeGo, ApiBackend::Messages, "");

        let mut request = serde_json::json!({
            "model": "gpt-6-luna",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]},
                {"type": "reasoning", "id": native_id, "encrypted_content": "native_cipher"},
                {"type": "reasoning", "id": foreign_provider_id, "encrypted_content": "codex_cipher"},
                {
                    "type": "reasoning",
                    "id": foreign_backend_id,
                    "encrypted_content": "claude_sig",
                    "summary": [{"type": "summary_text", "text": "visible summary"}]
                },
                {"type": "reasoning", "id": "tco_legacy_xai", "encrypted_content": "xai_cipher"},
                {"type": "reasoning", "id": "", "encrypted_content": "legacy_claude_sig"}
            ],
            "include": ["reasoning.encrypted_content"],
            "store": false,
            "prompt_cache_key": "affinity-session-42",
            "prompt_cache_retention": "24h",
            "temperature": 0.4,
            "top_p": 0.9,
            "reasoning": {"effort": "ultra", "summary": "concise"},
            "service_tier": "priority",
            "stream_tool_calls": true,
            "previous_response_id": "resp_1",
            "conversation": "conv_1",
            "background": true,
            "client_metadata": {"x-codex-turn-metadata": "opaque"},
        });

        provider_adapter(ModelProvider::OpenCodeGo).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::Ultra),
                reasoning_summary: None,
                wire_capabilities: ModelWireCapabilities {
                    supports_temperature: Some(false),
                    ..Default::default()
                },
                ..Default::default()
            },
        );

        assert_eq!(request["store"], false);
        assert_eq!(request["prompt_cache_key"], "affinity-session-42");
        assert_eq!(request["include"][0], "reasoning.encrypted_content");
        assert_eq!(request["reasoning"]["effort"], "max");
        assert!(request["reasoning"].get("summary").is_none());
        assert!(request.get("temperature").is_none());
        assert!(request.get("top_p").is_none());
        for forbidden in [
            "background",
            "client_metadata",
            "conversation",
            "previous_response_id",
            "prompt_cache_retention",
            "service_tier",
            "stream_tool_calls",
        ] {
            assert!(
                request.get(forbidden).is_none(),
                "{forbidden} must be stripped from OpenCode Go Responses"
            );
        }

        let input = request["input"].as_array().expect("input array");
        assert_eq!(
            input.len(),
            3,
            "user + native reasoning + visible foreign summary survive; opaque-only foreign shells dropped"
        );
        assert_eq!(input[1]["id"], "rs_ok");
        assert_eq!(input[1]["encrypted_content"], "native_cipher");
        assert!(input[2].get("encrypted_content").is_none());
        assert!(input[2].get("id").is_none());
        assert_eq!(input[2]["summary"][0]["text"], "visible summary");

        // Effort None removes reasoning entirely and keeps explicit summary when requested.
        let mut disabled = serde_json::json!({
            "model": "gpt-6-luna",
            "input": [],
            "include": [],
            "reasoning": {"effort": "high", "summary": "concise"},
        });
        provider_adapter(ModelProvider::OpenCodeGo).patch_responses_request(
            &mut disabled,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::None),
                reasoning_summary: None,
                ..Default::default()
            },
        );
        assert!(disabled.get("reasoning").is_none());
        assert!(disabled.get("include").is_none());

        // Explicit reasoning summary survives when policy asks for it.
        let mut with_summary = serde_json::json!({
            "model": "gpt-6-luna",
            "input": [],
            "reasoning": {"effort": "xhigh"},
        });
        provider_adapter(ModelProvider::OpenCodeGo).patch_responses_request(
            &mut with_summary,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::Xhigh),
                reasoning_summary: Some(ReasoningSummary::Detailed),
                ..Default::default()
            },
        );
        assert_eq!(with_summary["reasoning"]["effort"], "xhigh");
        assert_eq!(with_summary["reasoning"]["summary"], "detailed");
    }

    #[test]
    fn opencode_go_google_ai_studio_clamps_thinking_level_and_strips_temperature() {
        let mut req = GenerateContentRequest {
            service_tier: Some("PRIORITY".to_owned()),
            cached_content: Some("cachedContents/123".to_owned()),
            generation_config: Some(GenerationConfig {
                temperature: Some(0.7),
                top_p: Some(0.9),
                max_output_tokens: Some(65_536),
                thinking_config: Some(GoogleThinkingConfig {
                    thinking_budget: Some(1024),
                    thinking_level: Some("MINIMAL".to_owned()),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };

        provider_adapter(ModelProvider::OpenCodeGo)
            .sanitize_google_ai_studio_request(&mut req, "gemini-4-argon");

        assert!(req.service_tier.is_none());
        assert!(req.cached_content.is_none());
        let generation_config = req.generation_config.as_ref().expect("generation_config");
        assert_eq!(generation_config.temperature, None);
        assert_eq!(generation_config.top_p, None);
        assert_eq!(generation_config.max_output_tokens, Some(65_536));
        let tc = generation_config
            .thinking_config
            .as_ref()
            .expect("thinking_config");
        assert_eq!(tc.thinking_level.as_deref(), Some("LOW"));
        assert_eq!(tc.thinking_budget, None);
        assert_eq!(tc.include_thoughts, Some(true));

        // XHIGH clamps to HIGH on Gemini 4 Argon.
        let mut xhigh = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(GoogleThinkingConfig {
                    thinking_budget: None,
                    thinking_level: Some("XHIGH".to_owned()),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::OpenCodeGo)
            .sanitize_google_ai_studio_request(&mut xhigh, "gemini-4-argon");
        assert_eq!(
            xhigh
                .generation_config
                .as_ref()
                .and_then(|g| g.thinking_config.as_ref())
                .and_then(|t| t.thinking_level.as_deref()),
            Some("HIGH")
        );

        // Legacy thinkingBudget on Gemini 4 converts cleanly to thinkingLevel.
        let mut budget_only = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                thinking_config: Some(GoogleThinkingConfig {
                    thinking_budget: Some(8192),
                    thinking_level: None,
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::OpenCodeGo)
            .sanitize_google_ai_studio_request(&mut budget_only, "gemini-4-argon");
        let tc = budget_only
            .generation_config
            .as_ref()
            .and_then(|g| g.thinking_config.as_ref())
            .expect("thinking_config");
        assert_eq!(tc.thinking_level.as_deref(), Some("MEDIUM"));
        assert_eq!(tc.thinking_budget, None);

        // Disabled thinking removes empty generationConfig completely.
        let mut off = GenerateContentRequest {
            generation_config: Some(GenerationConfig {
                temperature: Some(0.5),
                thinking_config: Some(GoogleThinkingConfig {
                    thinking_budget: None,
                    thinking_level: Some("none".to_owned()),
                    include_thoughts: Some(true),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::OpenCodeGo)
            .sanitize_google_ai_studio_request(&mut off, "gemini-4-argon");
        assert!(off.generation_config.is_none());
    }
}
