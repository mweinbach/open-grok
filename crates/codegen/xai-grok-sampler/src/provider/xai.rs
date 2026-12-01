//! xAI transport policy (`api.x.ai`, `us.api.x.ai`, and `cli-chat-proxy`).

use std::sync::atomic::{AtomicBool, Ordering};

use reqwest::RequestBuilder;
use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::Value;
use xai_grok_sampling_types::messages::{
    ContentBlock, MessageContent, MessagesRequest, SystemParam, ThinkingConfig, ToolResultContent,
};
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ModelProvider, ReasoningEffort, decode_reasoning_origin_id,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, DEFAULT_CLIENT_IDENTIFIER, ProviderAdapter, ProviderRequestHeaders,
    ResponsesRequestPolicy, ensure_reasoning_object, insert_optional_header,
    strip_foreign_chat_extensions, strip_unsigned_anthropic_thinking_blocks,
};

static XAI_MESSAGES_DEPRECATION_WARNED: AtomicBool = AtomicBool::new(false);

#[derive(Debug)]
pub struct XaiProvider;

impl ProviderAdapter for XaiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Xai
    }

    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);

        let client_version = config
            .client_version
            .as_deref()
            .unwrap_or(xai_grok_version::version());
        let client_version = client_version
            .split(['-', '+'])
            .next()
            .filter(|base| !base.is_empty())
            .unwrap_or(client_version);
        insert_optional_header(headers, "x-grok-client-version", Some(client_version));
        insert_optional_header(
            headers,
            "x-grok-deployment-id",
            config.deployment_id.as_deref(),
        );
        insert_optional_header(headers, "x-grok-user-id", config.user_id.as_deref());

        let client_identifier = config
            .client_identifier
            .as_deref()
            .unwrap_or(DEFAULT_CLIENT_IDENTIFIER);
        insert_optional_header(headers, "x-grok-client-identifier", Some(client_identifier));

        if config.api_backend == ApiBackend::Messages {
            // Preserve any explicit `anthropic-version` pinned via `extra_headers`.
            headers
                .entry("anthropic-version")
                .or_insert_with(|| HeaderValue::from_static(ANTHROPIC_VERSION));
            if !XAI_MESSAGES_DEPRECATION_WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    model = %config.model,
                    "xAI /v1/messages compatibility endpoint is deprecated; prefer api_backend = \"responses\""
                );
            }
        }
    }

    fn apply_request_headers(
        &self,
        builder: RequestBuilder,
        mut headers: ProviderRequestHeaders<'_>,
    ) -> RequestBuilder {
        // On xAI, `x-grok-conv-id` drives prompt-cache routing whenever a body
        // `prompt_cache_key` is not explicitly set (main turns and Chat
        // Completions). When a verbatim fork inherits its parent's
        // `cache_affinity_id` and the caller did not pin a distinct side-call
        // `conv_id` (such as `btw-*` or `recap-*`), route `x-grok-conv-id` on
        // the affinity id while keeping `x-grok-session-id` on the child.
        if let Some(affinity) = headers.cache_affinity_id.filter(|v| !v.is_empty())
            && (headers.conv_id.is_empty() || headers.conv_id == headers.session_id)
        {
            headers.conv_id = affinity;
        }
        headers.apply_x_grok(builder)
    }

    fn prompt_cache_key(&self, _session_id: Option<&str>) -> Option<String> {
        // xAI routes prompt caching via `x-grok-conv-id`; callers that want an
        // explicit body `prompt_cache_key` (e.g. `/btw`) set it directly, while
        // display-only side calls (e.g. recap) intentionally leave it omitted.
        None
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        strip_foreign_chat_extensions(request, ModelProvider::Xai);
        // xAI reasoning models reject `presence_penalty` and `frequency_penalty`
        // with HTTP 400 on legacy Chat Completions.
        request.presence_penalty = None;
        request.frequency_penalty = None;
        request.reasoning_effort = request
            .reasoning_effort
            .and_then(|effort| normalize_xai_reasoning_effort(request.model.as_deref(), effort));
        for message in &mut request.messages {
            message.model_id = None;
        }
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        strip_unsigned_anthropic_thinking_blocks(request);

        // xAI `/v1/messages` uses implicit prefix caching only (no Anthropic
        // `cache_control` breakpoints, no `defer_loading`, no `context_management`).
        request.cache_control = None;
        request.context_management = None;
        if let Some(SystemParam::Blocks(blocks)) = &mut request.system {
            for block in blocks {
                block.cache_control = None;
            }
        }
        if let Some(tools) = &mut request.tools {
            for tool in tools {
                tool.cache_control = None;
                tool.defer_loading = None;
            }
        }
        for message in &mut request.messages {
            if let MessageContent::Blocks(blocks) = &mut message.content {
                strip_messages_blocks_cache_control(blocks);
            }
        }

        if is_xai_non_reasoning_model(Some(&request.model)) {
            request.thinking = None;
            if let Some(output_config) = &mut request.output_config {
                output_config.effort = None;
            }
        } else if let Some(output_config) = &mut request.output_config
            && let Some(raw_effort) = output_config.effort.as_deref()
            && let Ok(effort) = raw_effort.parse::<ReasoningEffort>()
        {
            match normalize_xai_reasoning_effort(Some(&request.model), effort) {
                Some(ReasoningEffort::None) | None => {
                    output_config.effort = None;
                    request.thinking = None;
                }
                Some(clamped) => {
                    output_config.effort = Some(clamped.as_str().to_owned());
                }
            }
        }

        if request
            .output_config
            .as_ref()
            .is_some_and(|cfg| cfg.effort.is_none() && cfg.format.is_none())
        {
            request.output_config = None;
        }

        // Anthropic Messages compatibility rejects `temperature` and `top_p`
        // whenever extended thinking is enabled.
        if matches!(
            request.thinking,
            Some(ThinkingConfig::Enabled { .. } | ThinkingConfig::Adaptive { .. })
        ) {
            request.temperature = None;
            request.top_p = None;
        }
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        patch_xai_responses_request(request_body, policy);
    }
}

fn xai_model_slug(model: &str) -> String {
    let trimmed = model.trim();
    let slug = trimmed.rsplit(['/', ':']).next().unwrap_or(trimmed);
    slug.to_ascii_lowercase()
}

fn is_xai_non_reasoning_model(model: Option<&str>) -> bool {
    let Some(model) = model else {
        return false;
    };
    let slug = xai_model_slug(model);
    slug.ends_with("-non-reasoning") || slug.contains("-non-reasoning-")
}

fn is_grok_4_3_model(slug: &str) -> bool {
    slug == "grok-4.3" || slug.starts_with("grok-4.3-")
}

fn is_grok_4_5_model(slug: &str) -> bool {
    slug == "grok-4.5" || slug.starts_with("grok-4.5-")
}

/// Clamp a requested [`ReasoningEffort`] to the set accepted by xAI models.
///
/// - `grok-4.20-*-non-reasoning`: rejects reasoning effort (`None` omits it).
/// - `grok-4.3*`: accepts `none | low | medium` (the only Grok model that accepts `"none"`).
/// - `grok-4.5*`: accepts `low | medium | high` (`"none"` returns HTTP 400).
/// - `grok-4.6*` / `grok-4.7*` / default xAI reasoning models: accept
///   `low | medium | high | xhigh` (`"none"` returns HTTP 400; `max`/`ultra`
///   clamp to `xhigh`; `minimal` clamps to `low`).
pub(crate) fn normalize_xai_reasoning_effort(
    model: Option<&str>,
    effort: ReasoningEffort,
) -> Option<ReasoningEffort> {
    if is_xai_non_reasoning_model(model) {
        return None;
    }
    let slug = model.map(xai_model_slug);
    if slug.as_deref().is_some_and(is_grok_4_3_model) {
        return Some(match effort {
            ReasoningEffort::None => ReasoningEffort::None,
            ReasoningEffort::Minimal | ReasoningEffort::Low => ReasoningEffort::Low,
            ReasoningEffort::Medium
            | ReasoningEffort::High
            | ReasoningEffort::Xhigh
            | ReasoningEffort::Max
            | ReasoningEffort::Ultra => ReasoningEffort::Medium,
        });
    }
    if slug.as_deref().is_some_and(is_grok_4_5_model) {
        return Some(match effort {
            ReasoningEffort::None | ReasoningEffort::Minimal | ReasoningEffort::Low => {
                ReasoningEffort::Low
            }
            ReasoningEffort::Medium => ReasoningEffort::Medium,
            ReasoningEffort::High
            | ReasoningEffort::Xhigh
            | ReasoningEffort::Max
            | ReasoningEffort::Ultra => ReasoningEffort::High,
        });
    }
    Some(match effort {
        ReasoningEffort::None | ReasoningEffort::Minimal | ReasoningEffort::Low => {
            ReasoningEffort::Low
        }
        ReasoningEffort::Medium => ReasoningEffort::Medium,
        ReasoningEffort::High => ReasoningEffort::High,
        ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra => {
            ReasoningEffort::Xhigh
        }
    })
}

fn strip_messages_blocks_cache_control(blocks: &mut [ContentBlock]) {
    for block in blocks {
        match block {
            ContentBlock::Text { cache_control, .. }
            | ContentBlock::Image { cache_control, .. }
            | ContentBlock::Document { cache_control, .. }
            | ContentBlock::ToolUse { cache_control, .. } => {
                *cache_control = None;
            }
            ContentBlock::ToolResult {
                content,
                cache_control,
                ..
            } => {
                *cache_control = None;
                if let ToolResultContent::Blocks(inner) = content {
                    strip_messages_blocks_cache_control(inner);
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
}

fn sanitize_xai_responses_input_items(input: &mut Vec<Value>) {
    input.retain_mut(|item| {
        let Some(obj) = item.as_object_mut() else {
            return true;
        };
        if obj.get("type").and_then(Value::as_str) != Some("reasoning") {
            return true;
        }
        let Some(id_str) = obj.get("id").and_then(Value::as_str).map(str::to_owned) else {
            return true;
        };
        let (origin_provider, origin_backend, raw_id) = decode_reasoning_origin_id(&id_str);
        let foreign_provider = origin_provider.is_some_and(|p| p != ModelProvider::Xai);
        let foreign_backend = origin_backend.is_some_and(|b| b != ApiBackend::Responses);
        if foreign_provider || foreign_backend {
            obj.remove("encrypted_content");
            obj.remove("id");
            let has_summary = obj
                .get("summary")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
            let has_content = obj
                .get("content")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
            return has_summary || has_content;
        }
        if origin_provider.is_some() {
            // Same-provider xAI Responses reasoning: keep `encrypted_content`
            // verbatim and strip only the internal provenance prefix from `id`.
            if raw_id.is_empty() {
                obj.remove("id");
            } else {
                obj.insert("id".to_owned(), Value::String(raw_id.to_owned()));
            }
        }
        true
    });
}

/// Apply xAI-owned Responses API JSON constraints after typed serialization.
pub(crate) fn patch_xai_responses_request(
    request_body: &mut Value,
    policy: ResponsesRequestPolicy,
) {
    let (model, existing_effort) = {
        let Some(body) = request_body.as_object_mut() else {
            return;
        };

        // Defense-in-depth: never forward Codex/Meta-only fields onto xAI.
        body.remove("client_metadata");
        body.remove("prompt_cache_retention");

        if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
            sanitize_xai_responses_input_items(input);
        }

        let model = body.get("model").and_then(Value::as_str).map(str::to_owned);
        if is_xai_non_reasoning_model(model.as_deref()) {
            body.remove("reasoning");
            return;
        }

        let existing_effort = body
            .get("reasoning")
            .and_then(|reasoning| reasoning.get("effort"))
            .and_then(Value::as_str)
            .and_then(|effort| effort.parse::<ReasoningEffort>().ok());

        (model, existing_effort)
    };

    let requested_effort = policy.local_effort.or(existing_effort);
    if let Some(effort) = requested_effort {
        match normalize_xai_reasoning_effort(model.as_deref(), effort) {
            Some(clamped) => {
                ensure_reasoning_object(request_body);
                if let Some(reasoning) = request_body
                    .get_mut("reasoning")
                    .and_then(Value::as_object_mut)
                {
                    reasoning.insert(
                        "effort".to_owned(),
                        Value::String(clamped.as_str().to_owned()),
                    );
                    if clamped == ReasoningEffort::None {
                        reasoning.remove("summary");
                    }
                }
            }
            None => {
                if let Some(reasoning) = request_body
                    .get_mut("reasoning")
                    .and_then(Value::as_object_mut)
                {
                    reasoning.remove("effort");
                    reasoning.remove("summary");
                }
            }
        }
    }

    if let Some(summary) = policy.reasoning_summary {
        match summary.wire_value() {
            Some(wire) => {
                let reasoning_disabled = request_body
                    .pointer("/reasoning/effort")
                    .and_then(Value::as_str)
                    == Some("none");
                if !reasoning_disabled {
                    ensure_reasoning_object(request_body);
                    request_body["reasoning"]["summary"] = Value::String(wire.to_owned());
                }
            }
            None => {
                if let Some(reasoning) = request_body
                    .get_mut("reasoning")
                    .and_then(Value::as_object_mut)
                {
                    reasoning.remove("summary");
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AuthScheme;
    use crate::provider::provider_adapter;
    use xai_grok_sampling_types::messages::{
        CacheControl, Message, MessageRole, OutputConfig, TextBlock, ThinkingDisplay, ToolParam,
    };
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest};
    use xai_grok_sampling_types::{
        ChatReasoningConfig, ChatThinkingMode, ReasoningSummary, SamplingError,
        encode_reasoning_origin_id, rs,
    };

    fn test_xai_config(backend: ApiBackend, client_version: Option<&str>) -> SamplerConfig {
        SamplerConfig {
            max_request_bytes: None,
            api_key: Some("test-key".to_string()),
            base_url: "https://api.x.ai/v1".to_string(),
            model: "grok-4.7".to_string(),
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            api_backend: backend,
            provider: ModelProvider::Xai,
            auth_scheme: AuthScheme::Bearer,
            extra_headers: indexmap::IndexMap::new(),
            query_params: indexmap::IndexMap::new(),
            env_http_headers: indexmap::IndexMap::new(),
            context_window: 500_000,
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
            client_version: client_version.map(str::to_string),
            attribution_callback: None,
            bearer_resolver: None,
            supports_backend_search: true,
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
        }
    }

    #[test]
    fn xai_client_version_header_always_present_and_base_semver() {
        let header_for = |client_version: Option<&str>| {
            let mut headers = HeaderMap::new();
            provider_adapter(ModelProvider::Xai).apply_default_headers(
                &mut headers,
                &test_xai_config(ApiBackend::ChatCompletions, client_version),
            );
            headers
                .get("x-grok-client-version")
                .expect("xAI requests must always carry a client version (426 gate)")
                .to_str()
                .expect("ascii")
                .to_string()
        };

        // Cross-provider paths (Codex parent -> Grok child) resolve no session
        // client_version; the build's own version must be sent, not nothing.
        let fallback = header_for(None);
        assert!(!fallback.is_empty());
        assert!(
            !fallback.contains('-'),
            "fork pre-release suffix must be stripped for the gate parser: {fallback}"
        );

        assert_eq!(header_for(Some("0.1.220-open-grok.23")), "0.1.220");
        assert_eq!(header_for(Some("0.1.230")), "0.1.230");
    }

    #[test]
    fn xai_messages_default_headers_add_anthropic_version_without_overwriting_explicit() {
        let adapter = provider_adapter(ModelProvider::Xai);

        let mut messages_headers = HeaderMap::new();
        adapter.apply_default_headers(
            &mut messages_headers,
            &test_xai_config(ApiBackend::Messages, Some("0.1.230")),
        );
        assert_eq!(
            messages_headers
                .get("anthropic-version")
                .and_then(|v| v.to_str().ok()),
            Some(ANTHROPIC_VERSION)
        );
        assert_eq!(
            messages_headers
                .get("x-grok-client-version")
                .and_then(|v| v.to_str().ok()),
            Some("0.1.230")
        );

        let mut pinned = HeaderMap::new();
        pinned.insert("anthropic-version", HeaderValue::from_static("2024-10-22"));
        adapter.apply_default_headers(
            &mut pinned,
            &test_xai_config(ApiBackend::Messages, Some("0.1.230")),
        );
        assert_eq!(
            pinned
                .get("anthropic-version")
                .and_then(|v| v.to_str().ok()),
            Some("2024-10-22")
        );

        for backend in [ApiBackend::Responses, ApiBackend::ChatCompletions] {
            let mut headers = HeaderMap::new();
            adapter.apply_default_headers(&mut headers, &test_xai_config(backend, None));
            assert!(
                headers.get("anthropic-version").is_none(),
                "{backend:?} must not emit anthropic-version"
            );
        }
    }

    #[test]
    fn xai_request_headers_route_forks_on_cache_affinity_while_preserving_side_calls() {
        let http = reqwest::Client::new();
        let adapter = provider_adapter(ModelProvider::Xai);

        // Verbatim fork main turn: conv_id == child session_id, cache_affinity_id == parent.
        let fork_headers = ProviderRequestHeaders {
            conv_id: "child-session",
            req_id: "req-1",
            model_id: "grok-4.7",
            session_id: "child-session",
            turn_idx: Some("0"),
            transient_retry: None,
            agent_id: "agent-1",
            deployment_id: None,
            user_id: None,
            cache_affinity_id: Some("parent-session"),
            parent_session_id: Some("parent-session"),
        };
        let fork_req = adapter
            .apply_request_headers(http.post("https://api.x.ai/v1/responses"), fork_headers)
            .build()
            .expect("fork request builds");
        assert_eq!(
            fork_req
                .headers()
                .get("x-grok-conv-id")
                .and_then(|v| v.to_str().ok()),
            Some("parent-session"),
            "verbatim fork must route x-grok-conv-id on parent cache_affinity_id"
        );
        assert_eq!(
            fork_req
                .headers()
                .get("x-grok-session-id")
                .and_then(|v| v.to_str().ok()),
            Some("child-session"),
            "telemetry x-grok-session-id must stay on child session"
        );

        // Distinct `/btw` or `/recap` conv_id must remain untouched.
        let btw_headers = ProviderRequestHeaders {
            conv_id: "btw-123",
            session_id: "child-session",
            cache_affinity_id: Some("parent-session"),
            ..fork_headers
        };
        let btw_req = adapter
            .apply_request_headers(http.post("https://api.x.ai/v1/responses"), btw_headers)
            .build()
            .expect("btw request builds");
        assert_eq!(
            btw_req
                .headers()
                .get("x-grok-conv-id")
                .and_then(|v| v.to_str().ok()),
            Some("btw-123")
        );

        // Prompt cache key remains None on XaiProvider so recap stays display-only
        // and `/btw` sets prompt_cache_key explicitly.
        assert_eq!(adapter.prompt_cache_key(Some("parent-session")), None);
    }

    #[test]
    fn xai_sanitize_chat_request_strips_penalties_foreign_extensions_and_clamps_effort() {
        let mut assistant = ChatRequestMessage::assistant(
            "previous turn",
            "grok-4.7",
            Some("portable reasoning".to_owned()),
        );
        assistant.reasoning = Some("openrouter thoughts".to_owned());
        assistant.reasoning_details = Some(vec![serde_json::json!({"type": "reasoning.text"})]);
        assistant.tool_calls = vec![
            ToolCallRequest::function("read_file", "{}")
                .with_id("call_1")
                .with_extra_content(serde_json::json!({"google": {"thought_signature": "sig"}})),
        ];

        let mut request = ChatCompletionRequest::new("grok-4.7", vec![assistant]);
        request.presence_penalty = Some(0.5);
        request.frequency_penalty = Some(0.3);
        request.reasoning_effort = Some(ReasoningEffort::None);
        request.service_tier = Some("priority".to_owned());
        request.reasoning = Some(ChatReasoningConfig::effort(ReasoningEffort::High));
        request.thinking = Some(ChatThinkingMode::enabled());
        request.prompt_cache_key = Some("stale-key".to_owned());
        request.prompt_cache_retention = Some("24h".to_owned());
        request.prompt_cache_options = Some(serde_json::json!({"mode": "implicit"}));
        request.cache_control = Some(CacheControl::ephemeral());
        request.session_id = Some("openrouter-session".to_owned());
        request.reasoning_history = Some("interleaved".to_owned());
        request.context_length_exceeded_behavior = Some("truncate".to_owned());
        request.tool_stream = Some(true);
        request.plugins = Some(vec![serde_json::json!({"id": "web"})]);
        request.provider = Some(serde_json::json!({"require_parameters": true}));

        provider_adapter(ModelProvider::Xai).sanitize_chat_request(&mut request);

        assert_eq!(request.presence_penalty, None);
        assert_eq!(request.frequency_penalty, None);
        assert_eq!(
            request.reasoning_effort,
            Some(ReasoningEffort::Low),
            "grok-4.7 rejects effort=none with HTTP 400 and must clamp to low"
        );
        assert_eq!(
            request.service_tier.as_deref(),
            Some("priority"),
            "xAI supports priority service_tier on Chat Completions"
        );
        assert!(request.reasoning.is_none());
        assert!(request.thinking.is_none());
        assert!(request.prompt_cache_key.is_none());
        assert!(request.prompt_cache_retention.is_none());
        assert!(request.prompt_cache_options.is_none());
        assert!(request.cache_control.is_none());
        assert!(request.session_id.is_none());
        assert!(request.reasoning_history.is_none());
        assert!(request.context_length_exceeded_behavior.is_none());
        assert!(request.tool_stream.is_none());
        assert!(request.plugins.is_none());
        assert!(request.provider.is_none());
        assert!(request.messages[0].model_id.is_none());
        assert!(request.messages[0].reasoning.is_none());
        assert!(request.messages[0].reasoning_details.is_none());
        assert_eq!(
            request.messages[0].reasoning_content.as_deref(),
            Some("portable reasoning")
        );
        assert!(request.messages[0].tool_calls[0].extra_content.is_none());

        // grok-4.3 preserves `none` and clamps `high`/`xhigh` to `medium`.
        let mut grok_43_none = ChatCompletionRequest::new("grok-4.3", Vec::new());
        grok_43_none.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::Xai).sanitize_chat_request(&mut grok_43_none);
        assert_eq!(grok_43_none.reasoning_effort, Some(ReasoningEffort::None));

        let mut grok_43_high = ChatCompletionRequest::new("grok-4.3", Vec::new());
        grok_43_high.reasoning_effort = Some(ReasoningEffort::Xhigh);
        provider_adapter(ModelProvider::Xai).sanitize_chat_request(&mut grok_43_high);
        assert_eq!(grok_43_high.reasoning_effort, Some(ReasoningEffort::Medium));

        // Non-reasoning model strips reasoning_effort completely.
        let mut non_reasoning =
            ChatCompletionRequest::new("grok-4.20-0309-non-reasoning", Vec::new());
        non_reasoning.reasoning_effort = Some(ReasoningEffort::High);
        provider_adapter(ModelProvider::Xai).sanitize_chat_request(&mut non_reasoning);
        assert_eq!(non_reasoning.reasoning_effort, None);
    }

    #[test]
    fn xai_patch_responses_request_clamps_unsupported_reasoning_effort() {
        let cases = [
            ("grok-4.7", ReasoningEffort::None, Some("low")),
            ("grok-4.7", ReasoningEffort::Minimal, Some("low")),
            ("grok-4.7", ReasoningEffort::Low, Some("low")),
            ("grok-4.7", ReasoningEffort::Medium, Some("medium")),
            ("grok-4.7", ReasoningEffort::High, Some("high")),
            ("grok-4.7", ReasoningEffort::Xhigh, Some("xhigh")),
            ("grok-4.7", ReasoningEffort::Max, Some("xhigh")),
            ("grok-4.7", ReasoningEffort::Ultra, Some("xhigh")),
            ("grok-4.6", ReasoningEffort::None, Some("low")),
            ("grok-4.6", ReasoningEffort::Ultra, Some("xhigh")),
            ("grok-4.5", ReasoningEffort::None, Some("low")),
            ("grok-4.5", ReasoningEffort::Xhigh, Some("high")),
            ("grok-4.5", ReasoningEffort::Max, Some("high")),
            ("grok-4.3", ReasoningEffort::None, Some("none")),
            ("grok-4.3", ReasoningEffort::Minimal, Some("low")),
            ("grok-4.3", ReasoningEffort::High, Some("medium")),
            ("grok-4.20-0309-non-reasoning", ReasoningEffort::High, None),
        ];

        for (model, effort, expected) in cases {
            let mut body = serde_json::json!({
                "model": model,
                "input": [{"type": "message", "role": "user", "content": "hi"}],
                "reasoning": {"effort": effort.as_str(), "summary": "concise"},
                "client_metadata": {"x-codex-turn-metadata": "leak"},
                "prompt_cache_retention": "24h",
            });
            provider_adapter(ModelProvider::Xai).patch_responses_request(
                &mut body,
                ResponsesRequestPolicy {
                    local_effort: Some(effort),
                    ..Default::default()
                },
            );
            assert!(body.get("client_metadata").is_none(), "{model}");
            assert!(body.get("prompt_cache_retention").is_none(), "{model}");
            assert_eq!(
                body.pointer("/reasoning/effort").and_then(Value::as_str),
                expected,
                "model={model} effort={effort:?}"
            );
            match expected {
                None => assert!(body.get("reasoning").is_none(), "{model}"),
                Some("none") => assert!(
                    body.pointer("/reasoning/summary").is_none(),
                    "reasoning.summary must be omitted when effort=none on {model}"
                ),
                Some(_) => assert_eq!(
                    body.pointer("/reasoning/summary").and_then(Value::as_str),
                    Some("concise"),
                    "reasoning.summary must be preserved for active reasoning on {model}"
                ),
            }
        }

        // Explicit ReasoningSummary::None removes reasoning.summary.
        let mut no_summary = serde_json::json!({
            "model": "grok-4.7",
            "input": [],
            "reasoning": {"effort": "high", "summary": "concise"}
        });
        provider_adapter(ModelProvider::Xai).patch_responses_request(
            &mut no_summary,
            ResponsesRequestPolicy {
                reasoning_summary: Some(ReasoningSummary::None),
                ..Default::default()
            },
        );
        assert_eq!(no_summary["reasoning"]["effort"], "high");
        assert!(no_summary["reasoning"].get("summary").is_none());
    }

    #[test]
    fn xai_patch_responses_request_strips_foreign_ciphertext_and_preserves_xai_items() {
        let codex_empty_id =
            encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex_1");
        let codex_summary_id =
            encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex_2");
        let messages_id =
            encode_reasoning_origin_id(ModelProvider::Xai, ApiBackend::Messages, "rs_msg_1");
        let xai_own_id =
            encode_reasoning_origin_id(ModelProvider::Xai, ApiBackend::Responses, "rs_xai_1");

        let mut body = serde_json::json!({
            "model": "grok-4.7",
            "input": [
                {
                    "type": "compaction",
                    "id": "cmp_xai_1",
                    "encrypted_content": "xai-compaction-blob"
                },
                {
                    "type": "reasoning",
                    "id": codex_empty_id,
                    "summary": [],
                    "encrypted_content": "codex-ciphertext-must-drop"
                },
                {
                    "type": "reasoning",
                    "id": codex_summary_id,
                    "summary": [{"type": "summary_text", "text": "visible codex summary"}],
                    "encrypted_content": "codex-ciphertext-must-strip"
                },
                {
                    "type": "reasoning",
                    "id": messages_id,
                    "summary": [],
                    "encrypted_content": "anthropic-signature-must-drop"
                },
                {
                    "type": "reasoning",
                    "id": xai_own_id,
                    "summary": [],
                    "encrypted_content": "xai-ciphertext-keep"
                },
                {
                    "type": "reasoning",
                    "id": "rs_raw_native",
                    "summary": [],
                    "encrypted_content": "xai-raw-keep"
                }
            ]
        });

        provider_adapter(ModelProvider::Xai)
            .patch_responses_request(&mut body, ResponsesRequestPolicy::default());

        let input = body["input"].as_array().expect("input array");
        assert_eq!(input.len(), 4, "two empty foreign shells must be dropped");

        // 0: xAI compaction item preserved verbatim.
        assert_eq!(input[0]["type"], "compaction");
        assert_eq!(input[0]["id"], "cmp_xai_1");
        assert_eq!(input[0]["encrypted_content"], "xai-compaction-blob");

        // 1: foreign reasoning with visible summary kept without ciphertext or foreign id.
        assert_eq!(input[1]["type"], "reasoning");
        assert!(input[1].get("encrypted_content").is_none());
        assert!(input[1].get("id").is_none());
        assert_eq!(input[1]["summary"][0]["text"], "visible codex summary");

        // 2: own xAI reasoning preserves ciphertext and strips internal origin prefix.
        assert_eq!(input[2]["type"], "reasoning");
        assert_eq!(input[2]["id"], "rs_xai_1");
        assert_eq!(input[2]["encrypted_content"], "xai-ciphertext-keep");

        // 3: raw native xAI reasoning untouched.
        assert_eq!(input[3]["id"], "rs_raw_native");
        assert_eq!(input[3]["encrypted_content"], "xai-raw-keep");
    }

    #[test]
    fn xai_sanitize_messages_strips_cache_control_unsigned_thinking_and_sampling() {
        let mut request = MessagesRequest {
            model: "grok-4.7".to_owned(),
            max_tokens: 4096,
            system: Some(SystemParam::Blocks(vec![TextBlock {
                r#type: "text".to_owned(),
                text: "system prompt".to_owned(),
                cache_control: Some(CacheControl::ephemeral()),
            }])),
            tools: Some(vec![ToolParam {
                tool_type: None,
                name: "read_file".to_owned(),
                description: Some("Read a file".to_owned()),
                input_schema: Some(serde_json::json!({"type": "object"})),
                cache_control: Some(CacheControl::ephemeral()),
                defer_loading: Some(true),
                extra: None,
            }]),
            messages: vec![
                Message {
                    role: MessageRole::User,
                    content: MessageContent::Blocks(vec![
                        ContentBlock::Text {
                            text: "hello".to_owned(),
                            cache_control: Some(CacheControl::ephemeral()),
                        },
                        ContentBlock::ToolResult {
                            tool_use_id: "tool_1".to_owned(),
                            content: ToolResultContent::Blocks(vec![ContentBlock::Text {
                                text: "nested result".to_owned(),
                                cache_control: Some(CacheControl::ephemeral()),
                            }]),
                            cache_control: Some(CacheControl::ephemeral()),
                        },
                    ]),
                },
                Message {
                    role: MessageRole::Assistant,
                    content: MessageContent::Blocks(vec![
                        ContentBlock::Thinking {
                            thinking: "unsigned foreign thought".to_owned(),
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
                },
            ],
            temperature: Some(0.7),
            top_p: Some(0.95),
            thinking: Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Summarized),
            }),
            output_config: Some(OutputConfig {
                effort: Some("max".to_owned()),
                format: None,
            }),
            cache_control: Some(CacheControl::ephemeral()),
            context_management: Some(serde_json::json!({"edits": [{"type": "compact_20260112"}]})),
            ..Default::default()
        };

        provider_adapter(ModelProvider::Xai).sanitize_messages_request(&mut request);

        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(
            !wire.to_string().contains("cache_control"),
            "xAI /v1/messages must not emit Anthropic cache_control breakpoints: {wire}"
        );
        assert!(wire.get("context_management").is_none());
        assert!(wire["tools"][0].get("defer_loading").is_none());
        assert_eq!(request.temperature, None);
        assert_eq!(request.top_p, None);
        assert_eq!(
            request
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref()),
            Some("xhigh")
        );

        let MessageContent::Blocks(assistant_blocks) = &request.messages[1].content else {
            panic!("expected blocks");
        };
        assert_eq!(
            assistant_blocks.len(),
            2,
            "unsigned thinking block must be stripped while signed thinking remains"
        );
        assert!(matches!(
            &assistant_blocks[0],
            ContentBlock::Thinking { signature, .. } if signature == "sig_valid"
        ));
    }

    #[test]
    fn xai_responses_stream_ignores_unknown_top_level_sse_event_types() {
        let adapter = provider_adapter(ModelProvider::Xai);
        let unknown_event =
            r#"{"type":"response.future_tool_call.in_progress","item_id":"item_1"}"#;
        let err = serde_json::from_str::<rs::ResponseStreamEvent>(unknown_event)
            .expect_err("unknown variant fails typed parse");
        assert!(
            adapter
                .ignores_unknown_response_event(&SamplingError::Serialization(err), unknown_event)
        );

        let malformed_known = r#"{"type":"response.completed","response":"not-an-object"}"#;
        let err = serde_json::from_str::<rs::ResponseStreamEvent>(malformed_known)
            .expect_err("malformed known variant fails typed parse");
        assert!(
            !adapter.ignores_unknown_response_event(
                &SamplingError::Serialization(err),
                malformed_known
            )
        );
    }
}
