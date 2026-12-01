//! OpenRouter gateway transport policy (`openrouter.ai/api/v1`,
//! `eu.openrouter.ai/api/v1`, `us.openrouter.ai/api/v1`).
//!
//! OpenRouter exposes OpenAI-compatible Chat Completions, stateless Responses
//! (`/api/v1/responses`), and Anthropic Messages (`/api/v1/messages`) behind
//! one gateway. This adapter stays strictly credential-free and handles only
//! wire-protocol normalization, attribution headers, prompt-cache/sticky-routing
//! controls, and cross-provider opaque-history sanitization.

use reqwest::RequestBuilder;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::Value;
use xai_grok_sampling_types::messages::{
    CacheControl, ContentBlock, MessageContent, MessagesRequest, SystemParam, ThinkingConfig,
    ToolResultContent,
};
use xai_grok_sampling_types::rs::ResponseFormat;
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ChatReasoningConfig, ModelProvider, ReasoningEffort,
    decode_reasoning_origin_id,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, ProviderRequestHeaders, ResponsesRequestPolicy,
    strip_foreign_chat_extensions, strip_unsigned_anthropic_thinking_blocks,
};

/// OpenRouter sticky-routing session header (<= 256 chars, activates 60-minute
/// turn-1 provider affinity alongside body `session_id`).
pub(crate) const OPENROUTER_SESSION_ID_HEADER: &str = "x-session-id";
pub(crate) const OPENROUTER_HTTP_REFERER: &str = "https://github.com/mweinbach/open-grok";
pub(crate) const OPENROUTER_APP_TITLE: &str = "Open Grok";
pub(crate) const OPENROUTER_APP_CATEGORIES: &str = "cli-agent";
const OPENROUTER_MAX_SESSION_ID_LEN: usize = 256;

/// OpenRouter gateway adapter covering Chat Completions, stateless Responses,
/// and Anthropic Messages.
#[derive(Debug)]
pub struct OpenRouterProvider;

impl ProviderAdapter for OpenRouterProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::OpenRouter
    }

    /// Emit canonical OpenRouter app-attribution headers (`HTTP-Referer`,
    /// `X-OpenRouter-Title`, `X-OpenRouter-Categories`) without overriding
    /// user-configured `extra_headers`, supply `anthropic-version` on Messages
    /// routes, and strip private `x-grok-*` headers.
    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);
        headers
            .entry("http-referer")
            .or_insert_with(|| HeaderValue::from_static(OPENROUTER_HTTP_REFERER));
        if !headers.contains_key("x-openrouter-title") && !headers.contains_key("x-title") {
            headers.insert(
                HeaderName::from_static("x-openrouter-title"),
                HeaderValue::from_static(OPENROUTER_APP_TITLE),
            );
        }
        headers
            .entry("x-openrouter-categories")
            .or_insert_with(|| HeaderValue::from_static(OPENROUTER_APP_CATEGORIES));
        if config.api_backend == ApiBackend::Messages {
            headers
                .entry("anthropic-version")
                .or_insert_with(|| HeaderValue::from_static(ANTHROPIC_VERSION));
        }
    }

    fn apply_request_headers(
        &self,
        builder: RequestBuilder,
        headers: ProviderRequestHeaders<'_>,
    ) -> RequestBuilder {
        let affinity_id = headers
            .cache_affinity_id
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .or_else(|| {
                let trimmed = headers.session_id.trim();
                (!trimmed.is_empty()).then_some(trimmed)
            });
        self.apply_parent_session_affinity_headers(builder, affinity_id, headers.parent_session_id)
    }

    /// Attach OpenRouter's `x-session-id` header (truncated/validated to
    /// <= 256 chars) without emitting any `x-grok-*` metadata.
    fn apply_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
    ) -> RequestBuilder {
        let Some(value) = session_id.and_then(normalize_openrouter_session_id) else {
            return builder;
        };
        if HeaderValue::from_str(&value).is_ok() {
            builder.header(OPENROUTER_SESSION_ID_HEADER, value)
        } else {
            builder
        }
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        strip_foreign_chat_extensions(request, ModelProvider::OpenRouter);
        request.search_parameters = None;

        // Preserve valid OpenRouter service tiers (`auto`, `default`, `flex`,
        // `priority`/`fast`, `ultrafast`) and drop unrecognized values.
        request.service_tier = request
            .service_tier
            .as_deref()
            .and_then(normalize_openrouter_service_tier)
            .map(str::to_owned);

        // Keep non-empty `prompt_cache_key` for sticky routing and populate
        // `session_id` (<= 256 chars) from explicit session/cache affinity.
        request.prompt_cache_key = request
            .prompt_cache_key
            .take()
            .map(|key| key.trim().to_owned())
            .filter(|key| !key.is_empty());
        request.session_id = request
            .session_id
            .as_deref()
            .and_then(normalize_openrouter_session_id)
            .or_else(|| {
                request
                    .prompt_cache_key
                    .as_deref()
                    .and_then(normalize_openrouter_session_id)
            })
            .or_else(|| {
                request
                    .x_grok_cache_affinity_id
                    .as_deref()
                    .and_then(normalize_openrouter_session_id)
            })
            .or_else(|| {
                request
                    .x_grok_session_id
                    .as_deref()
                    .and_then(normalize_openrouter_session_id)
            });

        // Enable top-level automatic prompt caching on models that benefit
        // from explicit/rolling breakpoints without overwriting caller choices.
        if request.cache_control.is_none()
            && request
                .model
                .as_deref()
                .is_some_and(model_benefits_from_auto_cache_control)
        {
            request.cache_control = Some(CacheControl::ephemeral());
        }

        // Disable OpenRouter's silent auto-enabled `context-compression`
        // (`middle-out`) plugin unless explicitly configured so Open Grok's
        // compaction host stays the single source of truth.
        ensure_chat_context_compression_disabled(&mut request.plugins);

        // Require upstream parameter support when sending `json_schema` so
        // OpenRouter never routes structured outputs to an endpoint that drops
        // or rejects JSON Schema.
        if matches!(
            request.response_format,
            Some(ResponseFormat::JsonSchema { .. })
        ) {
            ensure_provider_require_parameters(&mut request.provider);
        }

        // Map top-level `reasoning_effort` onto OpenRouter's nested
        // `reasoning.effort` object (mutually exclusive on OpenRouter).
        let effort = request.reasoning_effort.take().or_else(|| {
            request
                .reasoning
                .as_ref()
                .and_then(|reasoning| reasoning.effort)
        });
        if let Some(effort) = effort {
            request.reasoning = Some(ChatReasoningConfig::effort(
                normalize_openrouter_reasoning_effort(effort),
            ));
        }

        for message in &mut request.messages {
            message.model_id = None;
            if message
                .reasoning_details
                .as_ref()
                .is_some_and(Vec::is_empty)
            {
                message.reasoning_details = None;
            }
            if message.reasoning_details.is_some() {
                // Replay structured `reasoning_details` verbatim without
                // conflicting plaintext `reasoning` / `reasoning_content`.
                message.reasoning = None;
                message.reasoning_content = None;
            } else if message.reasoning.is_none() {
                message.reasoning = message.reasoning_content.take();
            } else {
                message.reasoning_content = None;
            }
        }
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        patch_openrouter_responses_request(request_body, policy);
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        strip_unsigned_anthropic_thinking_blocks(request);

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

        // Anthropic Messages rejects `temperature` / `top_p` / `top_k` while
        // extended or adaptive thinking is active.
        let thinking_enabled = matches!(
            request.thinking,
            Some(ThinkingConfig::Enabled { .. } | ThinkingConfig::Adaptive { .. })
        );
        if thinking_enabled {
            request.temperature = None;
            request.top_p = None;
            request.top_k = None;
        }

        let is_anthropic = is_anthropic_model(&request.model);
        if let Some(tools) = request.tools.as_mut() {
            for tool in tools.iter_mut() {
                // Anthropic rejects `cache_control` on deferred tools (HTTP 400).
                if tool.defer_loading == Some(true) {
                    tool.cache_control = None;
                }
                if !is_anthropic {
                    strip_cache_control_ttl(tool.cache_control.as_mut());
                }
            }
        }

        // Preserve top-level and block-level `cache_control` across Messages
        // requests; only Anthropic supports extended `ttl` (e.g. `"1h"`).
        if !is_anthropic {
            strip_cache_control_ttl(request.cache_control.as_mut());
            if let Some(SystemParam::Blocks(blocks)) = request.system.as_mut() {
                for block in blocks {
                    strip_cache_control_ttl(block.cache_control.as_mut());
                }
            }
            for message in &mut request.messages {
                if let MessageContent::Blocks(blocks) = &mut message.content {
                    strip_content_blocks_cache_ttl(blocks);
                }
            }
        }
    }
}

pub(crate) fn normalize_openrouter_reasoning_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::Ultra => ReasoningEffort::Max,
        other => other,
    }
}

/// Validate and cap an OpenRouter sticky-routing session ID to <= 256 chars,
/// rejecting blank or control-character values so body and header stay safe.
fn normalize_openrouter_session_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return None;
    }
    let truncated: String = trimmed
        .chars()
        .take(OPENROUTER_MAX_SESSION_ID_LEN)
        .collect();
    (!truncated.is_empty()).then_some(truncated)
}

/// Normalize OpenRouter `service_tier` values (`auto`, `default`, `flex`,
/// `priority` / alias `fast`, `ultrafast`). Unknown or blank values fail closed.
fn normalize_openrouter_service_tier(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Some("auto"),
        "default" => Some("default"),
        "flex" => Some("flex"),
        "priority" | "fast" => Some("priority"),
        "ultrafast" => Some("ultrafast"),
        _ => None,
    }
}

/// Models routed via OpenRouter that benefit from top-level automatic
/// `cache_control: {"type": "ephemeral"}` prompt caching:
/// - Anthropic Claude (`anthropic/*`)
/// - Alibaba Qwen (`qwen/*`) and `deepseek/deepseek-v3.2`
/// - Google Gemini (`google/*`)
///
/// OpenAI models (e.g. GPT-5.6+ with 1.25x automatic cache-write pricing) and
/// generic endpoints are deliberately excluded unless explicitly requested.
fn model_benefits_from_auto_cache_control(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.starts_with("anthropic/")
        || lower.starts_with("qwen/")
        || lower.starts_with("google/")
        || lower == "deepseek/deepseek-v3.2"
        || lower.starts_with("deepseek/deepseek-v3.2:")
        || lower.starts_with("deepseek/deepseek-v3.2-")
}

fn is_anthropic_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.starts_with("anthropic/") || lower.starts_with("claude-") || lower.starts_with("claude_")
}

fn ensure_chat_context_compression_disabled(plugins: &mut Option<Vec<Value>>) {
    let list = plugins.get_or_insert_with(Vec::new);
    let already_configured = list.iter().any(|entry| {
        entry
            .get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| id.eq_ignore_ascii_case("context-compression"))
    });
    if !already_configured {
        list.push(serde_json::json!({
            "id": "context-compression",
            "enabled": false,
        }));
    }
}

fn ensure_json_context_compression_disabled(body: &mut serde_json::Map<String, Value>) {
    let needs_default = match body.get("plugins").and_then(Value::as_array) {
        Some(list) => !list.iter().any(|entry| {
            entry
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| id.eq_ignore_ascii_case("context-compression"))
        }),
        None => true,
    };
    if !needs_default {
        return;
    }
    let disabled = serde_json::json!({
        "id": "context-compression",
        "enabled": false,
    });
    if let Some(list) = body.get_mut("plugins").and_then(Value::as_array_mut) {
        list.push(disabled);
    } else {
        body.insert("plugins".to_owned(), Value::Array(vec![disabled]));
    }
}

fn ensure_provider_require_parameters(provider: &mut Option<Value>) {
    match provider {
        Some(Value::Object(map)) => {
            map.entry("require_parameters".to_owned())
                .or_insert(Value::Bool(true));
        }
        _ => {
            *provider = Some(serde_json::json!({ "require_parameters": true }));
        }
    }
}

fn ensure_json_provider_require_parameters(body: &mut serde_json::Map<String, Value>) {
    if let Some(map) = body.get_mut("provider").and_then(Value::as_object_mut) {
        map.entry("require_parameters".to_owned())
            .or_insert(Value::Bool(true));
    } else {
        body.insert(
            "provider".to_owned(),
            serde_json::json!({ "require_parameters": true }),
        );
    }
}

fn strip_cache_control_ttl(cache_control: Option<&mut CacheControl>) {
    if let Some(cc) = cache_control {
        cc.ttl = None;
    }
}

fn strip_content_blocks_cache_ttl(blocks: &mut [ContentBlock]) {
    for block in blocks {
        match block {
            ContentBlock::Text { cache_control, .. }
            | ContentBlock::Image { cache_control, .. }
            | ContentBlock::Document { cache_control, .. }
            | ContentBlock::ToolUse { cache_control, .. } => {
                strip_cache_control_ttl(cache_control.as_mut());
            }
            ContentBlock::ToolResult {
                cache_control,
                content,
                ..
            } => {
                strip_cache_control_ttl(cache_control.as_mut());
                if let ToolResultContent::Blocks(nested) = content {
                    strip_content_blocks_cache_ttl(nested);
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

/// Shape an OpenRouter `/api/v1/responses` request body:
/// - Enforce statelessness (`store: false`, remove `previous_response_id` and
///   unsupported OpenAI/Codex-only state fields).
/// - Preserve `prompt_cache_key`, populate `session_id` (<= 256 chars), attach
///   top-level `cache_control` on eligible models, disable silent
///   `context-compression`, and merge `provider.require_parameters = true` for
///   `json_schema` structured outputs.
/// - Normalize `service_tier` and `reasoning` (`effort` / `summary`).
/// - Strip foreign `encrypted_content` / `signature` reasoning items via
///   `decode_reasoning_origin_id` while unwrapping OpenRouter's own stamped IDs.
pub(crate) fn patch_openrouter_responses_request(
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
        "previous_response_id",
        "prompt",
        "prompt_cache_retention",
        "safety_identifier",
        "stream_options",
        "stream_tool_calls",
        "truncation",
    ] {
        body.remove(field);
    }

    // OpenRouter Responses is strictly stateless (`store: true` returns 400).
    body.insert("store".to_owned(), Value::Bool(false));

    // Normalize `service_tier` if present.
    if let Some(raw_tier) = body
        .get("service_tier")
        .and_then(Value::as_str)
        .map(str::to_owned)
    {
        match normalize_openrouter_service_tier(&raw_tier) {
            Some(tier) => {
                body.insert("service_tier".to_owned(), Value::String(tier.to_owned()));
            }
            None => {
                body.remove("service_tier");
            }
        }
    } else {
        body.remove("service_tier");
    }

    // Preserve non-empty `prompt_cache_key` and populate `session_id` (<= 256 chars).
    let prompt_cache_key = body
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .map(str::to_owned);
    match prompt_cache_key.as_deref() {
        Some(key) => {
            body.insert("prompt_cache_key".to_owned(), Value::String(key.to_owned()));
        }
        None => {
            body.remove("prompt_cache_key");
        }
    }
    let session_id = body
        .get("session_id")
        .and_then(Value::as_str)
        .and_then(normalize_openrouter_session_id)
        .or_else(|| {
            prompt_cache_key
                .as_deref()
                .and_then(normalize_openrouter_session_id)
        })
        .or_else(|| {
            policy
                .session_id
                .as_deref()
                .and_then(normalize_openrouter_session_id)
        });
    match session_id {
        Some(id) => {
            body.insert("session_id".to_owned(), Value::String(id));
        }
        None => {
            body.remove("session_id");
        }
    }

    // Top-level automatic prompt caching on eligible model families.
    let has_cache_control = body.get("cache_control").is_some_and(|v| !v.is_null());
    if !has_cache_control
        && body
            .get("model")
            .and_then(Value::as_str)
            .is_some_and(model_benefits_from_auto_cache_control)
    {
        body.insert(
            "cache_control".to_owned(),
            serde_json::json!({ "type": "ephemeral" }),
        );
    }

    // Disable silent `context-compression` unless explicitly configured.
    ensure_json_context_compression_disabled(body);

    // Require parameter support when sending `text.format.type == "json_schema"`.
    let requires_json_schema = body
        .get("text")
        .and_then(|text| text.get("format"))
        .and_then(|format| format.get("type"))
        .and_then(Value::as_str)
        == Some("json_schema");
    if requires_json_schema {
        ensure_json_provider_require_parameters(body);
    }

    // Defense-in-depth: strip foreign encrypted reasoning and unwrap OpenRouter's
    // own provenance prefix before reaching the gateway.
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        sanitize_openrouter_responses_input_reasoning(input);
    }

    // Strip xAI-only `x_search` and Codex-only `external_web_access`.
    if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
        tools.retain_mut(|tool| match tool.get("type").and_then(Value::as_str) {
            Some("x_search") => false,
            Some("web_search") => {
                if let Some(obj) = tool.as_object_mut() {
                    obj.remove("external_web_access");
                }
                true
            }
            _ => true,
        });
    }
    if body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty)
    {
        body.remove("tools");
    }

    let resolved_effort = policy
        .local_effort
        .map(|effort| normalize_openrouter_reasoning_effort(effort).as_str())
        .or_else(|| {
            body.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(Value::as_str)
                .and_then(|raw| raw.parse::<ReasoningEffort>().ok())
                .map(|effort| normalize_openrouter_reasoning_effort(effort).as_str())
        });
    let resolved_summary = policy
        .reasoning_summary
        .and_then(|summary| summary.wire_value());

    if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
        // Chat-only `exclude` is ignored on Responses.
        reasoning.remove("exclude");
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
                // Never transmit both `effort` and `max_tokens` simultaneously.
                reasoning.remove("max_tokens");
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

fn sanitize_openrouter_responses_input_reasoning(input: &mut Vec<Value>) {
    input.retain_mut(|item| {
        if item.get("type").and_then(Value::as_str) != Some("reasoning") {
            return true;
        }
        let Some(obj) = item.as_object_mut() else {
            return true;
        };
        let encoded_id = obj
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let (origin_provider, origin_backend, raw_id) = decode_reasoning_origin_id(&encoded_id);
        let raw_id = raw_id.to_owned();
        let foreign_provider =
            origin_provider.is_some_and(|provider| provider != ModelProvider::OpenRouter);
        let foreign_backend =
            origin_backend.is_some_and(|backend| backend != ApiBackend::Responses);
        let legacy_xai_tco = origin_provider.is_none() && raw_id.starts_with("tco_");
        let empty_id_encrypted =
            origin_provider.is_none() && raw_id.is_empty() && obj.contains_key("encrypted_content");

        if foreign_provider || foreign_backend || legacy_xai_tco || empty_id_encrypted {
            obj.remove("encrypted_content");
            obj.remove("signature");
            obj.remove("id");
            let has_visible_summary = obj
                .get("summary")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
            let has_visible_content = match obj.get("content") {
                Some(Value::Array(arr)) => !arr.is_empty(),
                Some(Value::String(text)) => !text.is_empty(),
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
    use xai_grok_sampling_types::messages::{
        Message, MessageRole, OutputConfig, OutputFormat, TextBlock, ThinkingDisplay, ToolParam,
    };
    use xai_grok_sampling_types::rs::ResponseFormatJsonSchema;
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest, ToolDefinition};
    use xai_grok_sampling_types::{
        ChatThinkingMode, HostedToolDialect, ModelWireCapabilities, PromptCacheKeyMode,
        ReasoningSummary, ResponsesDialect, ToolSearchCapability, encode_reasoning_origin_id,
    };

    fn test_request_headers<'a>(
        session_id: &'a str,
        cache_affinity_id: Option<&'a str>,
    ) -> ProviderRequestHeaders<'a> {
        ProviderRequestHeaders {
            conv_id: "conv-1",
            req_id: "req-1",
            model_id: "anthropic/claude-sonnet-4.5",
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
    fn openrouter_profile_supports_three_backends_and_denies_xai() {
        let adapter = provider_adapter(ModelProvider::OpenRouter);
        for backend in [
            ApiBackend::ChatCompletions,
            ApiBackend::Responses,
            ApiBackend::Messages,
        ] {
            assert!(
                adapter.validate_backend(&backend).is_ok(),
                "OpenRouter must support {backend:?}"
            );
            assert!(!adapter.supports_turn_state(&backend));
        }
        assert!(
            adapter
                .validate_backend(&ApiBackend::GoogleAiStudio)
                .is_err()
        );

        let profile = adapter.profile();
        assert_eq!(
            profile.responses_dialect(),
            Some(ResponsesDialect::OpenRouter)
        );
        assert_eq!(
            profile.hosted_tool_dialect,
            Some(HostedToolDialect::OpenRouter)
        );
        assert_eq!(
            profile.tool_search,
            ToolSearchCapability::OpenRouterToolSearch
        );
        assert_eq!(
            profile.prompt_cache.cache_key_mode,
            PromptCacheKeyMode::ChatSessionIdAndResponses
        );
        assert!(profile.prompt_cache.explicit_chat_cache_control);
        assert!(profile.prompt_cache.explicit_messages_cache_control);
        assert!(profile.prompt_cache.uses_session_affinity_headers);
        assert!(!profile.allows_xai_services());
        assert!(profile.session_auth.is_api_key_only());
        assert_eq!(
            adapter.prompt_cache_key_for_backend(Some("sess-1"), ApiBackend::ChatCompletions),
            Some("sess-1".to_owned())
        );
        assert_eq!(
            adapter.prompt_cache_key_for_backend(Some("sess-1"), ApiBackend::Responses),
            Some("sess-1".to_owned())
        );
    }

    #[test]
    fn openrouter_default_headers_emit_canonical_attribution_and_messages_version() {
        fn headers_for(backend: ApiBackend, preset: &[(&'static str, &'static str)]) -> HeaderMap {
            let mut headers = HeaderMap::new();
            headers.insert("x-grok-session-id", HeaderValue::from_static("private"));
            for (name, value) in preset {
                headers.insert(
                    HeaderName::from_static(name),
                    HeaderValue::from_static(value),
                );
            }
            provider_adapter(ModelProvider::OpenRouter).apply_default_headers(
                &mut headers,
                &SamplerConfig {
                    api_backend: backend,
                    provider: ModelProvider::OpenRouter,
                    ..Default::default()
                },
            );
            headers
        }

        let header = |headers: &HeaderMap, name: &str| {
            headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned)
        };

        let chat = headers_for(ApiBackend::ChatCompletions, &[]);
        assert_eq!(
            header(&chat, "http-referer").as_deref(),
            Some(OPENROUTER_HTTP_REFERER)
        );
        assert_eq!(
            header(&chat, "x-openrouter-title").as_deref(),
            Some(OPENROUTER_APP_TITLE)
        );
        assert_eq!(
            header(&chat, "x-openrouter-categories").as_deref(),
            Some(OPENROUTER_APP_CATEGORIES)
        );
        assert!(chat.get("x-grok-session-id").is_none());
        assert!(chat.get("anthropic-version").is_none());

        let responses = headers_for(ApiBackend::Responses, &[]);
        assert_eq!(
            header(&responses, "x-openrouter-title").as_deref(),
            Some(OPENROUTER_APP_TITLE)
        );
        assert!(responses.get("anthropic-version").is_none());

        let messages = headers_for(ApiBackend::Messages, &[]);
        assert_eq!(
            header(&messages, "anthropic-version").as_deref(),
            Some(ANTHROPIC_VERSION)
        );
        assert_eq!(
            header(&messages, "x-openrouter-title").as_deref(),
            Some(OPENROUTER_APP_TITLE)
        );
        assert_eq!(
            header(&messages, "x-openrouter-categories").as_deref(),
            Some(OPENROUTER_APP_CATEGORIES)
        );

        // Explicit user `extra_headers` must win over defaults.
        let custom = headers_for(
            ApiBackend::Messages,
            &[
                ("http-referer", "https://custom.example"),
                ("x-openrouter-title", "Custom Client"),
                ("x-openrouter-categories", "ide-agent"),
                ("anthropic-version", "2025-01-01"),
            ],
        );
        assert_eq!(
            header(&custom, "http-referer").as_deref(),
            Some("https://custom.example")
        );
        assert_eq!(
            header(&custom, "x-openrouter-title").as_deref(),
            Some("Custom Client")
        );
        assert_eq!(
            header(&custom, "x-openrouter-categories").as_deref(),
            Some("ide-agent")
        );
        assert_eq!(
            header(&custom, "anthropic-version").as_deref(),
            Some("2025-01-01")
        );

        // Legacy `x-title` override should not be duplicated with `x-openrouter-title`.
        let legacy_title = headers_for(ApiBackend::ChatCompletions, &[("x-title", "Legacy App")]);
        assert_eq!(
            header(&legacy_title, "x-title").as_deref(),
            Some("Legacy App")
        );
        assert!(legacy_title.get("x-openrouter-title").is_none());
    }

    #[test]
    fn openrouter_session_affinity_emits_bounded_x_session_id_without_x_grok_leak() {
        let client = reqwest::Client::new();
        let adapter = provider_adapter(ModelProvider::OpenRouter);

        let req = adapter
            .apply_request_headers(
                client.post("https://openrouter.ai/api/v1/chat/completions"),
                test_request_headers("sess-1", Some("affinity-fork-1")),
            )
            .build()
            .expect("builds");
        assert_eq!(
            req.headers()
                .get(OPENROUTER_SESSION_ID_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("affinity-fork-1")
        );
        assert!(
            req.headers()
                .keys()
                .all(|k| !k.as_str().starts_with("x-grok-")),
            "x-grok-* headers must never leak to OpenRouter"
        );

        // Whitespace-only affinity falls back to session_id.
        let req = adapter
            .apply_request_headers(
                client.post("https://openrouter.ai/api/v1/responses"),
                test_request_headers("sess-2", Some("   ")),
            )
            .build()
            .expect("builds");
        assert_eq!(
            req.headers()
                .get(OPENROUTER_SESSION_ID_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("sess-2")
        );

        // Overlong session IDs are truncated deterministically to <= 256 chars.
        let overlong = "a".repeat(310);
        let req = adapter
            .apply_session_affinity_headers(
                client.post("https://openrouter.ai/api/v1/messages"),
                Some(&overlong),
            )
            .build()
            .expect("builds");
        let emitted = req
            .headers()
            .get(OPENROUTER_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("header present");
        assert_eq!(emitted.len(), OPENROUTER_MAX_SESSION_ID_LEN);

        // Blank or control-character IDs omit `x-session-id` (safe for auxiliary calls).
        for bad in [None, Some(""), Some("  "), Some("sess\r\ninjected")] {
            let req = adapter
                .apply_session_affinity_headers(
                    client.post("https://openrouter.ai/api/v1/chat/completions"),
                    bad,
                )
                .build()
                .expect("builds");
            assert!(
                req.headers().get(OPENROUTER_SESSION_ID_HEADER).is_none(),
                "unexpected x-session-id for {bad:?}"
            );
        }
    }

    #[test]
    fn openrouter_uses_nested_reasoning_and_message_field() {
        let mut assistant = ChatRequestMessage::assistant(
            "previous turn",
            "anthropic/claude-sonnet-4",
            Some("prior thoughts".to_owned()),
        );
        let mut tool_call = ToolCallRequest::function("lookup", r#"{"key":"a"}"#).with_id("call_1");
        tool_call.extra_content = Some(serde_json::json!({"google": {"thought_signature": "sig"}}));
        assistant.tool_calls.push(tool_call);

        let mut request = ChatCompletionRequest::new("anthropic/claude-sonnet-4", vec![assistant]);
        request.temperature = Some(0.2);
        request.reasoning_effort = Some(ReasoningEffort::Ultra);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
        request.tool_stream = Some(true);
        request.reasoning_history = Some("preserved".to_owned());
        request.context_length_exceeded_behavior = Some("error".to_owned());
        request.prompt_cache_options = Some(serde_json::json!({"mode": "implicit"}));
        request.prompt_cache_retention = Some("24h".to_owned());
        request.tools = Some(vec![ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }),
        )]);

        provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.service_tier.as_deref(), Some("priority"));
        assert!(request.thinking.is_none());
        assert!(request.tool_stream.is_none());
        assert!(request.reasoning_history.is_none());
        assert!(request.context_length_exceeded_behavior.is_none());
        assert!(request.prompt_cache_options.is_none());
        assert!(request.prompt_cache_retention.is_none());
        assert!(request.messages[0].tool_calls[0].extra_content.is_none());
        assert_eq!(request.reasoning_effort, None);
        assert_eq!(
            request.reasoning,
            Some(ChatReasoningConfig::effort(ReasoningEffort::Max))
        );
        assert_eq!(
            request.messages[0].reasoning.as_deref(),
            Some("prior thoughts")
        );
        assert!(request.messages[0].reasoning_content.is_none());
        assert_eq!(request.temperature, Some(0.2));

        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire.get("reasoning_effort").is_none());
        assert_eq!(wire["reasoning"]["effort"], "max");
        assert_eq!(wire["service_tier"], "priority");
        assert!(wire.get("thinking").is_none());
        assert_eq!(wire["messages"][0]["reasoning"], "prior thoughts");
        assert!(wire["messages"][0].get("reasoning_content").is_none());
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");

        // Service tier normalization: `fast` -> `priority`, valid tiers survive, unknown drops.
        for (input, expected) in [
            ("auto", Some("auto")),
            ("default", Some("default")),
            ("flex", Some("flex")),
            ("fast", Some("priority")),
            ("PRIORITY", Some("priority")),
            ("ultrafast", Some("ultrafast")),
            ("unknown-tier", None),
            ("   ", None),
        ] {
            let mut tier_req = ChatCompletionRequest::new("openai/gpt-4o", Vec::new());
            tier_req.service_tier = Some(input.to_owned());
            provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut tier_req);
            assert_eq!(tier_req.service_tier.as_deref(), expected, "tier={input}");
        }

        let mut none_off = ChatCompletionRequest::new(
            "anthropic/claude-sonnet-4",
            vec![ChatRequestMessage::user("hi")],
        );
        none_off.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut none_off);
        assert_eq!(none_off.reasoning_effort, None);
        assert_eq!(
            none_off.reasoning,
            Some(ChatReasoningConfig::effort(ReasoningEffort::None))
        );

        let mut unset =
            ChatCompletionRequest::new("openai/gpt-4o", vec![ChatRequestMessage::user("hi")]);
        provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut unset);
        assert!(unset.reasoning.is_none());
        assert!(unset.reasoning_effort.is_none());

        for effort in [
            ReasoningEffort::None,
            ReasoningEffort::Minimal,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::Xhigh,
            ReasoningEffort::Max,
            ReasoningEffort::Ultra,
        ] {
            let expected = if effort == ReasoningEffort::Ultra {
                ReasoningEffort::Max
            } else {
                effort
            };
            for nested in [false, true] {
                let mut request = ChatCompletionRequest::new("model", Vec::new());
                request.reasoning = Some(ChatReasoningConfig::effort(if nested {
                    effort
                } else {
                    ReasoningEffort::Medium
                }));
                if !nested {
                    request.reasoning_effort = Some(effort);
                }
                provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut request);
                let wire = serde_json::to_value(request).expect("serializes");
                assert!(wire.get("reasoning_effort").is_none());
                assert_eq!(wire["reasoning"]["effort"], expected.as_str());
            }
        }
    }

    #[test]
    fn openrouter_chat_preserves_reasoning_details_verbatim_without_plaintext_conflict() {
        let details = vec![
            serde_json::json!({
                "type": "reasoning.text",
                "text": "Checking Cargo.toml first.",
                "signature": "EqoBCkgIARAB...",
                "format": "anthropic-claude-v1",
                "index": 0
            }),
            serde_json::json!({
                "type": "reasoning.encrypted",
                "data": "CiQBh2t7...",
                "format": "anthropic-claude-v1",
                "index": 1
            }),
        ];
        let mut signed_assistant = ChatRequestMessage::assistant(
            "",
            "anthropic/claude-sonnet-4.5",
            Some("duplicated plaintext".to_owned()),
        );
        signed_assistant.reasoning = Some("stale plaintext".to_owned());
        signed_assistant.reasoning_details = Some(details.clone());

        let mut empty_details_assistant = ChatRequestMessage::assistant(
            "fallback",
            "openai/gpt-5",
            Some("fallback plaintext".to_owned()),
        );
        empty_details_assistant.reasoning_details = Some(Vec::new());

        let mut request = ChatCompletionRequest::new(
            "anthropic/claude-sonnet-4.5",
            vec![signed_assistant, empty_details_assistant],
        );
        provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut request);

        assert_eq!(request.messages[0].reasoning_details, Some(details.clone()));
        assert!(request.messages[0].reasoning.is_none());
        assert!(request.messages[0].reasoning_content.is_none());

        assert!(request.messages[1].reasoning_details.is_none());
        assert_eq!(
            request.messages[1].reasoning.as_deref(),
            Some("fallback plaintext")
        );
        assert!(request.messages[1].reasoning_content.is_none());

        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(
            wire["messages"][0]["reasoning_details"],
            serde_json::json!(details)
        );
        assert!(wire["messages"][0].get("reasoning").is_none());
        assert!(wire["messages"][0].get("reasoning_content").is_none());
    }

    #[test]
    fn openrouter_chat_sets_session_id_cache_control_plugins_and_require_parameters() {
        let mut request = ChatCompletionRequest::new(
            "anthropic/claude-sonnet-4.5",
            vec![ChatRequestMessage::user("return json")],
        );
        request.prompt_cache_key = Some("sess-sticky-1".to_owned());
        request.response_format = Some(ResponseFormat::JsonSchema {
            json_schema: ResponseFormatJsonSchema {
                description: None,
                name: "result".to_owned(),
                schema: Some(serde_json::json!({"type": "object"})),
                strict: Some(true),
            },
        });
        request.provider = Some(serde_json::json!({"only": ["Anthropic"]}));

        provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut request);

        assert_eq!(request.prompt_cache_key.as_deref(), Some("sess-sticky-1"));
        assert_eq!(request.session_id.as_deref(), Some("sess-sticky-1"));
        assert_eq!(request.cache_control, Some(CacheControl::ephemeral()));
        assert_eq!(
            request.provider,
            Some(serde_json::json!({
                "only": ["Anthropic"],
                "require_parameters": true
            }))
        );
        assert_eq!(
            request.plugins,
            Some(vec![serde_json::json!({
                "id": "context-compression",
                "enabled": false
            })])
        );

        // Eligible models receive automatic `cache_control`; ineligible models
        // (such as OpenAI GPT-5.6+ or Llama) do not.
        for (model, expects_cache_control) in [
            ("anthropic/claude-opus-4.5", true),
            ("qwen/qwen3-coder-plus", true),
            ("google/gemini-2.5-pro", true),
            ("deepseek/deepseek-v3.2", true),
            ("openai/gpt-5.6", false),
            ("meta-llama/llama-3.3-70b-instruct", false),
        ] {
            let mut req = ChatCompletionRequest::new(model, Vec::new());
            provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut req);
            assert_eq!(
                req.cache_control.is_some(),
                expects_cache_control,
                "model={model}"
            );
        }

        // Explicit `cache_control`, explicit `context-compression`, and overlong
        // affinity IDs are honored cleanly.
        let mut custom = ChatCompletionRequest::new("anthropic/claude-sonnet-4.5", Vec::new());
        custom.x_grok_cache_affinity_id = Some("x".repeat(300));
        custom.cache_control = Some(CacheControl::ephemeral_with_ttl("1h"));
        custom.plugins = Some(vec![
            serde_json::json!({"id": "file-parser", "pdf": {"engine": "native"}}),
            serde_json::json!({"id": "context-compression", "enabled": true}),
        ]);
        custom.response_format = Some(ResponseFormat::JsonObject);

        provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut custom);

        assert_eq!(
            custom.session_id.as_deref().map(str::len),
            Some(OPENROUTER_MAX_SESSION_ID_LEN)
        );
        assert_eq!(
            custom.cache_control,
            Some(CacheControl::ephemeral_with_ttl("1h"))
        );
        assert_eq!(
            custom.plugins,
            Some(vec![
                serde_json::json!({"id": "file-parser", "pdf": {"engine": "native"}}),
                serde_json::json!({"id": "context-compression", "enabled": true}),
            ])
        );
        assert!(
            custom.provider.is_none(),
            "JsonObject must not force provider.require_parameters"
        );
    }

    #[test]
    fn openrouter_responses_patches_stateless_wire_provenance_cache_and_schema() {
        let codex_encrypted_only =
            encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex_1");
        let codex_with_summary =
            encode_reasoning_origin_id(ModelProvider::Codex, ApiBackend::Responses, "rs_codex_2");
        let openrouter_chat_origin = encode_reasoning_origin_id(
            ModelProvider::OpenRouter,
            ApiBackend::ChatCompletions,
            "rs_chat",
        );
        let openrouter_native =
            encode_reasoning_origin_id(ModelProvider::OpenRouter, ApiBackend::Responses, "rs_or_1");

        let mut request = serde_json::json!({
            "model": "anthropic/claude-sonnet-4.5",
            "store": true,
            "previous_response_id": "resp_prev",
            "conversation": "conv_1",
            "background": true,
            "truncation": "auto",
            "prompt_cache_retention": "24h",
            "client_metadata": {"x-codex-turn-metadata": "secret"},
            "prompt_cache_key": "sess-or-1",
            "service_tier": "fast",
            "temperature": 0.4,
            "top_p": 0.9,
            "text": {"format": {"type": "json_schema", "name": "out", "schema": {"type": "object"}}},
            "reasoning": {"effort": "ultra", "summary": "concise", "exclude": true, "max_tokens": 2048},
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
                {
                    "type": "reasoning",
                    "id": codex_encrypted_only,
                    "summary": [],
                    "encrypted_content": "opaque-codex-blob"
                },
                {
                    "type": "reasoning",
                    "id": "tco_legacy_xai",
                    "summary": [],
                    "encrypted_content": "opaque-xai-blob"
                },
                {
                    "type": "reasoning",
                    "id": openrouter_chat_origin,
                    "summary": [],
                    "encrypted_content": "wrong-backend-blob"
                },
                {
                    "type": "reasoning",
                    "id": codex_with_summary,
                    "summary": [{"type": "summary_text", "text": "Kept visible summary"}],
                    "encrypted_content": "must-strip",
                    "signature": "must-strip-sig"
                },
                {
                    "type": "reasoning",
                    "id": openrouter_native,
                    "summary": [{"type": "summary_text", "text": "Native thought"}],
                    "encrypted_content": "opaque-openrouter-blob",
                    "signature": "sig-openrouter"
                }
            ],
            "tools": [
                {"type": "x_search"},
                {"type": "web_search", "external_web_access": true},
                {"type": "openrouter:web_search", "parameters": {"engine": "auto", "max_results": 5}},
                {"type": "openrouter:tool_search"},
                {"type": "function", "name": "read_file", "defer_loading": true}
            ]
        });

        provider_adapter(ModelProvider::OpenRouter).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::Ultra),
                reasoning_summary: Some(ReasoningSummary::Detailed),
                session_id: Some("fallback-sess".to_owned()),
                wire_capabilities: ModelWireCapabilities {
                    supports_temperature: Some(false),
                    ..Default::default()
                },
                ..Default::default()
            },
        );

        assert_eq!(request["store"], false);
        assert_eq!(request["prompt_cache_key"], "sess-or-1");
        assert_eq!(request["session_id"], "sess-or-1");
        assert_eq!(request["service_tier"], "priority");
        assert_eq!(
            request["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
        assert_eq!(
            request["plugins"],
            serde_json::json!([{"id": "context-compression", "enabled": false}])
        );
        assert_eq!(
            request["provider"],
            serde_json::json!({"require_parameters": true})
        );
        assert_eq!(request["reasoning"]["effort"], "max");
        assert_eq!(request["reasoning"]["summary"], "detailed");
        assert!(request["reasoning"].get("exclude").is_none());
        assert!(request["reasoning"].get("max_tokens").is_none());
        assert!(request.get("temperature").is_none());
        assert!(request.get("top_p").is_none());

        for removed in [
            "background",
            "client_metadata",
            "conversation",
            "previous_response_id",
            "prompt_cache_retention",
            "truncation",
        ] {
            assert!(request.get(removed).is_none(), "{removed} must be omitted");
        }

        let serialized = request.to_string();
        assert!(!serialized.contains("opaque-codex-blob"));
        assert!(!serialized.contains("opaque-xai-blob"));
        assert!(!serialized.contains("wrong-backend-blob"));
        assert!(!serialized.contains("must-strip"));
        assert!(!serialized.contains("__og_origin__"));

        let input = request["input"].as_array().expect("input array");
        assert_eq!(input.len(), 3);
        assert_eq!(input[1]["type"], "reasoning");
        assert!(input[1].get("id").is_none());
        assert!(input[1].get("encrypted_content").is_none());
        assert!(input[1].get("signature").is_none());
        assert_eq!(input[1]["summary"][0]["text"], "Kept visible summary");

        assert_eq!(input[2]["type"], "reasoning");
        assert_eq!(input[2]["id"], "rs_or_1");
        assert_eq!(input[2]["encrypted_content"], "opaque-openrouter-blob");
        assert_eq!(input[2]["signature"], "sig-openrouter");

        let tools = request["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 4);
        assert!(tools.iter().all(|t| t["type"] != "x_search"));
        assert_eq!(tools[0], serde_json::json!({"type": "web_search"}));
        assert_eq!(tools[1]["type"], "openrouter:web_search");
        assert_eq!(tools[2]["type"], "openrouter:tool_search");
        assert_eq!(tools[3]["defer_loading"], true);
    }

    #[test]
    fn openrouter_messages_sanitizes_thinking_temperature_effort_and_cache_control() {
        let mut claude_req = MessagesRequest {
            model: "anthropic/claude-sonnet-4.5".to_owned(),
            max_tokens: 8192,
            temperature: Some(0.5),
            top_p: Some(0.9),
            top_k: Some(40),
            cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
            system: Some(SystemParam::Blocks(vec![TextBlock {
                r#type: "text".to_owned(),
                text: "System prompt".to_owned(),
                cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
            }])),
            thinking: Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Summarized),
            }),
            output_config: Some(OutputConfig {
                effort: Some("ultra".to_owned()),
                format: Some(OutputFormat::JsonSchema {
                    schema: serde_json::json!({"type": "object"}),
                }),
            }),
            tools: Some(vec![
                ToolParam {
                    cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
                    defer_loading: Some(false),
                    ..ToolParam::client("read_file".to_owned(), None, serde_json::json!({}))
                },
                ToolParam {
                    cache_control: Some(CacheControl::ephemeral()),
                    defer_loading: Some(true),
                    ..ToolParam::client("deferred_tool".to_owned(), None, serde_json::json!({}))
                },
            ]),
            messages: vec![Message {
                role: MessageRole::Assistant,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Thinking {
                        thinking: "unsigned foreign thought".to_owned(),
                        signature: String::new(),
                    },
                    ContentBlock::Thinking {
                        thinking: "signed thought".to_owned(),
                        signature: "sig-valid".to_owned(),
                    },
                    ContentBlock::RedactedThinking {
                        data: "opaque".to_owned(),
                    },
                    ContentBlock::Text {
                        text: "answer".to_owned(),
                        cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
                    },
                ]),
            }],
            ..Default::default()
        };

        provider_adapter(ModelProvider::OpenRouter).sanitize_messages_request(&mut claude_req);

        assert!(claude_req.temperature.is_none());
        assert!(claude_req.top_p.is_none());
        assert!(claude_req.top_k.is_none());
        assert_eq!(
            claude_req
                .output_config
                .as_ref()
                .and_then(|c| c.effort.as_deref()),
            Some("max")
        );
        assert_eq!(
            claude_req.cache_control,
            Some(CacheControl::ephemeral_with_ttl("1h"))
        );
        let tools = claude_req.tools.as_ref().expect("tools");
        assert_eq!(
            tools[0].cache_control,
            Some(CacheControl::ephemeral_with_ttl("1h"))
        );
        assert!(
            tools[1].cache_control.is_none(),
            "deferred tools must strip cache_control"
        );
        let MessageContent::Blocks(blocks) = &claude_req.messages[0].content else {
            panic!("expected blocks");
        };
        assert_eq!(blocks.len(), 3, "unsigned thinking block must be stripped");
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { signature, .. } if signature == "sig-valid"
        ));
        assert!(matches!(&blocks[1], ContentBlock::RedactedThinking { .. }));

        // Non-Anthropic model keeps `cache_control` type but strips Anthropic-only `ttl`,
        // and effort `"none"` disables thinking while preserving temperature.
        let mut non_claude = MessagesRequest {
            model: "qwen/qwen3-coder-plus".to_owned(),
            max_tokens: 4096,
            temperature: Some(0.3),
            cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
            output_config: Some(OutputConfig {
                effort: Some("none".to_owned()),
                format: None,
            }),
            messages: vec![Message {
                role: MessageRole::User,
                content: MessageContent::Blocks(vec![ContentBlock::Text {
                    text: "hello".to_owned(),
                    cache_control: Some(CacheControl::ephemeral_with_ttl("1h")),
                }]),
            }],
            ..Default::default()
        };

        provider_adapter(ModelProvider::OpenRouter).sanitize_messages_request(&mut non_claude);

        assert!(matches!(
            non_claude.thinking,
            Some(ThinkingConfig::Disabled)
        ));
        assert!(non_claude.output_config.is_none());
        assert_eq!(non_claude.temperature, Some(0.3));
        assert_eq!(non_claude.cache_control, Some(CacheControl::ephemeral()));
        let MessageContent::Blocks(user_blocks) = &non_claude.messages[0].content else {
            panic!("expected blocks");
        };
        assert!(matches!(
            &user_blocks[0],
            ContentBlock::Text { cache_control: Some(cc), .. } if cc.r#type == "ephemeral" && cc.ttl.is_none()
        ));
    }
}
