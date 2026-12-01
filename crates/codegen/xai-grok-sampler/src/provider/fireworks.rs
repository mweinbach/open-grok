//! Fireworks AI transport policy.
//!
//! Covers Fireworks' OpenAI-compatible Chat Completions endpoint
//! (`/inference/v1/chat/completions`) and Anthropic-compatible Messages
//! endpoint (`/inference/v1/messages`). Strictly credential-free.

use reqwest::RequestBuilder;
use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::Value;
use xai_grok_sampling_types::messages::{
    MessagesRequest, OutputFormat, ThinkingConfig, ToolChoiceParam,
};
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ModelProvider, ReasoningEffort, rs,
};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, backfill_missing_reasoning_content,
    strip_unsigned_anthropic_thinking_blocks,
};

/// Replica-routing header for Fireworks' prefix KV cache.
pub(crate) const FIREWORKS_SESSION_AFFINITY_HEADER: &str = "x-session-affinity";

/// Default process-wide concurrency cap for Fireworks serverless requests.
/// Raised from 2 to 16 so subagent swarms and `/btw` side-calls run in
/// parallel under Fireworks' adaptive TPM/RPM limits while 429 `Retry-After`
/// backoff handles bursts.
pub(crate) const FIREWORKS_DEFAULT_MAX_CONCURRENT_REQUESTS: usize = 16;

const FIREWORKS_MESSAGES_DEFAULT_MAX_TOKENS: u32 = 16_384;
const FIREWORKS_MESSAGES_MIN_THINKING_BUDGET: u32 = 1_024;

/// Fireworks AI inference provider (Chat Completions and Anthropic Messages).
#[derive(Debug)]
pub struct FireworksProvider;

impl ProviderAdapter for FireworksProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Fireworks
    }

    fn default_max_concurrent_requests(&self) -> Option<usize> {
        Some(FIREWORKS_DEFAULT_MAX_CONCURRENT_REQUESTS)
    }

    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);
        if config.api_backend != ApiBackend::Messages {
            return;
        }
        headers
            .entry("anthropic-version")
            .or_insert_with(|| HeaderValue::from_static(ANTHROPIC_VERSION));
    }

    /// Fireworks prompt caching is replica-local (50%–98% input token
    /// discounts and up to 80% TTFT reduction). Sending `x-session-affinity`
    /// alongside the body `prompt_cache_key` keeps multi-turn calls, verbatim
    /// forks, `/btw` side-calls, and local compaction pinned to the same
    /// engine replica across Chat Completions and Anthropic Messages.
    fn apply_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
    ) -> RequestBuilder {
        let Some(session_id) = session_id.map(str::trim).filter(|value| !value.is_empty()) else {
            return builder;
        };
        let Ok(value) = HeaderValue::from_str(session_id) else {
            return builder;
        };
        builder.header(FIREWORKS_SESSION_AFFINITY_HEADER, value)
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        // Fireworks returns HTTP 400 when both `thinking` and
        // `reasoning_effort` are sent on `/chat/completions`.
        request.thinking = None;

        if let Some(effort) = request.reasoning_effort {
            request.reasoning_effort = Some(normalize_fireworks_reasoning_effort(effort));
        }

        // Fast, Ultra-fast, Flex, and Spot router endpoints
        // (`accounts/fireworks/routers/*`) encode their serving mode in the
        // router slug and do not support `service_tier` (such as `"priority"`).
        if is_fireworks_router_model(request.model.as_deref()) {
            request.service_tier = None;
        }

        // Default to `"error"` instead of Fireworks' implicit `"truncate"` so
        // context overflow surfaces cleanly and triggers Open Grok compaction
        // rather than silently shortening `max_tokens`.
        if request.context_length_exceeded_behavior.is_none() {
            request.context_length_exceeded_behavior = Some("error".to_owned());
        }

        normalize_fireworks_reasoning_history(request);

        // Fireworks validates the chat schema strictly and rejects the whole
        // request with 400 "Extra inputs are not permitted" when a replayed
        // assistant message still carries Open Grok's internal per-message
        // `model_id` attribution. `reasoning_content` is preserved.
        for message in &mut request.messages {
            message.model_id = None;
        }

        // DeepSeek and Kimi thinking templates expect `reasoning_content` on
        // replayed assistant tool-call turns when reasoning is active (e.g.
        // after switching mid-session from a non-reasoning model).
        let reasoning_active = matches!(
            request.reasoning_effort,
            Some(effort) if effort != ReasoningEffort::None
        );
        if reasoning_active
            && (is_fireworks_deepseek_model(request.model.as_deref())
                || is_fireworks_kimi_model(request.model.as_deref()))
        {
            backfill_missing_reasoning_content(request);
        }

        if let Some(tools) = &mut request.tools {
            for tool in tools {
                normalize_fireworks_schema(&mut tool.function.parameters);
            }
        }
        if let Some(rs::ResponseFormat::JsonSchema { json_schema }) = &mut request.response_format
            && let Some(schema) = &mut json_schema.schema
        {
            normalize_fireworks_schema(schema);
        }
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        strip_unsigned_anthropic_thinking_blocks(request);

        if request.max_tokens == 0 {
            request.max_tokens = FIREWORKS_MESSAGES_DEFAULT_MAX_TOKENS;
        }

        if let Some(ThinkingConfig::Enabled { budget_tokens }) = &mut request.thinking
            && *budget_tokens < FIREWORKS_MESSAGES_MIN_THINKING_BUDGET
        {
            *budget_tokens = FIREWORKS_MESSAGES_MIN_THINKING_BUDGET;
        }

        // Fireworks Anthropic Messages returns HTTP 400 if enabled/adaptive
        // thinking is combined with forced `tool_choice` (`any` or `tool`).
        let forced_tool_choice = matches!(
            request.tool_choice,
            Some(ToolChoiceParam::Any | ToolChoiceParam::Tool { .. })
        );
        if forced_tool_choice
            && matches!(
                request.thinking,
                Some(ThinkingConfig::Enabled { .. } | ThinkingConfig::Adaptive { .. })
            )
        {
            request.thinking = Some(ThinkingConfig::Disabled);
        }

        if let Some(output_config) = &mut request.output_config {
            if let Some(effort) = output_config.effort.as_deref() {
                output_config.effort = normalize_fireworks_messages_effort(effort);
            }
            if let Some(OutputFormat::JsonSchema { schema }) = &mut output_config.format {
                normalize_fireworks_schema(schema);
            }
            if output_config.effort.is_none() && output_config.format.is_none() {
                request.output_config = None;
            }
        }

        if let Some(tools) = &mut request.tools {
            tools.retain(|tool| {
                !is_unsupported_fireworks_messages_server_tool(tool.tool_type.as_deref())
            });
            for tool in tools.iter_mut() {
                if let Some(schema) = &mut tool.input_schema {
                    normalize_fireworks_schema(schema);
                }
            }
            if tools.is_empty() {
                request.tools = None;
                request.tool_choice = None;
            }
        }
    }
}

/// Normalize `reasoning_effort` to Fireworks' accepted Chat Completions enum
/// (`none`, `low`, `medium`, `high`, `xhigh`, `max`). Fireworks rejects
/// `minimal` and `ultra` with HTTP 400/422.
pub(crate) fn normalize_fireworks_reasoning_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::Minimal => ReasoningEffort::Low,
        ReasoningEffort::Ultra => ReasoningEffort::Max,
        other => other,
    }
}

fn is_fireworks_router_model(model: Option<&str>) -> bool {
    let Some(model) = model else {
        return false;
    };
    let lower = model.trim().to_ascii_lowercase();
    lower.contains("/routers/")
        || lower.ends_with("-fast")
        || lower.ends_with("-ultrafast")
        || lower.ends_with("-flex")
        || lower.ends_with("-spot")
}

fn fireworks_model_tail(model: Option<&str>) -> Option<String> {
    let model = model?.trim();
    if model.is_empty() {
        return None;
    }
    let lower = model.to_ascii_lowercase();
    let tail = lower.rsplit(['/', ':']).next().unwrap_or(lower.as_str());
    (!tail.is_empty()).then(|| tail.to_owned())
}

fn is_fireworks_deepseek_model(model: Option<&str>) -> bool {
    fireworks_model_tail(model).is_some_and(|slug| slug.starts_with("deepseek-"))
}

fn is_fireworks_kimi_model(model: Option<&str>) -> bool {
    fireworks_model_tail(model).is_some_and(|slug| slug.starts_with("kimi-"))
}

fn is_fireworks_preserved_history_model(model: Option<&str>) -> bool {
    fireworks_model_tail(model).is_some_and(|slug| {
        slug.starts_with("glm-5p2")
            || slug.starts_with("glm-5p3")
            || slug.starts_with("glm-5.2")
            || slug.starts_with("glm-5.3")
            || slug.starts_with("qwen3p8")
            || slug.starts_with("qwen3.8")
            || slug.starts_with("qwen4")
    })
}

fn normalize_fireworks_reasoning_history(request: &mut ChatCompletionRequest) {
    let model = request.model.as_deref();
    let reasoning_active = matches!(
        request.reasoning_effort,
        Some(effort) if effort != ReasoningEffort::None
    );

    if let Some(history) = request.reasoning_history.as_deref() {
        let normalized = history.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "preserved" if is_fireworks_deepseek_model(model) => {
                // DeepSeek V4 / V4.1 on Fireworks only supports
                // `"interleaved"` reasoning history, not `"preserved"`.
                request.reasoning_history = Some("interleaved".to_owned());
            }
            "disabled" | "interleaved" | "preserved" => {
                request.reasoning_history = Some(normalized);
            }
            _ => {
                request.reasoning_history = None;
            }
        }
        return;
    }

    // Never inject `reasoning_history` when reasoning is disabled/unset or for
    // unknown/non-reasoning deployments.
    if !reasoning_active {
        return;
    }

    if is_fireworks_preserved_history_model(model) {
        request.reasoning_history = Some("preserved".to_owned());
    } else if is_fireworks_deepseek_model(model) || is_fireworks_kimi_model(model) {
        request.reasoning_history = Some("interleaved".to_owned());
    }
}

fn normalize_fireworks_messages_effort(effort: &str) -> Option<String> {
    match effort.trim().to_ascii_lowercase().as_str() {
        "none" | "" => None,
        "minimal" | "low" => Some("low".to_owned()),
        "medium" => Some("medium".to_owned()),
        "high" => Some("high".to_owned()),
        "xhigh" | "max" | "ultra" => Some("max".to_owned()),
        other => Some(other.to_owned()),
    }
}

fn is_unsupported_fireworks_messages_server_tool(tool_type: Option<&str>) -> bool {
    let Some(tool_type) = tool_type else {
        return false;
    };
    let lower = tool_type.trim().to_ascii_lowercase();
    lower.starts_with("web_search")
        || lower.starts_with("code_execution")
        || lower.starts_with("memory")
        || lower.starts_with("web_fetch")
}

/// Rewrite boolean `true` and empty/annotation-only `{}` JSON schemas into an
/// explicit 7-type `anyOf` accepted by Fireworks' Draft 2020-12 grammar engine.
/// Applies to both tool parameter schemas and `response_format` JSON schemas.
pub(crate) fn normalize_fireworks_schema(schema: &mut Value) {
    match schema {
        Value::Bool(true) => {
            *schema = fireworks_unconstrained_schema();
        }
        Value::Array(items) => {
            for item in items {
                normalize_fireworks_schema(item);
            }
        }
        Value::Object(object) => {
            for keyword in [
                "additionalProperties",
                "contains",
                "else",
                "if",
                "items",
                "not",
                "propertyNames",
                "then",
                "unevaluatedItems",
                "unevaluatedProperties",
            ] {
                if let Some(child) = object.get_mut(keyword) {
                    normalize_fireworks_schema(child);
                }
            }
            for keyword in ["allOf", "anyOf", "oneOf", "prefixItems"] {
                if let Some(Value::Array(children)) = object.get_mut(keyword) {
                    for child in children {
                        normalize_fireworks_schema(child);
                    }
                }
            }
            for keyword in [
                "$defs",
                "definitions",
                "dependentSchemas",
                "patternProperties",
                "properties",
            ] {
                if let Some(Value::Object(children)) = object.get_mut(keyword) {
                    for child in children.values_mut() {
                        normalize_fireworks_schema(child);
                    }
                }
            }

            if object.keys().all(|key| is_schema_annotation(key)) {
                object.insert(
                    "anyOf".to_owned(),
                    fireworks_unconstrained_schema()["anyOf"].clone(),
                );
            }
        }
        _ => {}
    }
}

fn is_schema_annotation(keyword: &str) -> bool {
    matches!(
        keyword,
        "$anchor"
            | "$comment"
            | "$id"
            | "$schema"
            | "default"
            | "deprecated"
            | "description"
            | "examples"
            | "readOnly"
            | "title"
            | "writeOnly"
    )
}

fn fireworks_unconstrained_schema() -> Value {
    serde_json::json!({
        "anyOf": [
            {"type": "null"},
            {"type": "boolean"},
            {"type": "integer"},
            {"type": "number"},
            {"type": "string"},
            {"type": "array"},
            {"type": "object"}
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{ProviderRequestHeaders, provider_adapter};
    use xai_grok_sampling_types::ChatThinkingMode;
    use xai_grok_sampling_types::messages::{
        ContentBlock, Message, MessageContent, MessageRole, OutputConfig, ThinkingDisplay,
        ToolParam,
    };
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest, ToolDefinition};

    #[test]
    fn fireworks_default_concurrency_cap_supports_parallel_swarms() {
        assert_eq!(
            provider_adapter(ModelProvider::Fireworks).default_max_concurrent_requests(),
            Some(FIREWORKS_DEFAULT_MAX_CONCURRENT_REQUESTS)
        );
        assert_eq!(FIREWORKS_DEFAULT_MAX_CONCURRENT_REQUESTS, 16);
    }

    #[test]
    fn fireworks_applies_x_session_affinity_header_without_x_grok_headers() {
        let http = reqwest::Client::new();
        let headers = ProviderRequestHeaders {
            conv_id: "conv-1",
            req_id: "req-1",
            model_id: "accounts/fireworks/models/glm-5p3",
            session_id: "session-1",
            turn_idx: Some("3"),
            transient_retry: None,
            agent_id: "agent-1",
            deployment_id: Some("dep-1"),
            user_id: Some("user-1"),
            cache_affinity_id: Some("fork-affinity-1"),
            parent_session_id: Some("parent-1"),
        };

        let with_affinity = headers
            .apply_for_provider(
                http.post("https://api.fireworks.ai/inference/v1/chat/completions"),
                ModelProvider::Fireworks,
            )
            .build()
            .expect("Fireworks request with cache_affinity_id builds");
        assert_eq!(
            with_affinity
                .headers()
                .get(FIREWORKS_SESSION_AFFINITY_HEADER)
                .and_then(|value| value.to_str().ok()),
            Some("fork-affinity-1"),
            "cache_affinity_id must take precedence over session_id for replica routing"
        );
        assert!(
            with_affinity
                .headers()
                .keys()
                .all(|name| !name.as_str().starts_with("x-grok-")),
            "Fireworks must never receive x-grok-* headers"
        );

        let fallback_session = ProviderRequestHeaders {
            cache_affinity_id: None,
            ..headers
        }
        .apply_for_provider(
            http.post("https://api.fireworks.ai/inference/v1/chat/completions"),
            ModelProvider::Fireworks,
        )
        .build()
        .expect("Fireworks request with session_id builds");
        assert_eq!(
            fallback_session
                .headers()
                .get(FIREWORKS_SESSION_AFFINITY_HEADER)
                .and_then(|value| value.to_str().ok()),
            Some("session-1")
        );

        let anonymous = ProviderRequestHeaders {
            session_id: "",
            cache_affinity_id: None,
            ..headers
        }
        .apply_for_provider(
            http.post("https://api.fireworks.ai/inference/v1/chat/completions"),
            ModelProvider::Fireworks,
        )
        .build()
        .expect("anonymous Fireworks request builds");
        assert!(
            anonymous
                .headers()
                .get(FIREWORKS_SESSION_AFFINITY_HEADER)
                .is_none(),
            "empty session/affinity id must not synthesize x-session-affinity"
        );

        assert_eq!(
            provider_adapter(ModelProvider::Fireworks)
                .prompt_cache_key_for_backend(Some("fork-affinity-1"), ApiBackend::ChatCompletions),
            Some("fork-affinity-1".to_owned())
        );
    }

    #[test]
    fn fireworks_forwards_standard_sampling_parameters_unchanged() {
        let mut request =
            ChatCompletionRequest::new("accounts/fireworks/models/glm-5p3", Vec::new());
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.service_tier = Some("priority".to_owned());
        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);
        assert_eq!(request.temperature, Some(0.7));
        assert_eq!(request.top_p, Some(0.95));
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(request.service_tier.as_deref(), Some("priority"));
        assert_eq!(
            request.context_length_exceeded_behavior.as_deref(),
            Some("error")
        );
        assert_eq!(request.reasoning_history.as_deref(), Some("preserved"));
    }

    #[test]
    fn fireworks_sanitize_normalizes_minimal_and_ultra_reasoning_effort_and_clears_thinking() {
        for (input, expected) in [
            (ReasoningEffort::None, ReasoningEffort::None),
            (ReasoningEffort::Minimal, ReasoningEffort::Low),
            (ReasoningEffort::Low, ReasoningEffort::Low),
            (ReasoningEffort::Medium, ReasoningEffort::Medium),
            (ReasoningEffort::High, ReasoningEffort::High),
            (ReasoningEffort::Xhigh, ReasoningEffort::Xhigh),
            (ReasoningEffort::Max, ReasoningEffort::Max),
            (ReasoningEffort::Ultra, ReasoningEffort::Max),
        ] {
            let mut request =
                ChatCompletionRequest::new("accounts/fireworks/models/kimi-k3", Vec::new());
            request.reasoning_effort = Some(input);
            request.thinking = Some(ChatThinkingMode::enabled());

            provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

            assert_eq!(
                request.reasoning_effort,
                Some(expected),
                "input effort {input:?} should normalize to {expected:?}"
            );
            assert!(
                request.thinking.is_none(),
                "Fireworks rejects thinking + reasoning_effort together with HTTP 400"
            );
        }
    }

    #[test]
    fn fireworks_sanitize_strips_priority_tier_on_routers_only() {
        for router_slug in [
            "accounts/fireworks/routers/glm-5p3-fast",
            "accounts/fireworks/routers/kimi-k3-fast",
            "accounts/fireworks/routers/kimi-k3p1-pro-ultrafast",
            "accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast",
            "accounts/fireworks/routers/glm-5p3-flex",
            "accounts/fireworks/routers/glm-5p3-spot",
        ] {
            let mut request = ChatCompletionRequest::new(router_slug, Vec::new());
            request.service_tier = Some("priority".to_owned());

            provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

            assert_eq!(
                request.service_tier, None,
                "router endpoint {router_slug} does not support service_tier"
            );
        }

        for standard_slug in [
            "accounts/fireworks/models/glm-5p3",
            "accounts/fireworks/models/glm-5p3-flash",
            "accounts/fireworks/models/deepseek-v4p1-flash-1017",
            "accounts/fireworks/models/kimi-k3",
            "accounts/fireworks/models/kimi-k3p1-pro",
        ] {
            let mut request = ChatCompletionRequest::new(standard_slug, Vec::new());
            request.service_tier = Some("priority".to_owned());

            provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

            assert_eq!(
                request.service_tier.as_deref(),
                Some("priority"),
                "standard model {standard_slug} keeps priority service_tier"
            );
        }
    }

    #[test]
    fn fireworks_sanitize_sets_context_overflow_error_and_guards_reasoning_history() {
        // DeepSeek V4.1 only supports `"interleaved"` and must clamp `"preserved"`.
        let mut deepseek = ChatCompletionRequest::new(
            "accounts/fireworks/models/deepseek-v4p1-flash-1017",
            Vec::new(),
        );
        deepseek.reasoning_effort = Some(ReasoningEffort::High);
        deepseek.reasoning_history = Some("preserved".to_owned());
        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut deepseek);
        assert_eq!(
            deepseek.context_length_exceeded_behavior.as_deref(),
            Some("error")
        );
        assert_eq!(deepseek.reasoning_history.as_deref(), Some("interleaved"));

        // DeepSeek defaults to `"interleaved"` when reasoning is active.
        let mut deepseek_default = ChatCompletionRequest::new(
            "accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast",
            Vec::new(),
        );
        deepseek_default.reasoning_effort = Some(ReasoningEffort::Max);
        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut deepseek_default);
        assert_eq!(
            deepseek_default.reasoning_history.as_deref(),
            Some("interleaved")
        );

        // Kimi K3 defaults to `"interleaved"` when reasoning is active.
        let mut kimi =
            ChatCompletionRequest::new("accounts/fireworks/models/kimi-k3p1-pro", Vec::new());
        kimi.reasoning_effort = Some(ReasoningEffort::Max);
        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut kimi);
        assert_eq!(kimi.reasoning_history.as_deref(), Some("interleaved"));

        // GLM 5.3 defaults to `"preserved"` when reasoning is active, but omits
        // `reasoning_history` when reasoning is disabled or unset.
        let mut glm_disabled =
            ChatCompletionRequest::new("accounts/fireworks/models/glm-5p3", Vec::new());
        glm_disabled.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut glm_disabled);
        assert_eq!(glm_disabled.reasoning_history, None);

        // Unknown / non-reasoning private deployment does not get
        // `reasoning_history` injected, and explicit overflow policy is kept.
        let mut custom_dep =
            ChatCompletionRequest::new("accounts/my-org/deployments/llama-3", Vec::new());
        custom_dep.reasoning_effort = Some(ReasoningEffort::High);
        custom_dep.context_length_exceeded_behavior = Some("truncate".to_owned());
        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut custom_dep);
        assert_eq!(custom_dep.reasoning_history, None);
        assert_eq!(
            custom_dep.context_length_exceeded_behavior.as_deref(),
            Some("truncate")
        );
    }

    #[test]
    fn fireworks_expands_annotation_only_tool_and_response_format_schemas() {
        let mut request =
            ChatCompletionRequest::new("accounts/fireworks/models/glm-5p3", Vec::new()).with_tools(
                vec![ToolDefinition::function(
                    "workflow",
                    Some("Launch a workflow"),
                    serde_json::json!({
                        "type": "object",
                        "properties": {
                            "args": {
                                "description": "JSON value bound to the script's args global.",
                                "default": null
                            },
                            "extra": true,
                            "name": {"type": "string"}
                        }
                    }),
                )],
            );
        request.response_format = Some(rs::ResponseFormat::JsonSchema {
            json_schema: rs::ResponseFormatJsonSchema {
                description: None,
                name: "structured_result".to_owned(),
                schema: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "payload": {},
                        "anything": true,
                        "summary": {"type": "string"}
                    },
                    "required": ["summary"]
                })),
                strict: Some(true),
            },
        });

        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

        let parameters = &request.tools.as_ref().unwrap()[0].function.parameters;
        let args = &parameters["properties"]["args"];
        assert_eq!(args["default"], Value::Null);
        assert_eq!(
            args["description"],
            "JSON value bound to the script's args global."
        );
        assert_eq!(args["anyOf"].as_array().unwrap().len(), 7);
        assert_eq!(
            parameters["properties"]["extra"]["anyOf"]
                .as_array()
                .unwrap()
                .len(),
            7
        );
        assert_eq!(parameters["properties"]["name"]["type"], "string");

        let Some(rs::ResponseFormat::JsonSchema { json_schema }) = &request.response_format else {
            panic!("expected JsonSchema response_format");
        };
        let schema = json_schema.schema.as_ref().expect("response schema");
        assert_eq!(
            schema["properties"]["payload"]["anyOf"]
                .as_array()
                .unwrap()
                .len(),
            7
        );
        assert_eq!(
            schema["properties"]["anything"]["anyOf"]
                .as_array()
                .unwrap()
                .len(),
            7
        );
        assert_eq!(schema["properties"]["summary"]["type"], "string");
    }

    #[test]
    fn fireworks_strips_internal_model_id_from_replayed_messages_and_keeps_reasoning() {
        let assistant = ChatRequestMessage::assistant(
            "previous turn",
            "accounts/fireworks/models/glm-5p3",
            Some("chain of thought".to_owned()),
        );
        assert!(assistant.model_id.is_some(), "constructor stamps model_id");
        let mut request = ChatCompletionRequest::new(
            "accounts/fireworks/models/glm-5p3",
            vec![
                ChatRequestMessage::system("s"),
                ChatRequestMessage::user("u"),
                assistant,
                ChatRequestMessage::user("follow-up"),
            ],
        );

        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

        assert!(request.messages.iter().all(|m| m.model_id.is_none()));
        assert_eq!(
            request.messages[2].reasoning_content.as_deref(),
            Some("chain of thought")
        );
        let wire = serde_json::to_string(&request).expect("serializes");
        assert!(
            !wire.contains("model_id"),
            "Fireworks rejects extra per-message fields with 400: {wire}"
        );
    }

    #[test]
    fn fireworks_backfills_missing_reasoning_content_for_deepseek_and_kimi_tool_loops() {
        let mut tool_turn_missing = ChatRequestMessage::assistant("", "gpt-5.4", None);
        tool_turn_missing
            .tool_calls
            .push(ToolCallRequest::function("read_file", "{}").with_id("call_1"));

        let mut tool_turn_existing = ChatRequestMessage::assistant(
            "",
            "accounts/fireworks/models/deepseek-v4p1-flash-1017",
            Some("already present".to_owned()),
        );
        tool_turn_existing
            .tool_calls
            .push(ToolCallRequest::function("read_file", "{}").with_id("call_2"));

        let plain_turn = ChatRequestMessage::assistant("done", "gpt-5.4", None);

        for model in [
            "accounts/fireworks/models/deepseek-v4p1-flash-1017",
            "accounts/fireworks/models/kimi-k3",
        ] {
            let mut request = ChatCompletionRequest::new(
                model,
                vec![
                    ChatRequestMessage::user("hi"),
                    tool_turn_missing.clone(),
                    ChatRequestMessage::tool("call_1", "ok"),
                    tool_turn_existing.clone(),
                    ChatRequestMessage::tool("call_2", "ok"),
                    plain_turn.clone(),
                ],
            );
            request.reasoning_effort = Some(ReasoningEffort::High);

            provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

            assert_eq!(request.messages[1].reasoning_content.as_deref(), Some(""));
            assert_eq!(
                request.messages[3].reasoning_content.as_deref(),
                Some("already present")
            );
            assert_eq!(request.messages[5].reasoning_content, None);
        }

        // Disabled reasoning does not backfill `reasoning_content`.
        let mut disabled = ChatCompletionRequest::new(
            "accounts/fireworks/models/deepseek-v4p1-flash-1017",
            vec![tool_turn_missing],
        );
        disabled.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut disabled);
        assert_eq!(disabled.messages[0].reasoning_content, None);
    }

    #[test]
    fn fireworks_sanitize_messages_request_enforces_anthropic_compat_invariants() {
        let mut request = MessagesRequest {
            model: "accounts/fireworks/models/glm-5p3".to_owned(),
            messages: vec![Message {
                role: MessageRole::Assistant,
                content: MessageContent::Blocks(vec![
                    ContentBlock::Thinking {
                        thinking: "unsigned from chat".to_owned(),
                        signature: String::new(),
                    },
                    ContentBlock::Thinking {
                        thinking: "signed".to_owned(),
                        signature: "sig-1".to_owned(),
                    },
                    ContentBlock::Text {
                        text: "hello".to_owned(),
                        cache_control: None,
                    },
                ]),
            }],
            max_tokens: 0,
            thinking: Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Summarized),
            }),
            tool_choice: Some(ToolChoiceParam::Any),
            output_config: Some(OutputConfig {
                effort: Some("xhigh".to_owned()),
                format: Some(OutputFormat::JsonSchema {
                    schema: serde_json::json!({
                        "type": "object",
                        "properties": { "any": {} }
                    }),
                }),
            }),
            tools: Some(vec![
                ToolParam::server("web_search_20250305", "web_search"),
                ToolParam::server("code_execution_20250825", "code_execution"),
                ToolParam {
                    defer_loading: Some(true),
                    ..ToolParam::client(
                        "read_file".to_owned(),
                        Some("Read a file".to_owned()),
                        serde_json::json!({
                            "type": "object",
                            "properties": { "meta": true }
                        }),
                    )
                },
            ]),
            ..Default::default()
        };

        provider_adapter(ModelProvider::Fireworks).sanitize_messages_request(&mut request);

        assert_eq!(request.max_tokens, FIREWORKS_MESSAGES_DEFAULT_MAX_TOKENS);
        assert!(
            matches!(request.thinking, Some(ThinkingConfig::Disabled)),
            "thinking must be disabled when combined with forced tool_choice"
        );
        let output = request.output_config.as_ref().expect("output_config kept");
        assert_eq!(output.effort.as_deref(), Some("max"));
        let Some(OutputFormat::JsonSchema { schema }) = &output.format else {
            panic!("expected JsonSchema format");
        };
        assert_eq!(
            schema["properties"]["any"]["anyOf"]
                .as_array()
                .unwrap()
                .len(),
            7
        );

        let tools = request.tools.as_ref().expect("client tool preserved");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "read_file");
        assert_eq!(tools[0].defer_loading, Some(true));
        assert_eq!(
            tools[0].input_schema.as_ref().unwrap()["properties"]["meta"]["anyOf"]
                .as_array()
                .unwrap()
                .len(),
            7
        );

        let MessageContent::Blocks(blocks) = &request.messages[0].content else {
            panic!("expected blocks");
        };
        assert_eq!(blocks.len(), 2, "unsigned thinking block must be stripped");

        // Min budget floor (`>= 1024`) and `"none"` effort cleanup.
        let mut budget_request = MessagesRequest {
            model: "accounts/fireworks/models/glm-5p3".to_owned(),
            max_tokens: 4096,
            thinking: Some(ThinkingConfig::Enabled { budget_tokens: 128 }),
            output_config: Some(OutputConfig {
                effort: Some("none".to_owned()),
                format: None,
            }),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Fireworks).sanitize_messages_request(&mut budget_request);
        assert!(matches!(
            budget_request.thinking,
            Some(ThinkingConfig::Enabled {
                budget_tokens: FIREWORKS_MESSAGES_MIN_THINKING_BUDGET
            })
        ));
        assert!(budget_request.output_config.is_none());

        // `anthropic-version` is added on Messages only and preserves explicit overrides.
        let mut chat_headers = HeaderMap::new();
        let chat_cfg = SamplerConfig {
            provider: ModelProvider::Fireworks,
            api_backend: ApiBackend::ChatCompletions,
            ..Default::default()
        };
        provider_adapter(ModelProvider::Fireworks)
            .apply_default_headers(&mut chat_headers, &chat_cfg);
        assert!(chat_headers.get("anthropic-version").is_none());

        let mut msg_headers = HeaderMap::new();
        let msg_cfg = SamplerConfig {
            provider: ModelProvider::Fireworks,
            api_backend: ApiBackend::Messages,
            ..Default::default()
        };
        provider_adapter(ModelProvider::Fireworks)
            .apply_default_headers(&mut msg_headers, &msg_cfg);
        assert_eq!(
            msg_headers
                .get("anthropic-version")
                .and_then(|value| value.to_str().ok()),
            Some(ANTHROPIC_VERSION)
        );

        let mut pinned_headers = HeaderMap::new();
        pinned_headers.insert("anthropic-version", HeaderValue::from_static("2024-10-01"));
        provider_adapter(ModelProvider::Fireworks)
            .apply_default_headers(&mut pinned_headers, &msg_cfg);
        assert_eq!(
            pinned_headers
                .get("anthropic-version")
                .and_then(|value| value.to_str().ok()),
            Some("2024-10-01")
        );
    }
}
