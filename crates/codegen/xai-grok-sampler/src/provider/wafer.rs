//! Wafer AI transport policy (`pass.wafer.ai` / `us.pass.wafer.ai`).
//!
//! Wafer AI exposes an OpenAI-compatible Chat Completions endpoint with
//! automatic GPU KV prefix caching, native `reasoning_effort` control
//! (`none | low | medium | high | xhigh | max`), `reasoning_content` replay,
//! and standard client function tools. Strictly credential-free.

use xai_grok_sampling_types::{ChatCompletionRequest, ModelProvider, ReasoningEffort};

use super::{ProviderAdapter, backfill_missing_reasoning_content, strip_foreign_chat_extensions};

/// Wafer AI is an OpenAI-compatible Chat Completions provider.
#[derive(Debug)]
pub struct WaferProvider;

impl ProviderAdapter for WaferProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Wafer
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        // Strip provider-foreign Chat Completions extensions (`thinking`,
        // `reasoning`, `reasoning_details`, `prompt_cache_key`, `cache_control`,
        // `plugins`, `provider`, `session_id`, `tool_stream`,
        // `reasoning_history`, `context_length_exceeded_behavior`,
        // `prompt_cache_options`, `prompt_cache_retention`, and Gemini
        // tool-call `extra_content`). Wafer rejects unsupported parameters on
        // Chat Completions and manages KV prefix caching automatically.
        strip_foreign_chat_extensions(request, ModelProvider::Wafer);

        // Wafer Chat Completions natively supports top-level `reasoning_effort`
        // (`none | low | medium | high | xhigh | max`). Normalize Open Grok's
        // extended tiers (`minimal -> low`, `ultra -> max`) while preserving
        // all native Wafer tiers verbatim.
        request.reasoning_effort = request
            .reasoning_effort
            .map(normalize_wafer_reasoning_effort);

        // Wafer does not accept Grok/OpenAI `service_tier`, legacy xAI
        // `search_parameters`, or internal per-message `model_id` attribution.
        // Preserve `reasoning_content` byte-identically for KV prefix cache
        // stability.
        request.service_tier = None;
        request.search_parameters = None;
        for message in &mut request.messages {
            message.model_id = None;
        }

        // Thinking-mode tool loops (DeepSeek V4*, Kimi K3*, GLM-5*, Qwen3.8)
        // expect `reasoning_content` on replayed assistant tool-call turns
        // (for example after switching mid-session from a non-reasoning model).
        // Never backfill when reasoning is explicitly disabled (`none`).
        if requires_wafer_reasoning_content_backfill(request) {
            backfill_missing_reasoning_content(request);
        }
    }
}

/// Normalize Open Grok's effort ladder onto Wafer's documented Chat
/// Completions enum (`none | low | medium | high | xhigh | max`).
pub(crate) fn normalize_wafer_reasoning_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::Minimal => ReasoningEffort::Low,
        ReasoningEffort::Ultra => ReasoningEffort::Max,
        other => other,
    }
}

fn requires_wafer_reasoning_content_backfill(request: &ChatCompletionRequest) -> bool {
    match request.reasoning_effort {
        Some(ReasoningEffort::None) => false,
        Some(_) => true,
        None => request
            .model
            .as_deref()
            .is_some_and(wafer_model_defaults_to_thinking),
    }
}

fn wafer_model_defaults_to_thinking(model: &str) -> bool {
    let normalized: String = model
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .flat_map(|ch| ch.to_lowercase())
        .collect();
    normalized.starts_with("glm53")
        || normalized.starts_with("glm52")
        || normalized.starts_with("deepseekv4flash0731")
        || normalized.starts_with("qwen3827b")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SamplerConfig;
    use crate::provider::provider_adapter;
    use reqwest::header::{HeaderMap, HeaderValue};
    use xai_grok_sampling_types::ApiBackend;
    use xai_grok_sampling_types::messages::CacheControl;
    use xai_grok_sampling_types::types::{
        ChatReasoningConfig, ChatRequestMessage, ChatThinkingMode, SearchParameters,
        ToolCallRequest, ToolDefinition,
    };

    #[test]
    fn wafer_sanitizes_internal_message_metadata_and_keeps_function_tools() {
        let mut assistant = ChatRequestMessage::assistant(
            "previous turn",
            "Kimi-K3.1-Pro",
            Some("preserved wafer thought".to_owned()),
        );
        assistant.reasoning = Some("foreign openrouter reasoning".to_owned());
        assistant.reasoning_details = Some(vec![serde_json::json!({"type": "reasoning.text"})]);
        assistant.tool_calls = vec![
            ToolCallRequest::function("lookup", r#"{"key":"alpha"}"#)
                .with_id("call_1")
                .with_extra_content(serde_json::json!({"google": {"thought_signature": "sig"}})),
        ];

        let mut request = ChatCompletionRequest::new(
            "Kimi-K3.1-Pro",
            vec![
                ChatRequestMessage::user("check alpha"),
                assistant,
                ChatRequestMessage::tool("call_1", "42"),
            ],
        );
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.reasoning = Some(ChatReasoningConfig::effort(ReasoningEffort::High));
        request.thinking = Some(ChatThinkingMode::enabled());
        request.service_tier = Some("priority".to_owned());
        request.search_parameters = Some(SearchParameters {
            mode: Some("auto".to_owned()),
            sources: None,
            from_date: None,
            to_date: None,
            return_citations: None,
            max_search_results: None,
        });
        request.prompt_cache_key = Some("sess-wafer-1".to_owned());
        request.prompt_cache_retention = Some("24h".to_owned());
        request.prompt_cache_options = Some(serde_json::json!({"mode": "implicit", "ttl": "1h"}));
        request.cache_control = Some(CacheControl::ephemeral());
        request.session_id = Some("or-session".to_owned());
        request.plugins = Some(vec![serde_json::json!({"id": "web"})]);
        request.provider = Some(serde_json::json!({"require_parameters": true}));
        request.tool_stream = Some(true);
        request.reasoning_history = Some("preserved".to_owned());
        request.context_length_exceeded_behavior = Some("error".to_owned());
        request.tools = Some(vec![ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }),
        )]);

        provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.temperature, Some(0.7));
        assert_eq!(request.top_p, Some(0.95));
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(request.reasoning, None);
        assert_eq!(request.thinking, None);
        assert_eq!(request.service_tier, None);
        assert!(request.search_parameters.is_none());
        assert_eq!(request.prompt_cache_key, None);
        assert_eq!(request.prompt_cache_retention, None);
        assert_eq!(request.prompt_cache_options, None);
        assert_eq!(request.cache_control, None);
        assert_eq!(request.session_id, None);
        assert_eq!(request.plugins, None);
        assert_eq!(request.provider, None);
        assert_eq!(request.tool_stream, None);
        assert_eq!(request.reasoning_history, None);
        assert_eq!(request.context_length_exceeded_behavior, None);
        assert_eq!(
            request.messages[1].reasoning_content.as_deref(),
            Some("preserved wafer thought")
        );
        assert_eq!(request.messages[1].reasoning, None);
        assert_eq!(request.messages[1].reasoning_details, None);
        assert_eq!(request.messages[1].tool_calls[0].extra_content, None);

        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "high");
        assert_eq!(
            wire["messages"][1]["reasoning_content"],
            "preserved wafer thought"
        );
        assert!(wire["messages"][1].get("model_id").is_none());
        assert!(wire["messages"][1].get("reasoning").is_none());
        assert!(wire["messages"][1].get("reasoning_details").is_none());
        assert!(
            wire["messages"][1]["tool_calls"][0]
                .get("extra_content")
                .is_none()
        );
        for stripped in [
            "thinking",
            "reasoning",
            "service_tier",
            "search_parameters",
            "prompt_cache_key",
            "prompt_cache_retention",
            "prompt_cache_options",
            "cache_control",
            "session_id",
            "plugins",
            "provider",
            "tool_stream",
            "reasoning_history",
            "context_length_exceeded_behavior",
        ] {
            assert!(
                wire.get(stripped).is_none(),
                "Wafer wire payload must omit `{stripped}`"
            );
        }
        assert_eq!(wire["tools"][0]["type"], "function");
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");
    }

    #[test]
    fn wafer_normalizes_reasoning_effort_tiers() {
        for (input, expected, expected_wire) in [
            (ReasoningEffort::None, ReasoningEffort::None, "none"),
            (ReasoningEffort::Minimal, ReasoningEffort::Low, "low"),
            (ReasoningEffort::Low, ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, ReasoningEffort::Medium, "medium"),
            (ReasoningEffort::High, ReasoningEffort::High, "high"),
            (ReasoningEffort::Xhigh, ReasoningEffort::Xhigh, "xhigh"),
            (ReasoningEffort::Max, ReasoningEffort::Max, "max"),
            (ReasoningEffort::Ultra, ReasoningEffort::Max, "max"),
        ] {
            let mut request =
                ChatCompletionRequest::new("Qwen3.8-27B", vec![ChatRequestMessage::user("hi")]);
            request.reasoning_effort = Some(input);

            provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut request);

            assert_eq!(request.reasoning_effort, Some(expected), "input={input:?}");
            let wire = serde_json::to_value(&request).expect("serializes");
            assert_eq!(wire["reasoning_effort"], expected_wire, "input={input:?}");
        }

        let mut unset = ChatCompletionRequest::new("Kimi-K3", vec![ChatRequestMessage::user("hi")]);
        provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut unset);
        assert_eq!(unset.reasoning_effort, None);
    }

    #[test]
    fn wafer_backfills_reasoning_content_for_thinking_tool_loops_only() {
        let make_request = |model: &str, effort: Option<ReasoningEffort>| {
            let mut native_tool_turn =
                ChatRequestMessage::assistant("", model, Some("native wafer thoughts".to_owned()));
            native_tool_turn.tool_calls = vec![
                ToolCallRequest::function("read_file", r#"{"path":"a.rs"}"#).with_id("call_1"),
            ];

            let mut foreign_tool_turn = ChatRequestMessage::assistant("", "gpt-5.4", None);
            foreign_tool_turn.tool_calls = vec![
                ToolCallRequest::function("read_file", r#"{"path":"b.rs"}"#).with_id("call_2"),
            ];

            let plain_assistant = ChatRequestMessage::assistant("Done.", "grok-4.6", None);

            let mut request = ChatCompletionRequest::new(
                model,
                vec![
                    ChatRequestMessage::user("inspect files"),
                    native_tool_turn,
                    ChatRequestMessage::tool("call_1", "fn a() {}"),
                    foreign_tool_turn,
                    ChatRequestMessage::tool("call_2", "fn b() {}"),
                    plain_assistant,
                ],
            );
            request.reasoning_effort = effort;
            request
        };

        // Explicit non-`none` effort backfills missing `reasoning_content` on
        // tool-calling assistant turns while keeping native thoughts byte-identical
        // and leaving plain assistant turns untouched.
        let mut active = make_request("Kimi-K3.1-Pro", Some(ReasoningEffort::High));
        provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut active);
        assert_eq!(
            active.messages[1].reasoning_content.as_deref(),
            Some("native wafer thoughts")
        );
        assert_eq!(active.messages[3].reasoning_content.as_deref(), Some(""));
        assert_eq!(active.messages[5].reasoning_content, None);

        // Explicit `reasoning_effort: none` must NOT inject empty `reasoning_content`.
        let mut disabled = make_request("Kimi-K3.1-Pro", Some(ReasoningEffort::None));
        provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut disabled);
        assert_eq!(
            disabled.messages[1].reasoning_content.as_deref(),
            Some("native wafer thoughts")
        );
        assert_eq!(disabled.messages[3].reasoning_content, None);
        assert_eq!(disabled.messages[5].reasoning_content, None);

        // Omitted `reasoning_effort` backfills on models whose Wafer server
        // default enables thinking (GLM-5.3*, GLM-5.2, DeepSeek-V4-Flash-0731-Fast,
        // Qwen3.8-27B), and skips backfill on models defaulting to `none`.
        for thinking_default in [
            "GLM-5.3",
            "GLM-5.3-Flash",
            "GLM-5.2",
            "DeepSeek-V4-Flash-0731-Fast",
            "Qwen3.8-27B",
        ] {
            let mut req = make_request(thinking_default, None);
            provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut req);
            assert_eq!(
                req.messages[3].reasoning_content.as_deref(),
                Some(""),
                "{thinking_default} defaults to thinking on Wafer"
            );
        }
        for non_thinking_default in ["Kimi-K3.1-Pro", "DeepSeek-V4-Pro", "future-model"] {
            let mut req = make_request(non_thinking_default, None);
            provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut req);
            assert_eq!(
                req.messages[3].reasoning_content, None,
                "{non_thinking_default} does not default to thinking on Wafer"
            );
        }
    }

    #[test]
    fn wafer_headers_strip_x_grok_and_never_inject_zdr_or_cache_key() {
        let adapter = provider_adapter(ModelProvider::Wafer);
        let mut headers = HeaderMap::new();
        headers.insert("x-grok-conv-id", HeaderValue::from_static("conv-secret"));
        headers.insert("x-grok-session-id", HeaderValue::from_static("sess-secret"));
        headers.insert("x-custom-trace", HeaderValue::from_static("keep-me"));

        let config = SamplerConfig {
            provider: ModelProvider::Wafer,
            api_backend: ApiBackend::ChatCompletions,
            ..Default::default()
        };
        adapter.apply_default_headers(&mut headers, &config);

        assert!(headers.get("x-grok-conv-id").is_none());
        assert!(headers.get("x-grok-session-id").is_none());
        assert!(headers.get("wafer-zdr").is_none());
        assert_eq!(
            headers
                .get("x-custom-trace")
                .and_then(|value| value.to_str().ok()),
            Some("keep-me")
        );
        assert_eq!(adapter.prompt_cache_key(Some("sess-1")), None);
        assert_eq!(
            adapter.prompt_cache_key_for_backend(Some("sess-1"), ApiBackend::ChatCompletions),
            None
        );
        assert!(
            adapter
                .validate_backend(&ApiBackend::ChatCompletions)
                .is_ok()
        );
        assert!(adapter.validate_backend(&ApiBackend::Responses).is_err());
        assert!(adapter.validate_backend(&ApiBackend::Messages).is_err());
    }
}
