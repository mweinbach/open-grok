//! User-supplied custom endpoint transport policy (`provider = "custom"`).

use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::Value;
use xai_grok_sampling_types::messages::MessagesRequest;
use xai_grok_sampling_types::{ApiBackend, ChatCompletionRequest, ModelProvider, ReasoningEffort};

use crate::config::SamplerConfig;

use super::{
    ANTHROPIC_VERSION, ProviderAdapter, ResponsesRequestPolicy,
    strip_unsigned_anthropic_thinking_blocks,
};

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
    /// Grok-internal routing (`service_tier`), a per-message model override, or
    /// provider-specific `thinking` / nested `reasoning` extensions.
    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        request.service_tier = None;
        request.thinking = None;
        request.reasoning = None;
        for message in &mut request.messages {
            message.model_id = None;
            message.reasoning = None;
        }
    }

    fn sanitize_messages_request(&self, request: &mut MessagesRequest) {
        strip_unsigned_anthropic_thinking_blocks(request);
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

/// Clamp one reasoning-effort level to the set OpenAI documents for
/// `reasoning.effort` (`minimal` / `low` / `medium` / `high`). `None` means the
/// request should not carry an effort at all, and Open Grok's broader menu
/// (`xhigh` / `max` / `ultra`) collapses onto `high` so a strict gateway cannot
/// 400 on a level it has never heard of.
fn openai_responses_effort(effort: ReasoningEffort) -> Option<&'static str> {
    match effort {
        ReasoningEffort::None => None,
        ReasoningEffort::Minimal => Some("minimal"),
        ReasoningEffort::Low => Some("low"),
        ReasoningEffort::Medium => Some("medium"),
        ReasoningEffort::High
        | ReasoningEffort::Xhigh
        | ReasoningEffort::Max
        | ReasoningEffort::Ultra => Some("high"),
    }
}

/// Shape a Responses request for a user-supplied endpoint that speaks the
/// vanilla OpenAI Responses protocol.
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
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "service_tier",
        "stream_options",
        "truncation",
    ] {
        body.remove(field);
    }
    // `store: false` deliberately survives: it is the fork's
    // zero-data-retention default, and dropping it would let a vanilla OpenAI
    // endpoint persist the conversation server-side.

    if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
        reasoning.remove("summary");
        match policy.local_effort.and_then(openai_responses_effort) {
            Some(effort) => {
                reasoning.insert("effort".to_owned(), Value::String(effort.to_owned()));
            }
            None => {
                reasoning.remove("effort");
            }
        }
    }
    if body
        .get("reasoning")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
    {
        body.remove("reasoning");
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
    use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};
    use xai_grok_sampling_types::{ChatReasoningConfig, ChatThinkingMode, ResponsesDialect};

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
    }

    #[test]
    fn custom_chat_request_keeps_only_the_portable_openai_surface() {
        let mut assistant = ChatRequestMessage::assistant("previous turn", "byo-model", None);
        assistant.reasoning = Some("gateway thoughts".to_owned());
        let mut request = ChatCompletionRequest::new("byo-model", vec![assistant]);
        request.temperature = Some(0.7);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
        request.reasoning = Some(ChatReasoningConfig::effort(ReasoningEffort::High));
        request.tools = Some(vec![ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({"type": "object", "properties": {"key": {"type": "string"}}}),
        )]);

        provider_adapter(ModelProvider::Custom).sanitize_chat_request(&mut request);

        assert_eq!(request.service_tier, None);
        assert!(
            request.thinking.is_none(),
            "a provider-specific thinking extension must not reach an unknown server"
        );
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(request.temperature, Some(0.7));
        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire.get("reasoning").is_none());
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
            version(&headers_for(ApiBackend::Messages, Some("2024-10-22"))).as_deref(),
            Some("2024-10-22"),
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
    fn custom_responses_sends_only_the_vanilla_openai_surface() {
        let mut request = serde_json::json!({
            "model": "byo-model",
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "hello"}
                ]},
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}
            ],
            "include": ["reasoning.encrypted_content"],
            "store": false,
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

        assert_eq!(request["input"].as_array().expect("input").len(), 2);
        assert_eq!(request["store"], false);
        assert_eq!(request["include"][0], "reasoning.encrypted_content");
        assert_eq!(request["reasoning"]["effort"], "high");
        assert!(request["reasoning"].get("summary").is_none());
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

        let mut bare = serde_json::json!({
            "input": [],
            "include": [],
            "reasoning": {"summary": "concise"},
        });
        provider_adapter(ModelProvider::Custom).patch_responses_request(
            &mut bare,
            ResponsesRequestPolicy {
                local_effort: Some(ReasoningEffort::None),
                ..Default::default()
            },
        );
        assert!(bare.get("reasoning").is_none());
        assert!(bare.get("include").is_none());
    }
}
