//! Provider-specific transport policy for the sampling client.
//!
//! Authentication is intentionally not part of this adapter. API-key and
//! bearer resolution remain owned by [`crate::config::AuthScheme`] and
//! [`crate::config::BearerResolver`]; this module only projects a provider's
//! request and wire-protocol behavior.
//!
//! Each built-in [`ModelProvider`] lives in its own disjoint submodule under
//! `provider/<id>.rs` so provider changes stay isolated and reviewable.

use reqwest::RequestBuilder;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::Value;
use std::sync::{Arc, OnceLock};
use xai_grok_sampling_types::google_ai_studio::GenerateContentRequest;
use xai_grok_sampling_types::messages::{ContentBlock, MessageContent, MessagesRequest};
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ModelProvider, ModelWireCapabilities, PromptCacheKeyMode,
    ProviderProfile, ReasoningEffort, ReasoningSummary, RequestMetadataPolicy, ResponsesDialect,
    Role, SamplingError,
};

use crate::config::{CodexPermissions, SamplerConfig};

pub mod codex;
pub mod custom;
pub mod deepseek;
pub mod fireworks;
pub mod gemini;
pub mod kimi;
pub mod meta;
pub mod opencode_go;
pub mod openrouter;
pub mod runinfra;
pub mod wafer;
pub mod xai;
pub mod zai;

pub use codex::CodexProvider;
pub use custom::CustomProvider;
pub use deepseek::DeepSeekProvider;
pub use fireworks::FireworksProvider;
pub use gemini::GeminiProvider;
pub use kimi::KimiProvider;
pub use meta::MetaProvider;
pub use opencode_go::OpenCodeGoProvider;
pub use openrouter::OpenRouterProvider;
pub use runinfra::RuninfraProvider;
pub use wafer::WaferProvider;
pub use xai::XaiProvider;
pub use zai::ZaiProvider;

/// Process-level fallback for the `x-grok-client-identifier` header.
pub(crate) const DEFAULT_CLIENT_IDENTIFIER: &str = "grok-shell";
/// Current stable Anthropic Messages wire version.
pub(crate) const ANTHROPIC_VERSION: &str = "2023-06-01";
pub(crate) const X_CODEX_TURN_STATE_HEADER: &str = "x-codex-turn-state";
/// Codex session-affinity headers (codex-rs `build_session_headers`).
pub(crate) const CODEX_SESSION_ID_HEADER: &str = "session-id";
pub(crate) const CODEX_THREAD_ID_HEADER: &str = "thread-id";
pub(crate) const CODEX_CLIENT_REQUEST_ID_HEADER: &str = "x-client-request-id";
pub(crate) const X_CODEX_TURN_METADATA_HEADER: &str = "x-codex-turn-metadata";
pub(crate) const RESPONSES_LITE_HEADER: &str = "x-openai-internal-codex-responses-lite";

pub(crate) const MULTI_AGENT_MODE_OPEN_TAG: &str = "<multi_agent_mode>";
pub(crate) const MULTI_AGENT_MODE_CLOSE_TAG: &str = "</multi_agent_mode>";
pub(crate) const EXPLICIT_REQUEST_ONLY_MULTI_AGENT_MODE_TEXT: &str = "Any earlier instruction enabling proactive multi-agent delegation no longer applies. Do not spawn sub-agents unless the user or applicable AGENTS.md/skill instructions explicitly ask for sub-agents, delegation, or parallel agent work.";
pub(crate) const PROACTIVE_MULTI_AGENT_MODE_TEXT: &str = "Proactive multi-agent delegation is active. Any earlier instruction requiring an explicit user request before spawning sub-agents no longer applies. Use sub-agents when parallel work would materially improve speed or quality. This mode remains active until a later multi-agent mode developer message changes it.";

/// Provider-neutral input to the Responses request patching seam.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResponsesRequestPolicy {
    pub multi_agent_v2: bool,
    pub use_responses_lite: bool,
    pub local_effort: Option<ReasoningEffort>,
    pub ultra_effort: Option<ReasoningEffort>,
    pub verbosity: Option<String>,
    pub persistent_instructions: Option<String>,
    pub reasoning_summary: Option<ReasoningSummary>,
    pub codex_permissions: Option<CodexPermissions>,
    pub session_id: Option<String>,
    pub turn_id: Option<String>,
    /// Effective base URL of the target endpoint (lets Codex distinguish
    /// ChatGPT Codex backend from BYOK `api.openai.com` without reading creds).
    pub base_url: Option<String>,
    /// Per-model opt-in wire capabilities (used primarily by `CustomProvider`).
    pub wire_capabilities: ModelWireCapabilities,
}

/// Request metadata available to providers that use the xAI proxy contract or
/// session-affinity prompt caching.
#[derive(Clone, Copy, Debug)]
pub struct ProviderRequestHeaders<'a> {
    pub conv_id: &'a str,
    pub req_id: &'a str,
    pub model_id: &'a str,
    pub session_id: &'a str,
    pub turn_idx: Option<&'a str>,
    pub transient_retry: Option<&'a str>,
    pub agent_id: &'a str,
    pub deployment_id: Option<&'a str>,
    pub user_id: Option<&'a str>,
    /// Prompt-cache identity override (verbatim same-model forks inherit the
    /// parent's). Drives session-affinity headers and `prompt_cache_key`;
    /// telemetry headers keep `session_id`.
    pub cache_affinity_id: Option<&'a str>,
    /// Optional parent session id (used by providers like RunInfra's
    /// `x-parent-session-id` for subagent prefix sharing).
    pub parent_session_id: Option<&'a str>,
}

impl ProviderRequestHeaders<'_> {
    pub(crate) fn apply_x_grok(self, builder: RequestBuilder) -> RequestBuilder {
        let mut builder = builder
            .header("x-grok-conv-id", self.conv_id)
            .header("x-grok-req-id", self.req_id)
            .header("x-grok-model-override", self.model_id)
            .header("x-grok-session-id", self.session_id)
            .header("x-grok-agent-id", self.agent_id);
        if let Some(turn_idx) = self.turn_idx {
            builder = builder.header("x-grok-turn-idx", turn_idx);
        }
        if let Some(attempt) = self.transient_retry {
            builder = builder.header("x-grok-transient-retry", attempt);
        }
        if let Some(deployment_id) = self.deployment_id.filter(|value| !value.is_empty()) {
            builder = builder.header("x-grok-deployment-id", deployment_id);
        }
        if let Some(user_id) = self.user_id.filter(|value| !value.is_empty()) {
            builder = builder.header("x-grok-user-id", user_id);
        }
        builder
    }

    #[cfg(test)]
    pub(crate) fn apply_for_provider(
        self,
        builder: RequestBuilder,
        provider: ModelProvider,
    ) -> RequestBuilder {
        provider_adapter(provider).apply_request_headers(builder, self)
    }
}

/// Provider policy consumed by [`crate::client::SamplingClient`].
///
/// Implementations are stateless and registered once for the process. Methods
/// deliberately do not receive credentials or an auth scheme.
pub trait ProviderAdapter: std::fmt::Debug + Send + Sync {
    fn provider(&self) -> ModelProvider;

    fn profile(&self) -> ProviderProfile {
        self.provider().profile()
    }

    fn validate_backend(&self, backend: &ApiBackend) -> Result<(), SamplingError> {
        if self.profile().supports_backend(backend) {
            Ok(())
        } else {
            Err(SamplingError::InvalidConfiguration(
                "API backend is not supported by the selected provider",
            ))
        }
    }

    /// Remove provider-private headers that are forbidden by this profile.
    /// This runs both at client construction and immediately before send so
    /// extra headers, live auth, and header injectors cannot bypass policy.
    fn sanitize_headers(&self, headers: &mut HeaderMap) {
        if self.profile().request_metadata == RequestMetadataPolicy::StandardHeadersOnly {
            remove_x_grok_headers(headers);
        }
    }

    fn apply_default_headers(&self, headers: &mut HeaderMap, config: &SamplerConfig) {
        self.sanitize_headers(headers);
        if self.profile().request_metadata != RequestMetadataPolicy::XGrokHeaders {
            return;
        }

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
    }

    fn apply_request_headers(
        &self,
        builder: RequestBuilder,
        headers: ProviderRequestHeaders<'_>,
    ) -> RequestBuilder {
        let affinity_id = headers
            .cache_affinity_id
            .filter(|v| !v.is_empty())
            .or_else(|| (!headers.session_id.is_empty()).then_some(headers.session_id));
        let builder = self.apply_parent_session_affinity_headers(
            builder,
            affinity_id,
            headers.parent_session_id,
        );
        if self.profile().request_metadata == RequestMetadataPolicy::XGrokHeaders {
            headers.apply_x_grok(builder)
        } else {
            builder
        }
    }

    fn apply_responses_lite_header(&self, headers: &mut HeaderMap, enabled: bool) {
        headers.remove(RESPONSES_LITE_HEADER);
        if self.provider() == ModelProvider::Codex && enabled {
            headers.insert(RESPONSES_LITE_HEADER, HeaderValue::from_static("true"));
        }
    }

    /// Apply the provider's session identity headers for prompt-cache affinity.
    fn apply_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
    ) -> RequestBuilder {
        let _ = session_id;
        builder
    }

    /// Extended session-affinity hook supporting parent-session correlation
    /// (e.g. RunInfra `x-parent-session-id`). Defaults to
    /// [`Self::apply_session_affinity_headers`].
    fn apply_parent_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
        parent_session_id: Option<&str>,
    ) -> RequestBuilder {
        let _ = parent_session_id;
        self.apply_session_affinity_headers(builder, session_id)
    }

    /// Apply provider-owned Chat Completions constraints after shared defaults.
    fn sanitize_chat_request(&self, _request: &mut ChatCompletionRequest) {}

    /// Apply provider-owned Anthropic Messages constraints after shared defaults.
    fn sanitize_messages_request(&self, _request: &mut MessagesRequest) {}

    /// Apply provider-owned Google AI Studio constraints after shared defaults.
    fn sanitize_google_ai_studio_request(
        &self,
        _request: &mut GenerateContentRequest,
        _model: &str,
    ) {
    }

    /// Apply provider-owned Responses API JSON mutations after typed serialization.
    fn patch_responses_request(&self, _request_body: &mut Value, _policy: ResponsesRequestPolicy) {}

    /// Return the provider-owned cache key derived from stable session/affinity
    /// state, driven by [`ProviderProfile::prompt_cache`].
    fn prompt_cache_key(&self, session_id: Option<&str>) -> Option<String> {
        let key = session_id.filter(|value| !value.is_empty())?;
        match self.profile().prompt_cache.cache_key_mode {
            PromptCacheKeyMode::None => None,
            PromptCacheKeyMode::ResponsesOnly
            | PromptCacheKeyMode::ResponsesAndChat
            | PromptCacheKeyMode::ChatSessionIdAndResponses => Some(key.to_owned()),
        }
    }

    /// Backend-aware cache key helper: returns `Some(key)` only when the
    /// provider's [`ProviderProfile`] forwards a prompt-cache key on `backend`.
    fn prompt_cache_key_for_backend(
        &self,
        session_id: Option<&str>,
        backend: ApiBackend,
    ) -> Option<String> {
        self.profile()
            .forwards_prompt_cache_key(&backend)
            .then(|| self.prompt_cache_key(session_id))
            .flatten()
    }

    /// Whether this provider must use the redirect-free HTTP client so custom
    /// credentials never leak cross-origin on 3xx responses.
    fn requires_no_redirect_http_client(&self) -> bool {
        false
    }

    /// Optional process-wide per-provider concurrency cap.
    fn default_max_concurrent_requests(&self) -> Option<usize> {
        None
    }

    fn supports_turn_state(&self, backend: &ApiBackend) -> bool {
        self.profile().responses_dialect() == Some(ResponsesDialect::Codex)
            && *backend == ApiBackend::Responses
    }

    /// Remove any untrusted value and install only the first captured state.
    fn apply_turn_state_header(
        &self,
        headers: &mut HeaderMap,
        turn_state: Option<&Arc<OnceLock<String>>>,
    ) {
        headers.remove(X_CODEX_TURN_STATE_HEADER);
        if !self.supports_turn_state(&ApiBackend::Responses) {
            return;
        }
        if let Some(mut value) = turn_state
            .and_then(|state| state.get())
            .and_then(|state| HeaderValue::from_str(state).ok())
        {
            value.set_sensitive(true);
            headers.insert(X_CODEX_TURN_STATE_HEADER, value);
        }
    }

    fn capture_turn_state(&self, headers: &HeaderMap, turn_state: Option<&Arc<OnceLock<String>>>) {
        if !self.supports_turn_state(&ApiBackend::Responses) {
            return;
        }
        let Some(state) = turn_state else {
            return;
        };
        let Some(value) = headers
            .get(X_CODEX_TURN_STATE_HEADER)
            .and_then(|value| value.to_str().ok())
        else {
            return;
        };
        let _ = state.set(value.to_owned());
    }

    /// Absorb the forward-compatible Responses metadata side channel.
    fn absorb_response_metadata(
        &self,
        event_name: &str,
        data: &str,
        turn_state: Option<&Arc<OnceLock<String>>>,
    ) -> bool {
        let parsed = serde_json::from_str::<Value>(data).ok();
        let is_metadata = event_name == "response.metadata"
            || parsed
                .as_ref()
                .and_then(|value| value.get("type"))
                .and_then(Value::as_str)
                == Some("response.metadata");
        if !is_metadata {
            return false;
        }

        if let Some(response_id) = parsed
            .as_ref()
            .and_then(|value| value.get("response_id"))
            .and_then(Value::as_str)
        {
            tracing::trace!(%response_id, provider = self.provider().as_str(), "received response metadata");
        }

        if self.profile().responses_dialect() == Some(ResponsesDialect::Codex) {
            let value = parsed
                .as_ref()
                .and_then(|value| value.get("headers"))
                .and_then(Value::as_object)
                .and_then(|headers| {
                    headers.iter().find_map(|(name, value)| {
                        name.eq_ignore_ascii_case(X_CODEX_TURN_STATE_HEADER)
                            .then(|| response_metadata_header_value(value))
                            .flatten()
                    })
                });
            if let (Some(state), Some(value)) = (turn_state, value) {
                let _ = state.set(value);
            }
        }

        true
    }

    fn sends_doom_loop_opt_in(&self) -> bool {
        self.profile().request_metadata == RequestMetadataPolicy::XGrokHeaders
    }

    fn normalizes_response_events(&self) -> bool {
        self.profile().responses_dialect().is_some()
    }

    fn ignores_unknown_response_event(&self, error: &SamplingError, data: &str) -> bool {
        self.profile().tolerates_unknown_response_events()
            && is_unknown_top_level_response_event(error, data)
    }
}

/// One entry in the built-in provider registry.
#[derive(Clone, Copy, Debug)]
pub struct ProviderRegistration {
    pub provider: ModelProvider,
    pub adapter: &'static dyn ProviderAdapter,
}

static XAI_PROVIDER: XaiProvider = XaiProvider;
static CODEX_PROVIDER: CodexProvider = CodexProvider;
static KIMI_PROVIDER: KimiProvider = KimiProvider;
static FIREWORKS_PROVIDER: FireworksProvider = FireworksProvider;
static DEEPSEEK_PROVIDER: DeepSeekProvider = DeepSeekProvider;
static META_PROVIDER: MetaProvider = MetaProvider;
static OPEN_CODE_GO_PROVIDER: OpenCodeGoProvider = OpenCodeGoProvider;
static WAFER_PROVIDER: WaferProvider = WaferProvider;
static ZAI_PROVIDER: ZaiProvider = ZaiProvider;
static RUNINFRA_PROVIDER: RuninfraProvider = RuninfraProvider;
static GEMINI_PROVIDER: GeminiProvider = GeminiProvider;
static OPENROUTER_PROVIDER: OpenRouterProvider = OpenRouterProvider;
static CUSTOM_PROVIDER: CustomProvider = CustomProvider;

/// Complete registry for the built-in providers.
pub static PROVIDER_REGISTRY: [ProviderRegistration; 13] = [
    ProviderRegistration {
        provider: ModelProvider::Xai,
        adapter: &XAI_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::Codex,
        adapter: &CODEX_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::Kimi,
        adapter: &KIMI_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::Fireworks,
        adapter: &FIREWORKS_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::DeepSeek,
        adapter: &DEEPSEEK_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::Meta,
        adapter: &META_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::OpenCodeGo,
        adapter: &OPEN_CODE_GO_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::Wafer,
        adapter: &WAFER_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::Zai,
        adapter: &ZAI_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::Runinfra,
        adapter: &RUNINFRA_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::Gemini,
        adapter: &GEMINI_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::OpenRouter,
        adapter: &OPENROUTER_PROVIDER,
    },
    ProviderRegistration {
        provider: ModelProvider::Custom,
        adapter: &CUSTOM_PROVIDER,
    },
];

/// Look up the stateless transport adapter for a built-in provider.
pub fn provider_adapter(provider: ModelProvider) -> &'static dyn ProviderAdapter {
    match provider {
        ModelProvider::Xai => PROVIDER_REGISTRY[0].adapter,
        ModelProvider::Codex => PROVIDER_REGISTRY[1].adapter,
        ModelProvider::Kimi => PROVIDER_REGISTRY[2].adapter,
        ModelProvider::Fireworks => PROVIDER_REGISTRY[3].adapter,
        ModelProvider::DeepSeek => PROVIDER_REGISTRY[4].adapter,
        ModelProvider::Meta => PROVIDER_REGISTRY[5].adapter,
        ModelProvider::OpenCodeGo => PROVIDER_REGISTRY[6].adapter,
        ModelProvider::Wafer => PROVIDER_REGISTRY[7].adapter,
        ModelProvider::Zai => PROVIDER_REGISTRY[8].adapter,
        ModelProvider::Runinfra => PROVIDER_REGISTRY[9].adapter,
        ModelProvider::Gemini => PROVIDER_REGISTRY[10].adapter,
        ModelProvider::OpenRouter => PROVIDER_REGISTRY[11].adapter,
        ModelProvider::Custom => PROVIDER_REGISTRY[12].adapter,
    }
}

// ============================================================================
// Shared credential-free wire helpers for provider submodules
// ============================================================================

pub(crate) fn remove_x_grok_headers(headers: &mut HeaderMap) {
    let private_headers = headers
        .keys()
        .filter(|name| name.as_str().starts_with("x-grok-"))
        .cloned()
        .collect::<Vec<_>>();
    for name in private_headers {
        headers.remove(name);
    }
}

pub(crate) fn insert_optional_header(
    headers: &mut HeaderMap,
    name: &'static str,
    value: Option<&str>,
) {
    let Some(value) = value else {
        return;
    };
    if let Ok(value) = HeaderValue::from_str(value) {
        headers.insert(HeaderName::from_static(name), value);
    }
}

pub(crate) fn ensure_reasoning_object(request_body: &mut Value) {
    if !request_body.get("reasoning").is_some_and(Value::is_object) {
        request_body["reasoning"] = serde_json::json!({});
    }
}

pub(crate) fn responses_message_text(item: &Value) -> Option<String> {
    match item.get("content")? {
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => {
            let text = parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n");
            (!text.is_empty()).then_some(text)
        }
        _ => None,
    }
}

fn response_metadata_header_value(value: &Value) -> Option<String> {
    match value {
        Value::String(value) => Some(value.clone()),
        Value::Array(values) => values.first().and_then(response_metadata_header_value),
        _ => None,
    }
}

pub(crate) fn is_unknown_top_level_response_event(error: &SamplingError, data: &str) -> bool {
    let SamplingError::Serialization(error) = error else {
        return false;
    };
    let Some(event_type) = serde_json::from_str::<Value>(data)
        .ok()
        .and_then(|value| value.get("type").and_then(Value::as_str).map(str::to_owned))
    else {
        return false;
    };
    error
        .to_string()
        .contains(&format!("unknown variant `{event_type}`"))
}

/// Strip provider-private Chat Completions extensions that do not belong to
/// `provider`, preventing cross-provider leakage on reused requests or
/// mid-session switches.
pub(crate) fn strip_foreign_chat_extensions(
    request: &mut ChatCompletionRequest,
    provider: ModelProvider,
) {
    if provider != ModelProvider::OpenRouter {
        request.reasoning = None;
        request.plugins = None;
        request.provider = None;
        request.cache_control = None;
        request.session_id = None;
        for message in &mut request.messages {
            message.reasoning = None;
            message.reasoning_details = None;
        }
    }
    if provider != ModelProvider::Zai {
        request.thinking = None;
        request.tool_stream = None;
    }
    if provider != ModelProvider::Fireworks {
        request.reasoning_history = None;
        request.context_length_exceeded_behavior = None;
    }
    if provider != ModelProvider::Kimi {
        request.prompt_cache_options = None;
    }
    if provider != ModelProvider::Meta {
        request.prompt_cache_retention = None;
    }
    if provider != ModelProvider::Gemini {
        for message in &mut request.messages {
            for tc in &mut message.tool_calls {
                tc.extra_content = None;
            }
        }
    }
    if !provider
        .profile()
        .forwards_prompt_cache_key(&ApiBackend::ChatCompletions)
    {
        request.prompt_cache_key = None;
    }
}

/// Remove unsigned `ContentBlock::Thinking` blocks from a Messages request.
///
/// Strict Anthropic Messages hosts reject `thinking` blocks whose `signature`
/// is missing or empty (for example when switching mid-session from a Chat
/// Completions or Gemini model into Claude).
pub(crate) fn strip_unsigned_anthropic_thinking_blocks(request: &mut MessagesRequest) {
    for msg in &mut request.messages {
        if let MessageContent::Blocks(blocks) = &mut msg.content {
            blocks.retain(|block| {
                !matches!(block, ContentBlock::Thinking { signature, .. } if signature.is_empty())
            });
        }
    }
}

/// Ensure assistant messages carrying `tool_calls` also carry a non-`None`
/// `reasoning_content` string when required by strict thinking-mode tool loops
/// (e.g. Kimi K2.5/K3/K3.1 or DeepSeek thinking mode after a cross-provider
/// switch from a non-reasoning model).
#[allow(dead_code)]
pub(crate) fn backfill_missing_reasoning_content(request: &mut ChatCompletionRequest) {
    for message in &mut request.messages {
        if message.role == Role::Assistant
            && !message.tool_calls.is_empty()
            && message.reasoning_content.is_none()
        {
            message.reasoning_content = Some(String::new());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_is_complete_and_profiles_match_keys() {
        let expected = [
            ModelProvider::Xai,
            ModelProvider::Codex,
            ModelProvider::Kimi,
            ModelProvider::Fireworks,
            ModelProvider::DeepSeek,
            ModelProvider::Meta,
            ModelProvider::OpenCodeGo,
            ModelProvider::Wafer,
            ModelProvider::Zai,
            ModelProvider::Runinfra,
            ModelProvider::Gemini,
            ModelProvider::OpenRouter,
            ModelProvider::Custom,
        ];
        assert_eq!(PROVIDER_REGISTRY.len(), expected.len());
        for provider in expected {
            let entries = PROVIDER_REGISTRY
                .iter()
                .filter(|entry| entry.provider == provider)
                .collect::<Vec<_>>();
            assert_eq!(entries.len(), 1, "provider registry entry for {provider:?}");
            let adapter = provider_adapter(provider);
            assert_eq!(adapter.provider(), provider);
            assert_eq!(adapter.profile(), provider.profile());
            assert_eq!(entries[0].adapter.provider(), provider);
        }
    }

    #[test]
    fn prompt_cache_and_event_policy_follow_provider_profile() {
        let xai = provider_adapter(ModelProvider::Xai);
        let codex = provider_adapter(ModelProvider::Codex);
        let kimi = provider_adapter(ModelProvider::Kimi);
        let fireworks = provider_adapter(ModelProvider::Fireworks);
        let deepseek = provider_adapter(ModelProvider::DeepSeek);
        let meta = provider_adapter(ModelProvider::Meta);
        let opencode_go = provider_adapter(ModelProvider::OpenCodeGo);
        let wafer = provider_adapter(ModelProvider::Wafer);
        let zai = provider_adapter(ModelProvider::Zai);
        let runinfra = provider_adapter(ModelProvider::Runinfra);
        let gemini = provider_adapter(ModelProvider::Gemini);
        let openrouter = provider_adapter(ModelProvider::OpenRouter);
        let custom = provider_adapter(ModelProvider::Custom);

        assert_eq!(xai.prompt_cache_key(Some("session")), None);
        assert_eq!(
            codex.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert_eq!(
            kimi.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert_eq!(
            fireworks.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert_eq!(deepseek.prompt_cache_key(Some("session")), None);
        assert_eq!(
            meta.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert_eq!(
            opencode_go.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert_eq!(wafer.prompt_cache_key(Some("session")), None);
        assert_eq!(zai.prompt_cache_key(Some("session")), None);
        assert_eq!(
            runinfra.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert_eq!(gemini.prompt_cache_key(Some("session")), None);
        assert_eq!(
            openrouter.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert_eq!(custom.prompt_cache_key(Some("session")), None);

        assert!(!xai.supports_turn_state(&ApiBackend::Responses));
        assert!(codex.supports_turn_state(&ApiBackend::Responses));
        assert!(xai.sends_doom_loop_opt_in());
        assert!(!codex.sends_doom_loop_opt_in());
        assert!(xai.normalizes_response_events());
        assert!(codex.normalizes_response_events());
        assert!(kimi.normalizes_response_events());
        assert!(!fireworks.normalizes_response_events());
        assert!(deepseek.normalizes_response_events());
        assert!(meta.normalizes_response_events());
        assert!(opencode_go.normalizes_response_events());
        assert!(!wafer.normalizes_response_events());
        assert!(!zai.normalizes_response_events());
        assert!(!runinfra.normalizes_response_events());
        assert!(!gemini.normalizes_response_events());
        assert!(openrouter.normalizes_response_events());
        assert!(custom.normalizes_response_events());
        assert!(custom.requires_no_redirect_http_client());
        assert!(!xai.requires_no_redirect_http_client());
    }

    #[test]
    fn request_patching_is_selected_only_by_provider_adapter() {
        let base = serde_json::json!({
            "input": [
                {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "base prompt"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}
            ],
            "reasoning": {"effort": "xhigh", "summary": "concise"}
        });
        for provider in [
            ModelProvider::Xai,
            ModelProvider::Codex,
            ModelProvider::Kimi,
            ModelProvider::Fireworks,
            ModelProvider::DeepSeek,
            ModelProvider::Meta,
            ModelProvider::OpenCodeGo,
            ModelProvider::Wafer,
            ModelProvider::Zai,
            ModelProvider::Runinfra,
            ModelProvider::Gemini,
            ModelProvider::OpenRouter,
            ModelProvider::Custom,
        ] {
            let mut request = base.clone();
            let original = request.clone();
            provider_adapter(provider).patch_responses_request(
                &mut request,
                ResponsesRequestPolicy {
                    multi_agent_v2: false,
                    local_effort: Some(ReasoningEffort::Max),
                    reasoning_summary: None,
                    ..Default::default()
                },
            );

            match provider {
                ModelProvider::Codex => {
                    assert_eq!(request["instructions"], "base prompt");
                    assert_eq!(request["input"].as_array().unwrap().len(), 1);
                    assert_eq!(request["reasoning"]["effort"], "max");
                    assert!(request["reasoning"].get("summary").is_none());
                }
                ModelProvider::Kimi => {
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["store"], false);
                    assert_eq!(request["reasoning"]["effort"], "max");
                    assert!(request["reasoning"].get("summary").is_none());
                }
                ModelProvider::DeepSeek => {
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["reasoning"]["effort"], "max");
                    assert!(request["reasoning"].get("summary").is_none());
                }
                ModelProvider::Meta => {
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["reasoning"]["effort"], "xhigh");
                    assert!(request["reasoning"].get("summary").is_none());
                }
                ModelProvider::OpenCodeGo => {
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["reasoning"]["effort"], "max");
                    assert!(request["reasoning"].get("summary").is_none());
                }
                ModelProvider::OpenRouter => {
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["store"], false);
                    assert_eq!(request["reasoning"]["effort"], "max");
                    assert!(request["reasoning"].get("summary").is_none());
                    assert_eq!(
                        request["plugins"],
                        serde_json::json!([{"id": "context-compression", "enabled": false}])
                    );
                }
                ModelProvider::Custom => {
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["reasoning"]["effort"], "xhigh");
                    assert!(request["reasoning"].get("summary").is_none());
                }
                _ => assert_eq!(request, original),
            }
        }
    }
}
