//! Provider-specific transport policy for the sampling client.
//!
//! Authentication is intentionally not part of this adapter. API-key and
//! bearer resolution remain owned by [`crate::config::AuthScheme`] and
//! [`crate::config::BearerResolver`]; this module only projects a provider's
//! request and Responses-wire behavior.

use reqwest::RequestBuilder;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::Value;
use std::sync::{Arc, OnceLock};
use xai_grok_sampling_types::{
    ApiBackend, ChatCompletionRequest, ChatContentBlock, ChatReasoningConfig, ChatRequestMessage,
    ChatThinkingMode, MessageContent, ModelProvider, ProviderProfile, ReasoningEffort,
    ReasoningSummary, RequestMetadataPolicy, ResponsesDialect, Role, SamplingError,
};

use crate::config::{CodexApprovalPolicy, CodexPermissions, SamplerConfig};

/// Process-level fallback for the `x-grok-client-identifier` header.
const DEFAULT_CLIENT_IDENTIFIER: &str = "grok-shell";
/// Current stable Anthropic Messages wire version. A custom endpoint on the
/// Messages backend gets this when its model entry does not pin a version.
const ANTHROPIC_VERSION: &str = "2023-06-01";
pub(crate) const X_CODEX_TURN_STATE_HEADER: &str = "x-codex-turn-state";
/// Codex session-affinity headers (codex-rs `build_session_headers`).
///
/// The ChatGPT Codex backend activates per-conversation prompt caching only
/// when a session identity header accompanies the body's `prompt_cache_key`;
/// with the body key alone, every request only hits the globally shared
/// instruction-prefix cache (verified empirically against
/// `/backend-api/codex/responses`: identical back-to-back requests report
/// `cached_tokens: 0` without these headers and a full prefix hit with them).
pub(crate) const CODEX_SESSION_ID_HEADER: &str = "session-id";
pub(crate) const CODEX_THREAD_ID_HEADER: &str = "thread-id";
pub(crate) const CODEX_CLIENT_REQUEST_ID_HEADER: &str = "x-client-request-id";
pub(crate) const X_CODEX_TURN_METADATA_HEADER: &str = "x-codex-turn-metadata";
pub(crate) const RESPONSES_LITE_HEADER: &str = "x-openai-internal-codex-responses-lite";
pub(crate) const FIREWORKS_SESSION_AFFINITY_HEADER: &str = "x-session-affinity";
pub(crate) const RUNINFRA_SESSION_ID_HEADER: &str = "x-session-id";
pub(crate) const OPENROUTER_SESSION_ID_HEADER: &str = "x-session-id";
pub(crate) const X_OPENCODE_SESSION_HEADER: &str = "x-opencode-session";

/// Fallback `x-opencode-session` for requests that carry no session id.
fn process_opencode_session_id() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| format!("open-grok-{}", uuid::Uuid::new_v4()))
}

pub(crate) const MULTI_AGENT_MODE_OPEN_TAG: &str = "<multi_agent_mode>";
pub(crate) const MULTI_AGENT_MODE_CLOSE_TAG: &str = "</multi_agent_mode>";
pub(crate) const EXPLICIT_REQUEST_ONLY_MULTI_AGENT_MODE_TEXT: &str = "Any earlier instruction enabling proactive multi-agent delegation no longer applies. Do not spawn sub-agents unless the user or applicable AGENTS.md/skill instructions explicitly ask for sub-agents, delegation, or parallel agent work.";
pub(crate) const PROACTIVE_MULTI_AGENT_MODE_TEXT: &str = "Proactive multi-agent delegation is active. Any earlier instruction requiring an explicit user request before spawning sub-agents no longer applies. Use sub-agents when parallel work would materially improve speed or quality. This mode remains active until a later multi-agent mode developer message changes it.";

/// Provider-neutral input to the Responses request patching seam.
#[derive(Clone, Debug, Default, PartialEq)]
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
    /// Catalog/request service-tier id. Used to JSON-patch `ultrafast`.
    pub service_tier: Option<String>,
    /// Explicit `prompt_cache_options` object (e.g. `{"ttl": "30m"}`) to attach
    /// on Codex Responses requests. `None` omits the field, matching
    /// `openai/codex` (`ResponsesApiRequest::prompt_cache_options`).
    pub prompt_cache_options: Option<Value>,
}

/// Request metadata available to providers that use the xAI proxy contract.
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
    /// parent's). Drives session-affinity headers only; the `x-grok-*`
    /// telemetry headers keep `session_id`.
    pub cache_affinity_id: Option<&'a str>,
}

impl ProviderRequestHeaders<'_> {
    fn apply_x_grok(self, builder: RequestBuilder) -> RequestBuilder {
        // A session-scoped conversation id (main turns and forks send the
        // session id) follows the prompt-cache affinity so Chat Completions,
        // which has no body cache key, stays sticky to the warmed prefix. An
        // explicitly labeled auxiliary conversation (`btw-*`, `recap-*`) keeps
        // its own id; it routes through `prompt_cache_key` instead.
        let session_scoped = self.conv_id.is_empty() || self.conv_id == self.session_id;
        let conv_id = match self.cache_affinity_id.filter(|value| !value.is_empty()) {
            Some(affinity) if session_scoped => affinity,
            _ => self.conv_id,
        };
        let mut builder = builder
            .header("x-grok-conv-id", conv_id)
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

        // xAI's API gates requests on a parseable client version and rejects
        // absent/unparseable ones with 426 ("version (none)"). The session's
        // configured client_version can legitimately be None on cross-provider
        // paths (e.g. a Codex-parented subagent overriding to a Grok model),
        // so fall back to this build's own version, normalized to its base
        // semver (the fork's `-open-grok.N` pre-release suffix is not part of
        // the upstream version grammar the gate parses).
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
        let affinity_id = headers.cache_affinity_id.unwrap_or(headers.session_id);
        let builder = self.apply_session_affinity_headers(builder, Some(affinity_id));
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

    /// Apply the provider's session identity headers for prompt-cache
    /// affinity. Channels are declared on [`ProviderProfile::cache_policy`]
    /// so a live model switch cannot copy Codex or `x-grok-*` headers onto
    /// Fireworks, Go, or RunInfra.
    fn apply_session_affinity_headers(
        &self,
        builder: RequestBuilder,
        session_id: Option<&str>,
    ) -> RequestBuilder {
        let affinity = self.profile().cache_policy.affinity;
        let Some(session_id) = session_id.filter(|value| !value.is_empty()) else {
            // OpenCode Go rejects any request without `x-opencode-session`
            // (`MissingSessionID`), including session-less auxiliary calls.
            // Those get one stable per-process id, which also keeps their
            // sticky routing consistent.
            if affinity.opencode_go_session {
                return builder.header(X_OPENCODE_SESSION_HEADER, process_opencode_session_id());
            }
            return builder;
        };
        let mut builder = builder;
        if affinity.codex_session_headers {
            builder = builder
                .header(CODEX_SESSION_ID_HEADER, session_id)
                .header(CODEX_THREAD_ID_HEADER, session_id)
                .header(CODEX_CLIENT_REQUEST_ID_HEADER, session_id);
        }
        if affinity.fireworks_session {
            builder = builder.header(FIREWORKS_SESSION_AFFINITY_HEADER, session_id);
        }
        if affinity.openrouter_session {
            builder = builder.header(OPENROUTER_SESSION_ID_HEADER, session_id);
        }
        if affinity.runinfra_session {
            builder = builder.header(RUNINFRA_SESSION_ID_HEADER, session_id);
        }
        if affinity.opencode_go_session {
            builder = builder.header(X_OPENCODE_SESSION_HEADER, session_id);
        }
        builder
    }

    /// Strip or keep Chat Completions cache fields according to the profile.
    fn apply_shared_chat_cache_policy(&self, request: &mut ChatCompletionRequest) {
        let policy = self.profile().cache_policy;
        if !policy.affinity.prompt_cache_key {
            request.prompt_cache_key = None;
        }
        if policy.affinity.openrouter_session {
            if request
                .session_id
                .as_deref()
                .is_none_or(|value| value.is_empty())
            {
                request.session_id = request.prompt_cache_key.clone();
            }
        } else {
            request.session_id = None;
        }
    }

    /// Apply provider-owned request constraints after shared defaults. Most
    /// OpenAI-compatible providers need no rewrite beyond the shared cache
    /// policy.
    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        request.plugins = None;
    }

    fn patch_responses_request(&self, request_body: &mut Value, policy: ResponsesRequestPolicy) {
        match self.profile().responses_dialect() {
            None | Some(ResponsesDialect::Xai) => {}
            Some(ResponsesDialect::Codex) => patch_codex_responses_request(request_body, policy),
            Some(ResponsesDialect::DeepSeek) => {
                patch_deepseek_responses_request(request_body, policy)
            }
            Some(ResponsesDialect::Meta) => patch_meta_responses_request(request_body, policy),
            Some(ResponsesDialect::OpenAi) => patch_openai_responses_request(request_body, policy),
        }
    }

    /// Return the provider-owned cache key derived from stable request state.
    fn prompt_cache_key(&self, session_id: Option<&str>) -> Option<String> {
        if !self.profile().cache_policy.affinity.prompt_cache_key {
            return None;
        }
        session_id
            .filter(|session_id| !session_id.is_empty())
            .map(str::to_owned)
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
    ///
    /// xAI historically swallowed this event too, so all adapters preserve
    /// that compatibility. Only the Codex dialect captures routing state.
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

        match self.profile().responses_dialect() {
            None
            | Some(
                ResponsesDialect::Xai
                | ResponsesDialect::DeepSeek
                | ResponsesDialect::Meta
                | ResponsesDialect::OpenAi,
            ) => {}
            Some(ResponsesDialect::Codex) => {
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
        }

        true
    }

    fn sends_doom_loop_opt_in(&self) -> bool {
        self.profile().request_metadata == RequestMetadataPolicy::XGrokHeaders
    }

    /// Both current dialects need the dependency-boundary compatibility pass.
    fn normalizes_response_events(&self) -> bool {
        match self.profile().responses_dialect() {
            None => false,
            Some(
                ResponsesDialect::Xai
                | ResponsesDialect::Codex
                | ResponsesDialect::DeepSeek
                | ResponsesDialect::Meta
                | ResponsesDialect::OpenAi,
            ) => true,
        }
    }

    fn ignores_unknown_response_event(&self, error: &SamplingError, data: &str) -> bool {
        self.profile().responses_dialect() == Some(ResponsesDialect::Codex)
            && is_unknown_top_level_response_event(error, data)
    }
}

#[derive(Debug)]
pub struct XaiProvider;

impl ProviderAdapter for XaiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Xai
    }
}

#[derive(Debug)]
pub struct CodexProvider;

impl ProviderAdapter for CodexProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Codex
    }
}

#[derive(Debug)]
pub struct KimiProvider;

impl ProviderAdapter for KimiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Kimi
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        // Kimi's coding models own their sampling policy. Moonshot documents
        // temperature/top_p as fixed for this lane, so do not forward either
        // user or global defaults. Penalty tuning is likewise provider-owned
        // for the coding models.
        request.temperature = None;
        request.top_p = None;
        request.frequency_penalty = None;
        request.presence_penalty = None;
        request.service_tier = None;
        request.search_parameters = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
        request.reasoning_effort = request.reasoning_effort.and_then(map_kimi_effort);
    }
}

/// Fireworks AI is an ordinary OpenAI-compatible Chat Completions provider.
/// Unlike Kimi's coding lane, Fireworks accepts standard sampling fields, so
/// the shared defaults are forwarded unchanged.
#[derive(Debug)]
pub struct FireworksProvider;

impl ProviderAdapter for FireworksProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Fireworks
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        request.reasoning_effort = None;
        // Fireworks validates the chat schema strictly and rejects the whole
        // request with 400 "Extra inputs are not permitted" when a replayed
        // assistant message still carries Open Grok's internal per-message
        // `model_id` attribution (any multi-request turn hits this: the
        // second request replays the first assistant message). The request-
        // level `model` field is the real selector, so drop the bookkeeping
        // field for this provider. `reasoning_content` is left as-is: it is
        // part of the GLM/OpenAI-compatible reply contract, not our metadata.
        for message in &mut request.messages {
            message.model_id = None;
        }
        if let Some(tools) = &mut request.tools {
            for tool in tools {
                normalize_fireworks_schema(&mut tool.function.parameters);
            }
        }
    }
}

#[derive(Debug)]
pub struct DeepSeekProvider;

impl ProviderAdapter for DeepSeekProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::DeepSeek
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        for message in &mut request.messages {
            message.model_id = None;
        }
        request.service_tier = None;
        if matches!(
            request.response_format.as_ref(),
            Some(xai_grok_sampling_types::rs::ResponseFormat::JsonSchema { .. })
        ) {
            request.response_format = Some(xai_grok_sampling_types::rs::ResponseFormat::JsonObject);
        }
        apply_deepseek_chat_thinking_contract(request);
    }
}

/// DeepSeek Chat Completions documents the effort set none/low/high/max.
fn normalize_deepseek_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::None => ReasoningEffort::None,
        ReasoningEffort::Minimal | ReasoningEffort::Low => ReasoningEffort::Low,
        ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::Xhigh => {
            ReasoningEffort::High
        }
        ReasoningEffort::Max | ReasoningEffort::Ultra => ReasoningEffort::Max,
    }
}

/// Thinking-mode wire rules for DeepSeek Chat Completions:
///
/// - A forced `tool_choice` (`required` or a named function) is HTTP 400 while
///   thinking is on, so thinking is switched off for that request (`thinking`
///   wins over `reasoning_effort` on DeepSeek, so both are set).
/// - With tools in thinking mode, every prior assistant turn must carry
///   `reasoning_content`; turns that lack it (cross-provider history,
///   synthetic backend-tool summaries) get an empty string.
fn apply_deepseek_chat_thinking_contract(request: &mut ChatCompletionRequest) {
    use xai_grok_sampling_types::{ChatThinkingType, Role, ToolChoice};

    request.reasoning_effort = request.reasoning_effort.map(normalize_deepseek_effort);
    let forced_tool_choice = match request.tool_choice.as_ref() {
        Some(ToolChoice::Function { .. }) => true,
        Some(ToolChoice::Preset(preset)) => preset.eq_ignore_ascii_case("required"),
        None => false,
    };
    if forced_tool_choice {
        request.reasoning_effort = Some(ReasoningEffort::None);
        request.thinking = Some(ChatThinkingMode {
            thinking_type: ChatThinkingType::Disabled,
            clear_thinking: None,
        });
        return;
    }
    let thinking_disabled = request.reasoning_effort == Some(ReasoningEffort::None)
        || request
            .thinking
            .as_ref()
            .is_some_and(|mode| mode.thinking_type == ChatThinkingType::Disabled);
    let has_tools = request
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty());
    if thinking_disabled || !has_tools {
        return;
    }
    for message in &mut request.messages {
        if message.role == Role::Assistant && message.reasoning_content.is_none() {
            message.reasoning_content = Some(String::new());
        }
    }
}

#[derive(Debug)]
pub struct MetaProvider;

impl ProviderAdapter for MetaProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Meta
    }
}

#[derive(Debug)]
pub struct OpenCodeGoProvider;

impl ProviderAdapter for OpenCodeGoProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::OpenCodeGo
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        for message in &mut request.messages {
            message.model_id = None;
        }
        request.service_tier = None;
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
}

/// Wafer AI is an ordinary OpenAI-compatible Chat Completions provider.
#[derive(Debug)]
pub struct WaferProvider;

impl ProviderAdapter for WaferProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Wafer
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        request.service_tier = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
        // Wafer's documented effort set is none/low/medium/high/xhigh/max;
        // fold Open Grok's extra tiers onto it.
        request.reasoning_effort = request.reasoning_effort.map(|effort| match effort {
            ReasoningEffort::Minimal => ReasoningEffort::Low,
            ReasoningEffort::Ultra => ReasoningEffort::Max,
            other => other,
        });
        // Thinking-mode tool loops expect `reasoning_content` on replayed
        // assistant tool-call turns (e.g. after a mid-session switch from a
        // non-reasoning model). Never backfill when reasoning is off.
        if request
            .reasoning_effort
            .is_some_and(|effort| effort != ReasoningEffort::None)
        {
            for message in &mut request.messages {
                if message.role == xai_grok_sampling_types::Role::Assistant
                    && !message.tool_calls.is_empty()
                    && message.reasoning_content.is_none()
                {
                    message.reasoning_content = Some(String::new());
                }
            }
        }
    }
}

/// Z AI is an OpenAI-compatible Chat Completions provider (GLM models).
/// Unlike Wafer, Z AI keeps `reasoning_effort` so callers can drive its
/// "thinking mode", and a requested effort turns on the explicit `thinking`
/// object Z AI expects alongside it; it still drops Grok-internal
/// `service_tier` and per-message `model_id` metadata.
#[derive(Debug)]
pub struct ZaiProvider;

impl ProviderAdapter for ZaiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Zai
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        request.service_tier = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
        // Z AI gates GLM thinking with an explicit `thinking` object; a
        // requested reasoning_effort implies thinking enabled.
        request.thinking = request
            .reasoning_effort
            .is_some()
            .then(ChatThinkingMode::enabled);
        if request
            .tools
            .as_ref()
            .is_some_and(|tools| !tools.is_empty())
        {
            request.tool_choice = Some(xai_grok_sampling_types::ToolChoice::auto());
            request.tool_stream = Some(true);
        } else {
            request.tool_choice = None;
            request.tool_stream = None;
        }
        if matches!(
            request.response_format.as_ref(),
            Some(xai_grok_sampling_types::rs::ResponseFormat::JsonSchema { .. })
        ) {
            // Z AI 400s `json_schema`. Drop it rather than guess a json_object
            // payload the vendor may still reject.
            request.response_format = None;
        }
        if let Some(effort) = request.reasoning_effort
            && request.wire_capabilities.remap_unsupported_efforts_to_high
            && matches!(
                effort,
                ReasoningEffort::Medium
                    | ReasoningEffort::None
                    | ReasoningEffort::Minimal
                    | ReasoningEffort::Xhigh
            )
        {
            request.reasoning_effort = Some(ReasoningEffort::High);
        }
    }
}

/// RunInfra is an OpenAI-compatible Chat Completions provider. It keeps
/// `reasoning_effort` (hosted models reason by default) and remaps DeepSeek
/// V4 Flash's high/xhigh/max values to the `max` token the gateway honors.
/// It still drops Grok-internal `service_tier` and per-message `model_id`.
#[derive(Debug)]
pub struct RuninfraProvider;

impl ProviderAdapter for RuninfraProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Runinfra
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        request.service_tier = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
        if let Some(effort) = request.reasoning_effort
            && request.wire_capabilities.clamp_none_effort_to_low
            && effort == ReasoningEffort::None
        {
            request.reasoning_effort = Some(ReasoningEffort::Low);
        }
    }
}

/// Google Gemini API / AI Studio OpenAI-compatible Chat Completions.
/// Keeps `reasoning_effort` (the official thinking control) and remaps
/// values Gemini 3 rejects. Does not send Z AI `thinking` or Gemini-native
/// `thinking_level` — those overlap `reasoning_effort` and 400.
#[derive(Debug)]
pub struct GeminiProvider;

/// A user-supplied server address (custom-provider wizard, `[model.*]` with
/// `provider = "custom"`). The endpoint is untrusted third-party infrastructure
/// and its wire support is unknown, so this adapter sends only the plain
/// protocol it was configured for: OpenAI Chat Completions, vanilla OpenAI
/// Responses, or Anthropic Messages.
///
/// Nothing provider-private leaves the process on this route: no `x-grok-*`
/// headers (standard metadata policy), no session-id cache keys, no hosted
/// tools, no Code Mode transport, and no built-in credentials. Chat-only
/// extensions that OpenAI-compatible servers commonly reject (`thinking`,
/// per-message `model_id`) and Grok-internal `service_tier` are dropped.
#[derive(Debug)]
pub struct CustomProvider;

/// OpenRouter is an OpenAI-compatible Chat Completions gateway. It maps
/// `reasoning_effort` onto the nested `reasoning` object OpenRouter
/// documents, copies replayed thinking onto `messages[].reasoning`, and
/// drops Grok-internal `service_tier` plus per-message `model_id`.
#[derive(Debug)]
pub struct OpenRouterProvider;

impl ProviderAdapter for GeminiProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Gemini
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        request.service_tier = None;
        request.thinking = None;
        for message in &mut request.messages {
            message.model_id = None;
        }
        hoist_tool_images_to_user_messages(&mut request.messages);
        let caps = request.wire_capabilities;
        request.reasoning_effort = request
            .reasoning_effort
            .and_then(|effort| normalize_gemini_reasoning_effort(caps, effort));
        if caps.omits_sampling_params {
            request.temperature = None;
            request.top_p = None;
        }
    }
}

impl ProviderAdapter for OpenRouterProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::OpenRouter
    }

    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        request.service_tier = None;
        request.thinking = None;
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
            if message.reasoning.is_none() {
                message.reasoning = message.reasoning_content.take();
            } else {
                message.reasoning_content = None;
            }
        }
        apply_openrouter_deferred_tools(request);
    }

    fn patch_responses_request(&self, request_body: &mut Value, _policy: ResponsesRequestPolicy) {
        patch_openrouter_responses_request(request_body);
    }
}

impl ProviderAdapter for CustomProvider {
    fn provider(&self) -> ModelProvider {
        ModelProvider::Custom
    }

    /// Keep the Chat Completions body to the portable OpenAI surface. The
    /// endpoint's actual grammar is unknown, so a strict server must never see
    /// Grok-internal routing (`service_tier`), a per-message model override, or
    /// provider-specific `thinking` / nested `reasoning` extensions.
    fn sanitize_chat_request(&self, request: &mut ChatCompletionRequest) {
        self.apply_shared_chat_cache_policy(request);
        request.service_tier = None;
        request.thinking = None;
        request.reasoning = None;
        request.tool_stream = None;
        request.reasoning_effort = None;
        request.plugins = None;
        for message in &mut request.messages {
            message.model_id = None;
            message.reasoning = None;
            message.extra_content = None;
        }
        hoist_tool_images_to_user_messages(&mut request.messages);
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

fn normalize_openrouter_reasoning_effort(effort: ReasoningEffort) -> ReasoningEffort {
    match effort {
        ReasoningEffort::Ultra => ReasoningEffort::Max,
        other => other,
    }
}

/// OpenAI Chat Completions and Gemini's OpenAI-compatible endpoint only allow
/// text content inside `role: "tool"` messages; sending `{"type": "image_url"}`
/// inside a tool result returns `400 Invalid content part type: image_url`.
///
/// Hoist any `image_url` blocks out of each contiguous run of `role: "tool"`
/// messages into a follow-up `role: "user"` message (merging into an immediately
/// following user turn when present), and flatten each `role: "tool"` message to
/// plain text so consecutive tool replies remain contiguous after `tool_calls`.
fn hoist_tool_images_to_user_messages(messages: &mut Vec<ChatRequestMessage>) {
    let needs_rewrite = messages
        .iter()
        .any(|m| m.role == Role::Tool && matches!(&m.content, MessageContent::Blocks(_)));
    if !needs_rewrite {
        return;
    }

    let original = std::mem::take(messages);
    let mut out = Vec::with_capacity(original.len());
    let mut pending_images: Vec<ChatContentBlock> = Vec::new();

    for mut msg in original {
        if msg.role == Role::Tool {
            if let MessageContent::Blocks(blocks) = msg.content {
                let mut text_parts: Vec<String> = Vec::new();
                let mut extracted_any_image = false;
                for block in blocks {
                    match block {
                        ChatContentBlock::Text { text } => {
                            if !text.is_empty() {
                                text_parts.push(text);
                            }
                        }
                        img @ ChatContentBlock::ImageUrl { .. } => {
                            extracted_any_image = true;
                            pending_images.push(img);
                        }
                        ChatContentBlock::File { file } => {
                            text_parts.push(format!(
                                "[file: {}]",
                                file.filename
                                    .as_deref()
                                    .or(file.file_url.as_deref())
                                    .unwrap_or("attachment")
                            ));
                        }
                    }
                }
                let text = if !text_parts.is_empty() {
                    text_parts.join("\n")
                } else if extracted_any_image {
                    "[Image returned by tool; see following user message]".to_owned()
                } else {
                    String::new()
                };
                msg.content = MessageContent::Text(text);
            }
            out.push(msg);
            continue;
        }

        if !pending_images.is_empty() {
            if msg.role == Role::User {
                let existing = msg.content.blocks();
                let mut merged = Vec::with_capacity(1 + pending_images.len() + existing.len());
                merged.push(ChatContentBlock::Text {
                    text: "[Image returned by tool above]".to_owned(),
                });
                merged.append(&mut pending_images);
                merged.extend(existing);
                msg.content = MessageContent::Blocks(merged);
                out.push(msg);
                continue;
            }
            let mut followup_blocks = Vec::with_capacity(1 + pending_images.len());
            followup_blocks.push(ChatContentBlock::Text {
                text: "[Image returned by tool above]".to_owned(),
            });
            followup_blocks.append(&mut pending_images);
            let mut followup = ChatRequestMessage::user("");
            followup.content = MessageContent::Blocks(followup_blocks);
            out.push(followup);
        }

        out.push(msg);
    }

    if !pending_images.is_empty() {
        let mut followup_blocks = Vec::with_capacity(1 + pending_images.len());
        followup_blocks.push(ChatContentBlock::Text {
            text: "[Image returned by tool above]".to_owned(),
        });
        followup_blocks.append(&mut pending_images);
        let mut followup = ChatRequestMessage::user("");
        followup.content = MessageContent::Blocks(followup_blocks);
        out.push(followup);
    }

    *messages = out;
}

fn map_kimi_effort(effort: ReasoningEffort) -> Option<ReasoningEffort> {
    match effort {
        ReasoningEffort::None => None,
        ReasoningEffort::Minimal | ReasoningEffort::Low => Some(ReasoningEffort::Low),
        ReasoningEffort::Medium | ReasoningEffort::High => Some(ReasoningEffort::High),
        ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra => {
            Some(ReasoningEffort::Max)
        }
    }
}

fn normalize_gemini_reasoning_effort(
    caps: xai_grok_sampling_types::ModelWireCapabilities,
    effort: ReasoningEffort,
) -> Option<ReasoningEffort> {
    match effort {
        // Gemini 3 cannot turn thinking fully off; omit so the model default applies.
        ReasoningEffort::None => None,
        ReasoningEffort::Minimal if caps.rejects_minimal_effort => Some(ReasoningEffort::Low),
        ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra
            if caps.supports_xhigh_effort =>
        {
            Some(ReasoningEffort::Xhigh)
        }
        ReasoningEffort::Xhigh | ReasoningEffort::Max | ReasoningEffort::Ultra => {
            Some(ReasoningEffort::High)
        }
        other => Some(other),
    }
}

fn normalize_fireworks_schema(schema: &mut Value) {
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
    // Keep the match exhaustive so adding a ModelProvider cannot silently use
    // another provider's wire policy. The table test verifies registry parity.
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

fn patch_codex_responses_request(request_body: &mut Value, policy: ResponsesRequestPolicy) {
    patch_codex_agent_message_ids(request_body);
    patch_codex_input_item_ids(request_body);
    patch_codex_instruction_roles(request_body);

    if let Some(permissions) = policy.codex_permissions.as_ref() {
        patch_codex_permissions(request_body, permissions, &policy);
    }

    if policy.use_responses_lite {
        patch_codex_responses_lite(request_body);
    }

    // Codex sandboxes `web_search` unless the request opts into live access.
    // async-openai's native tool serializes the bare `{"type":"web_search"}`
    // shape, so grant live sources here — the fork's long-standing Codex
    // dialect behavior — while leaving any explicit override untouched.
    if let Some(tools) = request_body.get_mut("tools").and_then(Value::as_array_mut) {
        for tool in tools.iter_mut() {
            if tool.get("type").and_then(Value::as_str) == Some("web_search")
                && let Some(object) = tool.as_object_mut()
                && !object.contains_key("external_web_access")
            {
                object.insert("external_web_access".into(), true.into());
            }
        }
    }

    match policy
        .reasoning_summary
        .and_then(|summary| summary.wire_value())
    {
        Some(summary) => {
            ensure_reasoning_object(request_body);
            request_body["reasoning"]["summary"] = Value::String(summary.to_owned());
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

    if matches!(
        policy.local_effort,
        Some(ReasoningEffort::Max | ReasoningEffort::Ultra)
    ) {
        ensure_reasoning_object(request_body);
        let effort = if policy.local_effort == Some(ReasoningEffort::Ultra) {
            policy.ultra_effort.unwrap_or(ReasoningEffort::Max)
        } else {
            ReasoningEffort::Max
        };
        request_body["reasoning"]["effort"] = Value::String(effort.as_str().to_owned());
    }

    if let Some(verbosity @ ("low" | "medium" | "high")) = policy.verbosity.as_deref() {
        if request_body.get("text").is_none_or(Value::is_null) {
            request_body["text"] = serde_json::json!({});
        }
        if let Some(text) = request_body.get_mut("text").and_then(Value::as_object_mut) {
            text.entry("verbosity")
                .or_insert_with(|| Value::String(verbosity.to_owned()));
        }
    }

    if let Some(tier) = policy
        .service_tier
        .as_deref()
        .and_then(xai_grok_sampling_types::service_tier_wire_value)
    {
        request_body["service_tier"] = Value::String(tier.to_owned());
    }
    if let Some(options) = policy.prompt_cache_options.filter(|value| !value.is_null()) {
        request_body["prompt_cache_options"] = options;
    }

    if !policy.multi_agent_v2 {
        patch_codex_persistent_mode(request_body, policy.persistent_instructions.as_deref());
        return;
    }
    let mode_text = if policy.local_effort == Some(ReasoningEffort::Ultra)
        && policy.persistent_instructions.is_none()
    {
        PROACTIVE_MULTI_AGENT_MODE_TEXT
    } else {
        EXPLICIT_REQUEST_ONLY_MULTI_AGENT_MODE_TEXT
    };
    let rendered = format!("{MULTI_AGENT_MODE_OPEN_TAG}{mode_text}{MULTI_AGENT_MODE_CLOSE_TAG}");
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };

    input.retain(|item| !is_multi_agent_mode_item(item));
    let mode_item = serde_json::json!({
        "type": "message",
        "role": "developer",
        "content": [{ "type": "input_text", "text": rendered }],
    });
    let insert_at = input
        .last()
        .filter(|item| item.get("role").and_then(Value::as_str) == Some("user"))
        .map_or(input.len(), |_| input.len() - 1);
    input.insert(insert_at, mode_item);
    patch_codex_persistent_mode(request_body, policy.persistent_instructions.as_deref());
}

fn patch_codex_persistent_mode(body: &mut Value, instructions: Option<&str>) {
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        input.retain(|item| {
            if item.get("role").and_then(Value::as_str) != Some("developer") {
                return true;
            }
            let owned = |text: &str| {
                text.starts_with("<persistent_mode>\n") && text.ends_with("\n</persistent_mode>")
            };
            match item.get("content") {
                Some(Value::String(text)) => !owned(text),
                Some(Value::Array(parts)) if parts.len() == 1 => !parts[0]
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(owned),
                _ => true,
            }
        });
    }
    let Some(instructions) = instructions.filter(|text| !text.trim().is_empty()) else {
        return;
    };
    // codex-rs 0.153.1 maps the local persistent effort to `disabled`.
    ensure_reasoning_object(body);
    body["reasoning"]["effort"] = "disabled".into();
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        let insert_at = input
            .last()
            .filter(|item| item["role"] == "user")
            .map_or(input.len(), |_| input.len() - 1);
        input.insert(insert_at, serde_json::json!({
            "type": "message", "role": "developer",
            "content": [{"type": "input_text", "text": format!("<persistent_mode>\n{instructions}\n</persistent_mode>")}]
        }));
    }
}

#[cfg(test)]
mod codex_catalog_1531_tests {
    use super::*;

    #[test]
    fn ultra_uses_catalog_effort_but_max_does_not() {
        for (local, expected) in [
            (ReasoningEffort::Ultra, "xhigh"),
            (ReasoningEffort::Max, "max"),
        ] {
            let mut body = serde_json::json!({"input":[{"role":"user","content":"work"}],"text":{"format":{"type":"text"}}});
            patch_codex_responses_request(
                &mut body,
                ResponsesRequestPolicy {
                    local_effort: Some(local),
                    ultra_effort: Some(ReasoningEffort::Xhigh),
                    multi_agent_v2: true,
                    verbosity: Some("low".into()),
                    ..Default::default()
                },
            );
            assert_eq!(body["reasoning"]["effort"], expected);
            assert_eq!(body["text"]["verbosity"], "low");
            assert_eq!(body["text"]["format"]["type"], "text");
            assert_eq!(
                body["input"][0]["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains(PROACTIVE_MULTI_AGENT_MODE_TEXT),
                local == ReasoningEffort::Ultra
            );
        }
    }

    #[test]
    fn persistent_mode_is_request_local_and_provider_scoped() {
        let original = serde_json::json!({"input":[{"role":"user","content":"work"}],"reasoning":{"effort":"medium"}});
        let mut codex = original.clone();
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut codex,
            ResponsesRequestPolicy {
                persistent_instructions: Some("Continue the authorized task.".into()),
                ..Default::default()
            },
        );
        assert_eq!(codex["reasoning"]["effort"], "disabled");
        assert_eq!(codex["input"].as_array().unwrap().len(), 2);
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut codex,
            ResponsesRequestPolicy {
                persistent_instructions: Some("Updated instructions.".into()),
                ..Default::default()
            },
        );
        assert_eq!(codex["input"].as_array().unwrap().len(), 2);
        assert!(!codex.to_string().contains("Continue the authorized task."));
        for provider in [ModelProvider::Xai, ModelProvider::Custom] {
            let mut body = original.clone();
            provider_adapter(provider).patch_responses_request(
                &mut body,
                ResponsesRequestPolicy {
                    persistent_instructions: Some("must not leak".into()),
                    ..Default::default()
                },
            );
            assert!(!body.to_string().contains("must not leak"));
        }
        let mut disabled = original.clone();
        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut disabled, Default::default());
        assert!(!disabled.to_string().contains("persistent_mode"));
    }
}

fn patch_codex_agent_message_ids(request_body: &mut Value) {
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    for item in input {
        // Older native mailboxes persisted local UUIDs as Responses item IDs.
        // Repair only that shape so resume works without changing opaque history.
        if item.get("type").and_then(Value::as_str) == Some("agent_message")
            && let Some(id) = item.get("id").and_then(Value::as_str)
            && let Ok(id) = uuid::Uuid::parse_str(id)
        {
            item["id"] = Value::String(format!("amsg_{id}"));
        }
    }
}

fn patch_codex_input_item_ids(request_body: &mut Value) {
    const MAX_ID_LEN: usize = 64;
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    for item in input {
        let Some(id) = item.get("id").and_then(Value::as_str) else {
            continue;
        };
        let valid = !id.is_empty()
            && id.len() <= MAX_ID_LEN
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        if valid {
            continue;
        }
        item["id"] = Value::String(format!("cid_{}", uuid::Uuid::new_v4()));
    }
}

fn patch_codex_responses_lite(request_body: &mut Value) {
    let Some(body) = request_body.as_object_mut() else {
        return;
    };
    let already_prepared = !body.contains_key("tools")
        && !body.contains_key("instructions")
        && body
            .get("input")
            .and_then(Value::as_array)
            .and_then(|input| input.first())
            .and_then(|item| item.get("type"))
            .and_then(Value::as_str)
            == Some("additional_tools");
    let tools = body
        .remove("tools")
        .and_then(|tools| tools.as_array().cloned())
        .unwrap_or_default();
    let instructions = body.remove("instructions");
    body.insert("parallel_tool_calls".into(), Value::Bool(false));
    let input = body
        .entry("input")
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Value::String(text) = input {
        *input = serde_json::json!([{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": std::mem::take(text)}],
        }]);
    }
    let Some(input) = input.as_array_mut() else {
        return;
    };
    for item in input.iter_mut() {
        let item_type = item.get("type").and_then(Value::as_str);
        let content_key = match item_type {
            Some("function_call" | "custom_tool_call") => {
                if let Some(item) = item.as_object_mut() {
                    item.entry("namespace")
                        .or_insert_with(|| Value::String("functions".into()));
                }
                continue;
            }
            Some("function_call_output" | "custom_tool_call_output") => "output",
            Some("message") | None => "content",
            _ => continue,
        };
        if let Some(content) = item.get_mut(content_key).and_then(Value::as_array_mut) {
            for part in content {
                if part.get("type").and_then(Value::as_str) == Some("input_image")
                    && let Some(part) = part.as_object_mut()
                {
                    part.remove("detail");
                }
            }
        }
    }
    let mut prefix = vec![serde_json::json!({
        "type": "additional_tools",
        "role": "developer",
        "tools": responses_lite_tools(tools),
    })];
    if let Some(instructions) = instructions.and_then(|value| value.as_str().map(str::to_owned))
        && !instructions.is_empty()
    {
        prefix.push(serde_json::json!({
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": instructions}],
            "internal_chat_message_metadata_passthrough": {
                "content_item_kinds": ["model.base_instructions"],
            },
        }));
    }
    if !already_prepared {
        input.splice(0..0, prefix);
    }
    ensure_reasoning_object(request_body);
    request_body["reasoning"]["context"] = Value::String("all_turns".into());
}

fn responses_lite_tools(tools: Vec<Value>) -> Vec<Value> {
    let mut functions = Vec::new();
    let mut namespaces = Vec::new();
    let mut functions_index = None;
    let mut description = Value::String(String::new());
    for mut tool in tools {
        match tool.get("type").and_then(Value::as_str) {
            Some("function" | "custom") => functions.push(tool),
            Some("namespace") if tool.get("name").and_then(Value::as_str) == Some("functions") => {
                if let Some(value) = tool.get("description")
                    && value.as_str().is_some_and(|text| !text.trim().is_empty())
                {
                    description = value.clone();
                }
                if let Some(tools) = tool.get_mut("tools").and_then(Value::as_array_mut) {
                    functions.append(tools);
                }
            }
            Some("namespace") => {
                namespaces.push(tool);
                continue;
            }
            _ => continue,
        }
        functions_index.get_or_insert(namespaces.len());
    }
    if let Some(index) = functions_index
        && !functions.is_empty()
    {
        namespaces.insert(
            index,
            serde_json::json!({
                "type": "namespace",
                "name": "functions",
                "description": description,
                "tools": functions,
            }),
        );
    }
    namespaces
}

fn patch_codex_permissions(
    request_body: &mut Value,
    permissions: &CodexPermissions,
    policy: &ResponsesRequestPolicy,
) {
    let mut metadata = serde_json::json!({
        "sandbox": permissions.sandbox,
        "sandbox_mode": permissions.sandbox_mode,
        "auto_review_enabled": permissions.auto_review_enabled,
    });
    if let Some(session_id) = policy.session_id.as_ref() {
        metadata["session_id"] = Value::String(session_id.clone());
        metadata["thread_id"] = Value::String(session_id.clone());
    }
    if let Some(turn_id) = policy.turn_id.as_ref() {
        metadata["turn_id"] = Value::String(turn_id.clone());
    }
    if let Some(profile) = permissions.sandbox_profile.as_ref() {
        metadata["open_grok_sandbox_profile"] = Value::String(profile.clone());
    }
    let client_metadata = request_body
        .as_object_mut()
        .expect("Responses request must be an object")
        .entry("client_metadata")
        .or_insert_with(|| serde_json::json!({}));
    if let Some(client_metadata) = client_metadata.as_object_mut() {
        client_metadata.insert(
            X_CODEX_TURN_METADATA_HEADER.to_owned(),
            Value::String(metadata.to_string()),
        );
    }

    let network = if permissions.network_access {
        "enabled"
    } else {
        "restricted"
    };
    let sandbox = match permissions.sandbox_mode.as_str() {
        "read-only" => {
            "The filesystem sandbox permits reading files; workspace files cannot be modified."
        }
        "workspace-write" => {
            "The filesystem sandbox permits reading files and writing only within its allowed roots."
        }
        _ => {
            "No filesystem sandbox is active; commands have unrestricted filesystem access subject to local permission rules."
        }
    };
    let approval = match permissions.approval_policy {
        CodexApprovalPolicy::Never => {
            "Approval policy is `never`: Open Grok automatically permits tool executions unless a hard deny rule or plan-mode restriction applies. Do not claim that approval is required."
        }
        CodexApprovalPolicy::OnRequest if permissions.auto_review_enabled => {
            "Approval policy is `on-request` and `approvals_reviewer` is `auto_review`: Open Grok's permission classifier reviews tool actions automatically; hard deny rules and the actual sandbox remain enforced."
        }
        CodexApprovalPolicy::OnRequest => {
            "Approval policy is `on-request`: Open Grok requests user approval when its local permission policy requires it. Permission prompts are managed by the tool runtime."
        }
    };
    let roots = if permissions.writable_roots.is_empty() {
        String::new()
    } else {
        format!(
            "\nThe writable roots are {}.",
            permissions
                .writable_roots
                .iter()
                .map(|root| format!("`{root}`"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let rendered = format!(
        "<permissions instructions>\nFilesystem sandboxing: `sandbox_mode` is `{}`. {sandbox} Network access is {network}.\n{approval}{roots}\n</permissions instructions>",
        permissions.sandbox_mode,
    );
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    input.retain(|item| {
        !(item.get("role").and_then(Value::as_str) == Some("developer")
            && responses_message_text(item)
                .is_some_and(|text| text.contains("<permissions instructions>")))
    });
    let insert_at = input
        .iter()
        .position(|item| item.get("role").and_then(Value::as_str) == Some("user"))
        .unwrap_or(input.len());
    input.insert(
        insert_at,
        serde_json::json!({
            "type": "message",
            "role": "developer",
            "content": [{ "type": "input_text", "text": rendered }],
        }),
    );
}

fn patch_deepseek_responses_request(request_body: &mut Value, policy: ResponsesRequestPolicy) {
    let Some(body) = request_body.as_object_mut() else {
        return;
    };

    // DeepSeek's Responses endpoint is stateless. These OpenAI fields are
    // unsupported (and silently ignored), so omit them rather than implying
    // continuity, storage, or provider-side cache controls that do not exist.
    for field in [
        "background",
        "conversation",
        "context_management",
        "include",
        "metadata",
        "previous_response_id",
        "prompt",
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "service_tier",
        "store",
        "stream_options",
        "truncation",
    ] {
        body.remove(field);
    }

    // DeepSeek accepts `reasoning.summary` for compatibility but does not
    // generate one. Its documented Responses effort set is
    // none/low/high/max, so normalize Open Grok's broader menu explicitly.
    let effort = policy.local_effort.map(|effort| match effort {
        ReasoningEffort::None => "none",
        ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
        ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::Xhigh => "high",
        ReasoningEffort::Max | ReasoningEffort::Ultra => "max",
    });
    if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
        reasoning.remove("summary");
        if let Some(effort) = effort {
            reasoning.insert("effort".to_owned(), Value::String(effort.to_owned()));
        }
    } else if let Some(effort) = effort {
        body.insert(
            "reasoning".to_owned(),
            serde_json::json!({ "effort": effort }),
        );
    }
    if body
        .get("reasoning")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
    {
        body.remove("reasoning");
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

/// OpenRouter Responses is OpenAI-shaped but **not** Custom BYO: keep
/// `prompt_cache_key`, pin `store: false`, and drop continuity fields.
fn patch_openrouter_responses_request(request_body: &mut Value) {
    if let Some(body) = request_body.as_object_mut() {
        body.insert("store".to_owned(), Value::Bool(false));
        for field in ["previous_response_id", "background", "conversation"] {
            body.remove(field);
        }
    }
    apply_openrouter_deferred_tools_json(request_body);
}

fn apply_openrouter_deferred_tools(request: &mut ChatCompletionRequest) {
    let has_tool_search = request
        .extra_tool_entries
        .iter()
        .any(|entry| entry.get("type").and_then(Value::as_str) == Some("openrouter:tool_search"));
    if !has_tool_search {
        return;
    }
    let Some(tools) = request.tools.as_mut() else {
        return;
    };
    if tools.len() <= 8 {
        return;
    }
    for tool in tools.iter_mut() {
        if openrouter_keeps_tool_loaded(&tool.function.name) {
            tool.function.defer_loading = None;
        } else {
            tool.function.defer_loading = Some(true);
        }
    }
}

fn openrouter_keeps_tool_loaded(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "bash"
            | "grep"
            | "read"
            | "read_file"
            | "edit"
            | "search_replace"
            | "glob"
            | "list_dir"
            | "exec"
            | "wait"
    ) || lower.contains("tool_search")
        || lower.ends_with("_search")
}

fn apply_openrouter_deferred_tools_json(request_body: &mut Value) {
    let Some(tools) = request_body.get_mut("tools").and_then(Value::as_array_mut) else {
        return;
    };
    let has_tool_search = tools
        .iter()
        .any(|tool| tool.get("type").and_then(Value::as_str) == Some("openrouter:tool_search"));
    if !has_tool_search {
        return;
    }
    let function_count = tools
        .iter()
        .filter(|tool| {
            matches!(
                tool.get("type").and_then(Value::as_str),
                Some("function") | None
            )
        })
        .count();
    if function_count <= 8 {
        return;
    }
    for tool in tools.iter_mut() {
        let ty = tool
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if ty == "openrouter:tool_search" {
            continue;
        }
        let name = tool
            .get("name")
            .and_then(Value::as_str)
            .or_else(|| {
                tool.get("function")
                    .and_then(Value::as_object)
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
            })
            .unwrap_or("")
            .to_owned();
        if openrouter_keeps_tool_loaded(&name) {
            if let Some(object) = tool.as_object_mut() {
                object.remove("defer_loading");
                if let Some(function) = object.get_mut("function").and_then(Value::as_object_mut) {
                    function.remove("defer_loading");
                }
            }
            continue;
        }
        if let Some(object) = tool.as_object_mut() {
            if let Some(function) = object.get_mut("function").and_then(Value::as_object_mut) {
                function.insert("defer_loading".to_owned(), Value::Bool(true));
            } else if ty == "function" || object.get("name").is_some() {
                object.insert("defer_loading".to_owned(), Value::Bool(true));
            }
        }
    }
}

/// Shape a Responses request for a user-supplied endpoint that speaks the
/// vanilla OpenAI Responses protocol.
///
/// The endpoint is third-party infrastructure whose exact support is unknown,
/// so the body keeps only the portable stateless surface: Open Grok replays the
/// full input every turn, `store: false` stays (the fork's zero-data-retention
/// default), and encrypted reasoning round-trips through the `include` the
/// shared builder already sets. Everything that would imply provider-side
/// continuity, account routing, hosted prompt templates, background execution,
/// or a session-derived cache key is removed rather than silently ignored — a
/// BYO address must never receive first-party routing metadata or a session id.
fn patch_openai_responses_request(request_body: &mut Value, policy: ResponsesRequestPolicy) {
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
        "plugins",
        "prompt_cache_options",
    ] {
        body.remove(field);
    }
    // `store: false` deliberately survives: it is the fork's
    // zero-data-retention default, and dropping it would let a vanilla OpenAI
    // endpoint persist the conversation server-side.

    if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
        // `summary` is a Codex-side preference, and `service_tier`-style
        // routing has no meaning on a BYO endpoint.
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
    if let Some(include) = body.get_mut("include").and_then(Value::as_array_mut) {
        include.retain(|item| item.as_str() != Some("reasoning.encrypted_content"));
        if include.is_empty() {
            body.remove("include");
        }
    }
    // Defense-in-depth (INV-PROV-02): a third-party/Custom endpoint must never
    // receive opaque encrypted reasoning blobs from xAI/Codex/foreign providers.
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        for item in input.iter_mut() {
            if item.get("type").and_then(Value::as_str) == Some("reasoning")
                && let Some(obj) = item.as_object_mut()
            {
                obj.remove("encrypted_content");
            }
        }
    }
}

/// Meta's documented Responses effort set is low/medium/high/xhigh/max.
/// `ReasoningEffort::to_responses_api` collapses Max/Ultra onto Xhigh, so
/// restore the advertised wire token from `local_effort` after serialize.
fn meta_responses_effort(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::None | ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::Xhigh => "xhigh",
        ReasoningEffort::Max | ReasoningEffort::Ultra => "max",
    }
}

fn patch_meta_responses_request(request_body: &mut Value, policy: ResponsesRequestPolicy) {
    let Some(body) = request_body.as_object_mut() else {
        return;
    };
    // Meta's default `store` is true. Pin false for ZDR and keep encrypted
    // CoT in `include` plus the prompt-cache body key.
    body.insert("store".to_owned(), Value::Bool(false));
    body.remove("prompt_cache_retention");
    match body.get_mut("include") {
        Some(Value::Array(include)) => {
            if !include
                .iter()
                .any(|item| item.as_str() == Some("reasoning.encrypted_content"))
            {
                include.push(Value::String("reasoning.encrypted_content".to_owned()));
            }
        }
        _ => {
            body.insert(
                "include".to_owned(),
                serde_json::json!(["reasoning.encrypted_content"]),
            );
        }
    }
    if let Some(effort) = policy.local_effort {
        let wire = meta_responses_effort(effort);
        match body.get_mut("reasoning").and_then(Value::as_object_mut) {
            Some(reasoning) => {
                reasoning.insert("effort".to_owned(), Value::String(wire.to_owned()));
            }
            None => {
                body.insert(
                    "reasoning".to_owned(),
                    serde_json::json!({ "effort": wire }),
                );
            }
        }
    }
}

fn remove_x_grok_headers(headers: &mut HeaderMap) {
    let private_headers = headers
        .keys()
        .filter(|name| name.as_str().starts_with("x-grok-"))
        .cloned()
        .collect::<Vec<_>>();
    for name in private_headers {
        headers.remove(name);
    }
}

fn insert_optional_header(headers: &mut HeaderMap, name: &'static str, value: Option<&str>) {
    let Some(value) = value else {
        return;
    };
    if let Ok(value) = HeaderValue::from_str(value) {
        headers.insert(HeaderName::from_static(name), value);
    }
}

fn ensure_reasoning_object(request_body: &mut Value) {
    if !request_body.get("reasoning").is_some_and(Value::is_object) {
        request_body["reasoning"] = serde_json::json!({});
    }
}

fn patch_codex_instruction_roles(request_body: &mut Value) {
    let Some(input) = request_body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };

    let mut leading_instructions = Vec::new();
    let mut in_leading_prefix = true;
    let mut projected = Vec::with_capacity(input.len());
    for mut item in std::mem::take(input) {
        let is_system = item.get("role").and_then(Value::as_str) == Some("system");
        if !is_system {
            in_leading_prefix = false;
            projected.push(item);
            continue;
        }

        if in_leading_prefix
            && let Some(text) = responses_message_text(&item).filter(|text| !text.trim().is_empty())
        {
            leading_instructions.push(text);
            continue;
        }
        item["role"] = Value::String("developer".to_owned());
        projected.push(item);
    }
    *input = projected;

    if leading_instructions.is_empty() {
        return;
    }
    let leading = leading_instructions.join("\n\n");
    let instructions = request_body
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map_or(leading, str::to_owned);
    request_body["instructions"] = Value::String(instructions);
}

fn responses_message_text(item: &Value) -> Option<String> {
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

fn is_multi_agent_mode_item(item: &Value) -> bool {
    if item.get("role").and_then(Value::as_str) != Some("developer") {
        return false;
    }
    match item.get("content") {
        Some(Value::String(text)) => text.contains(MULTI_AGENT_MODE_OPEN_TAG),
        Some(Value::Array(content)) => content.iter().any(|part| {
            part.get("text")
                .and_then(Value::as_str)
                .is_some_and(|text| text.contains(MULTI_AGENT_MODE_OPEN_TAG))
        }),
        _ => false,
    }
}

fn response_metadata_header_value(value: &Value) -> Option<String> {
    match value {
        Value::String(value) => Some(value.clone()),
        Value::Array(values) => values.first().and_then(response_metadata_header_value),
        _ => None,
    }
}

fn is_unknown_top_level_response_event(error: &SamplingError, data: &str) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responses_lite_moves_tools_and_instructions_into_the_input_prefix() {
        let mut request = base_request();
        request["tools"] = serde_json::json!([
            {"type": "function", "name": "lookup", "parameters": {"type": "object"}},
            {"type": "custom", "name": "exec", "format": {"type": "text"}},
            {"type": "web_search"},
            {"type": "image_generation"},
        ]);
        request["parallel_tool_calls"] = Value::Bool(true);
        let policy = ResponsesRequestPolicy {
            use_responses_lite: true,
            reasoning_summary: Some(ReasoningSummary::Detailed),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut request, policy.clone());
        assert!(request.get("instructions").is_none());
        assert!(request.get("tools").is_none());
        assert_eq!(request["parallel_tool_calls"], false);
        assert_eq!(request["reasoning"]["context"], "all_turns");
        assert_eq!(request["reasoning"]["summary"], "detailed");
        assert_eq!(request["input"][0]["type"], "additional_tools");
        assert_eq!(request["input"][0]["role"], "developer");
        let tools = &request["input"][0]["tools"];
        assert_eq!(tools.as_array().unwrap().len(), 1);
        assert_eq!(tools[0]["type"], "namespace");
        assert_eq!(tools[0]["name"], "functions");
        assert_eq!(tools[0]["tools"].as_array().unwrap().len(), 2);
        assert_eq!(request["input"][1]["role"], "developer");
        assert_eq!(request["input"][1]["content"][0]["text"], "base prompt");
        assert_eq!(
            request["input"][1]["internal_chat_message_metadata_passthrough"]["content_item_kinds"],
            serde_json::json!(["model.base_instructions"])
        );
        assert_eq!(request["input"][2]["role"], "user");
        let prepared = request.clone();
        provider_adapter(ModelProvider::Codex).patch_responses_request(&mut request, policy);
        assert_eq!(request, prepared);
    }

    #[test]
    fn responses_lite_preserves_namespaces_and_removes_only_image_detail_fields() {
        let mut request = serde_json::json!({
            "tools": [
                {"type": "namespace", "name": "remote", "tools": []},
                {"type": "function", "name": "lookup"},
                {"type": "namespace", "name": "functions", "description": "Local tools", "tools": [{"type": "custom", "name": "exec"}]},
            ],
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "original"},
                    {"type": "input_text", "text": "Describe this", "detail": "preserve"},
                ]},
                {"type": "function_call_output", "call_id": "lookup-call", "output": [{"type": "input_image", "image_url": "image", "detail": "high"}]},
                {"type": "custom_tool_call_output", "call_id": "exec-call", "output": [{"type": "input_image", "image_url": "image", "detail": "low"}]},
                {"type": "reasoning", "encrypted_content": "opaque"},
                {"type": "function_call", "name": "lookup", "call_id": "lookup-call", "arguments": "{}"},
                {"type": "custom_tool_call", "name": "exec", "call_id": "exec-call", "input": "text(1)"},
            ],
        });
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                use_responses_lite: true,
                ..Default::default()
            },
        );
        assert_eq!(request["input"][0]["tools"][0]["name"], "remote");
        assert_eq!(
            request["input"][0]["tools"][1]["description"],
            "Local tools"
        );
        assert_eq!(
            request["input"][0]["tools"][1]["tools"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert!(request["input"][1]["content"][0].get("detail").is_none());
        assert_eq!(request["input"][1]["content"][1]["detail"], "preserve");
        assert!(request["input"][2]["output"][0].get("detail").is_none());
        assert!(request["input"][3]["output"][0].get("detail").is_none());
        assert_eq!(request["input"][4]["encrypted_content"], "opaque");
        assert_eq!(request["input"][5]["namespace"], "functions");
        assert_eq!(request["input"][6]["namespace"], "functions");
    }

    #[test]
    fn responses_lite_body_and_headers_require_codex_model_opt_in() {
        for (provider, enabled) in [
            (ModelProvider::Codex, false),
            (ModelProvider::Codex, true),
            (ModelProvider::Xai, true),
            (ModelProvider::DeepSeek, true),
            (ModelProvider::Meta, true),
        ] {
            let opted_in = provider == ModelProvider::Codex && enabled;
            let mut request = base_request();
            request["tools"] = serde_json::json!([{"type": "function", "name": "lookup"}]);
            provider_adapter(provider).patch_responses_request(
                &mut request,
                ResponsesRequestPolicy {
                    use_responses_lite: enabled,
                    ..Default::default()
                },
            );
            assert_eq!(request["input"][0]["type"] == "additional_tools", opted_in);
            assert_eq!(request.get("tools").is_none(), opted_in);
            assert_eq!(request["reasoning"]["context"] == "all_turns", opted_in);
            let mut headers = HeaderMap::new();
            headers.insert(RESPONSES_LITE_HEADER, HeaderValue::from_static("forged"));
            provider_adapter(provider).apply_responses_lite_header(&mut headers, enabled);
            assert_eq!(headers.contains_key(RESPONSES_LITE_HEADER), opted_in);
            if opted_in {
                assert_eq!(headers[RESPONSES_LITE_HEADER], "true");
            }
        }
    }

    #[test]
    fn codex_repairs_legacy_agent_message_ids_without_changing_opaque_history() {
        let legacy_id = "00000000-0000-7000-8000-000000000001";
        let legacy_message = serde_json::json!({
            "type": "agent_message", "id": legacy_id,
            "author": "/root", "recipient": "/root/worker",
            "content": [{"type": "encrypted_content", "encrypted_content": "opaque-test-content"}],
            "internal_chat_message_metadata_passthrough": {"test_marker": "retained"},
        });
        let mut repaired_message = legacy_message.clone();
        repaired_message["id"] = format!("amsg_{legacy_id}").into();
        let mut public_message = legacy_message.clone();
        public_message["content"] =
            serde_json::json!([{"type": "input_text", "text": "  task text\n"}]);
        let mut repaired_public_message = public_message.clone();
        repaired_public_message["id"] = repaired_message["id"].clone();
        let mut idless_message = legacy_message.clone();
        idless_message.as_object_mut().unwrap().remove("id");
        let mut opaque_id_message = legacy_message.clone();
        opaque_id_message["id"] = "amsg_provider-owned-id".into();
        let mut unknown_id_message = legacy_message.clone();
        unknown_id_message["id"] = "unknown-provider-id".into();
        let other_item = serde_json::json!({
            "type": "compaction", "id": legacy_id, "encrypted_content": "opaque-test-summary",
        });
        let input = serde_json::json!([
            legacy_message,
            public_message,
            repaired_message,
            idless_message,
            opaque_id_message,
            unknown_id_message,
            other_item,
        ]);

        for provider in [ModelProvider::Codex, ModelProvider::Xai] {
            for use_responses_lite in [false, true] {
                let mut request = serde_json::json!({"input": input});
                let policy = ResponsesRequestPolicy {
                    use_responses_lite,
                    ..Default::default()
                };
                provider_adapter(provider).patch_responses_request(&mut request, policy.clone());
                let offset = usize::from(provider == ModelProvider::Codex && use_responses_lite);
                let mut expected = input.as_array().unwrap().clone();
                if provider == ModelProvider::Codex {
                    expected[0] = repaired_message.clone();
                    expected[1] = repaired_public_message.clone();
                }
                assert_eq!(&request["input"].as_array().unwrap()[offset..], expected);
                let prepared = request.clone();
                provider_adapter(provider).patch_responses_request(&mut request, policy);
                assert_eq!(
                    request, prepared,
                    "retry preparation must preserve stable IDs"
                );
            }
        }
    }

    #[test]
    fn codex_repairs_empty_and_oversized_input_item_ids() {
        let long = "x".repeat(85);
        let valid_max = "y".repeat(64);
        let too_long = "z".repeat(65);
        let input = serde_json::json!([
            {"type": "reasoning", "id": "", "summary": [{"type": "summary_text", "text": "s"}]},
            {"type": "reasoning", "id": long, "summary": [{"type": "summary_text", "text": "s"}]},
            {"type": "reasoning", "id": "has space!", "summary": [{"type": "summary_text", "text": "s"}]},
            {"type": "reasoning", "id": valid_max, "summary": [{"type": "summary_text", "text": "s"}]},
            {"type": "reasoning", "id": too_long, "summary": [{"type": "summary_text", "text": "s"}]},
            {"type": "agent_message", "id": "amsg_00000000-0000-7000-8000-000000000001",
             "author": "/root", "recipient": "/root/worker",
             "content": [{"type": "encrypted_content", "encrypted_content": "opaque"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        ]);
        let mut request = serde_json::json!({"input": input});
        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut request, Default::default());
        let patched = request["input"].as_array().unwrap();
        for idx in 0..3 {
            let id = patched[idx]["id"].as_str().unwrap();
            assert!(
                id.starts_with("cid_"),
                "idx {idx} missing cid_ prefix: {id:?}"
            );
            assert!(
                !id.is_empty() && id.len() <= 64,
                "idx {idx} got invalid id {id:?}"
            );
            assert!(
                id.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            );
        }
        assert_eq!(patched[3]["id"], valid_max, "64-char valid id must be kept");
        assert!(
            patched[4]["id"].as_str().unwrap().starts_with("cid_"),
            "65-char id must be repaired"
        );
        assert_eq!(
            patched[5]["id"],
            "amsg_00000000-0000-7000-8000-000000000001"
        );
        assert!(patched[6].get("id").is_none());
        let prepared = request.clone();
        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut request, Default::default());
        assert_eq!(
            request, prepared,
            "retry preparation must preserve stable IDs"
        );
    }

    #[test]
    fn native_agent_and_freeform_patch_wire_survive_responses_lite() {
        let agent_message = serde_json::json!({
            "type":"agent_message","id":"amsg_test","author":"/root","recipient":"/root/worker",
            "content":[{"type":"encrypted_content","encrypted_content":"opaque-test-content"}],
        });
        let function_call = serde_json::json!({
            "type":"function_call","name":"send_message","namespace":"collaboration","call_id":"message-call",
            "arguments":"{\"message\":\"opaque-test-content\"}","encrypted_function_args":["message"],
        });
        let mut request = serde_json::json!({
            "tools":[
                {"type":"namespace","name":"collaboration","tools":[{"type":"function","name":"send_message"}]},
                {"type":"custom","name":"apply_patch","format":{"type":"grammar","syntax":"lark","definition":"start: /patch/"}},
            ],
            "input":[agent_message.clone(), function_call.clone(),
                {"type":"custom_tool_call","name":"apply_patch","call_id":"patch-call","input":"raw patch"},
                {"type":"custom_tool_call_output","call_id":"patch-call","output":"success"}],
        });
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                use_responses_lite: true,
                ..Default::default()
            },
        );
        assert_eq!(request["input"][1], agent_message);
        assert_eq!(request["input"][2], function_call);
        assert_eq!(request["input"][3]["namespace"], "functions");
        assert_eq!(request["input"][4]["type"], "custom_tool_call_output");
        assert_eq!(
            request["input"][0]["tools"][1]["tools"][0]["name"],
            "apply_patch"
        );
        assert_eq!(
            request["input"][0]["tools"][1]["tools"][0]["format"]["syntax"],
            "lark"
        );
    }

    #[test]
    fn responses_lite_normalizes_string_input_without_losing_instructions() {
        let mut request =
            serde_json::json!({"input": "Hello", "instructions": "Base instructions"});
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                use_responses_lite: true,
                ..Default::default()
            },
        );
        assert_eq!(request["input"][0]["type"], "additional_tools");
        assert_eq!(
            request["input"][1]["content"][0]["text"],
            "Base instructions"
        );
        assert_eq!(request["input"][2]["content"][0]["text"], "Hello");
    }

    fn base_request() -> Value {
        serde_json::json!({
            "input": [
                {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "base prompt"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}
            ],
            "reasoning": {"effort": "xhigh", "summary": "concise"}
        })
    }

    fn sandboxed_permissions(auto_review_enabled: bool) -> CodexPermissions {
        CodexPermissions {
            sandbox: "seatbelt".to_owned(),
            sandbox_mode: "workspace-write".to_owned(),
            sandbox_profile: Some("workspace".to_owned()),
            network_access: true,
            writable_roots: vec!["/tmp/project".to_owned()],
            approval_policy: CodexApprovalPolicy::OnRequest,
            auto_review_enabled,
        }
    }

    #[test]
    fn codex_permissions_report_applied_sandbox_and_auto_review() {
        let mut request = base_request();
        let policy = ResponsesRequestPolicy {
            codex_permissions: Some(sandboxed_permissions(true)),
            session_id: Some("session-123".to_owned()),
            turn_id: Some("7".to_owned()),
            ..Default::default()
        };
        provider_adapter(ModelProvider::Codex)
            .patch_responses_request(&mut request, policy.clone());
        provider_adapter(ModelProvider::Codex).patch_responses_request(&mut request, policy);

        let metadata: Value = serde_json::from_str(
            request["client_metadata"][X_CODEX_TURN_METADATA_HEADER]
                .as_str()
                .expect("Codex metadata must be JSON-encoded"),
        )
        .unwrap();
        assert_eq!(metadata["sandbox"], "seatbelt");
        assert_eq!(metadata["sandbox_mode"], "workspace-write");
        assert_eq!(metadata["auto_review_enabled"], true);
        assert_eq!(metadata["session_id"], "session-123");
        assert_eq!(metadata["turn_id"], "7");
        let permission_items = request["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| {
                item["role"] == "developer"
                    && responses_message_text(item)
                        .is_some_and(|text| text.contains("<permissions instructions>"))
            })
            .collect::<Vec<_>>();
        assert_eq!(permission_items.len(), 1);
        let text = responses_message_text(permission_items[0]).unwrap();
        assert!(text.contains("`workspace-write`"));
        assert!(text.contains("`auto_review`"));
        assert!(text.contains("`/tmp/project`"));
    }

    #[test]
    fn codex_permissions_never_claim_an_unsandboxed_yolo_session_is_confined() {
        let mut request = base_request();
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                codex_permissions: Some(CodexPermissions {
                    sandbox: "none".to_owned(),
                    sandbox_mode: "danger-full-access".to_owned(),
                    sandbox_profile: None,
                    network_access: true,
                    writable_roots: vec![],
                    approval_policy: CodexApprovalPolicy::Never,
                    auto_review_enabled: false,
                }),
                ..Default::default()
            },
        );
        let metadata: Value = serde_json::from_str(
            request["client_metadata"][X_CODEX_TURN_METADATA_HEADER]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(metadata["sandbox"], "none");
        assert_eq!(metadata["sandbox_mode"], "danger-full-access");
        let text = responses_message_text(&request["input"][0]).unwrap();
        assert!(text.contains("No filesystem sandbox is active"));
        assert!(text.contains("Approval policy is `never`"));
    }

    #[test]
    fn codex_permissions_report_read_only_network_restricted_manual_approval() {
        let mut request = base_request();
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                codex_permissions: Some(CodexPermissions {
                    sandbox: "seatbelt".to_owned(),
                    sandbox_mode: "read-only".to_owned(),
                    sandbox_profile: Some("read-only".to_owned()),
                    network_access: false,
                    writable_roots: vec![],
                    approval_policy: CodexApprovalPolicy::OnRequest,
                    auto_review_enabled: false,
                }),
                ..Default::default()
            },
        );
        let metadata: Value = serde_json::from_str(
            request["client_metadata"][X_CODEX_TURN_METADATA_HEADER]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(metadata["sandbox_mode"], "read-only");
        assert_eq!(metadata["auto_review_enabled"], false);
        let text = responses_message_text(&request["input"][0]).unwrap();
        assert!(text.contains("workspace files cannot be modified"));
        assert!(text.contains("Network access is restricted"));
        assert!(text.contains("Approval policy is `on-request`"));
        assert!(!text.contains("`auto_review`"));
    }

    #[test]
    fn execution_permissions_never_cross_to_non_codex_providers() {
        let mut request = base_request();
        let original = request.clone();
        provider_adapter(ModelProvider::Xai).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                codex_permissions: Some(sandboxed_permissions(true)),
                ..Default::default()
            },
        );
        assert_eq!(request, original);
    }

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
    fn request_patching_is_selected_only_by_provider_adapter() {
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
            let mut request = base_request();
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
                ModelProvider::DeepSeek => {
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["reasoning"]["effort"], "max");
                    assert!(request["reasoning"].get("summary").is_none());
                }
                ModelProvider::Meta => {
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["reasoning"]["effort"], "max");
                    assert_eq!(
                        request["reasoning"]["summary"],
                        original["reasoning"]["summary"]
                    );
                }
                // The BYO Responses route clamps to OpenAI's documented effort
                // set and drops the Codex-only summary preference.
                ModelProvider::Custom => {
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["reasoning"]["effort"], "high");
                    assert!(request["reasoning"].get("summary").is_none());
                }
                ModelProvider::OpenRouter => {
                    assert_eq!(request["store"], false);
                    assert_eq!(request["input"], original["input"]);
                    assert_eq!(request["reasoning"], original["reasoning"]);
                }
                _ => assert_eq!(request, original),
            }
        }
    }

    #[test]
    fn deepseek_strips_internal_message_model_ids() {
        use xai_grok_sampling_types::types::ChatRequestMessage;

        let assistant = ChatRequestMessage::assistant("previous turn", "deepseek-v4-pro", None);
        assert!(assistant.model_id.is_some(), "constructor stamps model_id");
        let mut request = ChatCompletionRequest::new("deepseek-v4-pro", vec![assistant]);

        provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut request);

        assert!(request.messages[0].model_id.is_none());
    }

    #[test]
    fn deepseek_rewrites_json_schema_to_json_object() {
        let mut request = ChatCompletionRequest::new(
            "deepseek-v4-pro",
            vec![xai_grok_sampling_types::types::ChatRequestMessage::user(
                "hi",
            )],
        );
        request.response_format = Some(xai_grok_sampling_types::rs::ResponseFormat::JsonSchema {
            json_schema: xai_grok_sampling_types::rs::ResponseFormatJsonSchema {
                description: None,
                name: "schema".to_string(),
                schema: Some(serde_json::json!({"type": "object"})),
                strict: Some(true),
            },
        });
        provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut request);
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["response_format"]["type"], "json_object");
        assert!(wire["response_format"].get("json_schema").is_none());
    }

    #[test]
    fn prompt_cache_and_event_policy_follow_provider_profile() {
        let xai = provider_adapter(ModelProvider::Xai);
        let codex = provider_adapter(ModelProvider::Codex);
        let kimi = provider_adapter(ModelProvider::Kimi);
        let fireworks = provider_adapter(ModelProvider::Fireworks);
        let deepseek = provider_adapter(ModelProvider::DeepSeek);
        let meta = provider_adapter(ModelProvider::Meta);
        assert_eq!(
            xai.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert_eq!(
            codex.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert!(!xai.supports_turn_state(&ApiBackend::Responses));
        assert!(codex.supports_turn_state(&ApiBackend::Responses));
        assert!(xai.sends_doom_loop_opt_in());
        assert!(!codex.sends_doom_loop_opt_in());
        assert!(!kimi.sends_doom_loop_opt_in());
        assert!(xai.normalizes_response_events());
        assert!(codex.normalizes_response_events());
        assert!(!kimi.normalizes_response_events());
        assert!(kimi.validate_backend(&ApiBackend::ChatCompletions).is_ok());
        assert!(kimi.validate_backend(&ApiBackend::Responses).is_err());
        assert_eq!(
            fireworks.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert!(!fireworks.supports_turn_state(&ApiBackend::Responses));
        assert!(!fireworks.sends_doom_loop_opt_in());
        assert!(!fireworks.normalizes_response_events());
        assert!(
            fireworks
                .validate_backend(&ApiBackend::ChatCompletions)
                .is_ok()
        );
        assert!(fireworks.validate_backend(&ApiBackend::Responses).is_err());
        assert!(fireworks.validate_backend(&ApiBackend::Messages).is_err());
        assert_eq!(deepseek.prompt_cache_key(Some("session")), None);
        assert!(!deepseek.supports_turn_state(&ApiBackend::Responses));
        assert!(!deepseek.sends_doom_loop_opt_in());
        assert!(deepseek.normalizes_response_events());
        assert!(
            deepseek
                .validate_backend(&ApiBackend::ChatCompletions)
                .is_ok()
        );
        assert!(deepseek.validate_backend(&ApiBackend::Responses).is_ok());
        assert!(deepseek.validate_backend(&ApiBackend::Messages).is_err());
        assert_eq!(
            meta.prompt_cache_key(Some("session")),
            Some("session".to_owned())
        );
        assert!(!meta.supports_turn_state(&ApiBackend::Responses));
        assert!(!meta.sends_doom_loop_opt_in());
        assert!(meta.normalizes_response_events());
        assert!(meta.validate_backend(&ApiBackend::ChatCompletions).is_err());
        assert!(meta.validate_backend(&ApiBackend::Responses).is_ok());
        assert!(meta.validate_backend(&ApiBackend::Messages).is_err());

        let wafer = provider_adapter(ModelProvider::Wafer);
        assert_eq!(wafer.prompt_cache_key(Some("session")), None);
        assert!(!wafer.supports_turn_state(&ApiBackend::Responses));
        assert!(!wafer.sends_doom_loop_opt_in());
        assert!(!wafer.normalizes_response_events());
        assert!(wafer.validate_backend(&ApiBackend::ChatCompletions).is_ok());
        assert!(wafer.validate_backend(&ApiBackend::Responses).is_err());
        assert!(wafer.validate_backend(&ApiBackend::Messages).is_err());

        let zai = provider_adapter(ModelProvider::Zai);
        assert_eq!(zai.prompt_cache_key(Some("session")), None);
        assert!(!zai.supports_turn_state(&ApiBackend::Responses));
        assert!(!zai.sends_doom_loop_opt_in());
        assert!(!zai.normalizes_response_events());
        assert!(zai.validate_backend(&ApiBackend::ChatCompletions).is_ok());
        assert!(zai.validate_backend(&ApiBackend::Responses).is_err());
        assert!(zai.validate_backend(&ApiBackend::Messages).is_err());

        let runinfra = provider_adapter(ModelProvider::Runinfra);
        assert_eq!(runinfra.prompt_cache_key(Some("session")), None);
        assert!(!runinfra.supports_turn_state(&ApiBackend::Responses));
        assert!(!runinfra.sends_doom_loop_opt_in());
        assert!(!runinfra.normalizes_response_events());
        assert!(
            runinfra
                .validate_backend(&ApiBackend::ChatCompletions)
                .is_ok()
        );
        assert!(runinfra.validate_backend(&ApiBackend::Responses).is_err());
        assert!(runinfra.validate_backend(&ApiBackend::Messages).is_err());
    }

    #[test]
    fn deepseek_responses_normalizes_effort_and_drops_unsupported_state() {
        for (effort, expected) in [
            (ReasoningEffort::None, "none"),
            (ReasoningEffort::Minimal, "low"),
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "high"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::Xhigh, "high"),
            (ReasoningEffort::Max, "max"),
            (ReasoningEffort::Ultra, "max"),
        ] {
            let mut request = serde_json::json!({
                "input": [],
                "include": ["reasoning.encrypted_content"],
                "prompt_cache_key": "must-not-send",
                "reasoning": {"effort": "xhigh", "summary": "concise"},
                "store": true,
            });
            provider_adapter(ModelProvider::DeepSeek).patch_responses_request(
                &mut request,
                ResponsesRequestPolicy {
                    local_effort: Some(effort),
                    ..Default::default()
                },
            );
            assert_eq!(request["reasoning"]["effort"], expected);
            assert!(request["reasoning"].get("summary").is_none());
            assert!(request.get("include").is_none());
            assert!(request.get("prompt_cache_key").is_none());
            assert!(request.get("store").is_none());
        }
    }

    #[test]
    fn meta_responses_preserves_supported_effort_and_drops_unsupported_state() {
        for effort in ["low", "medium", "high", "xhigh"] {
            let mut request = serde_json::json!({
                "input": [
                    {"type": "message", "role": "user", "content": "first question"},
                    {"type": "reasoning", "id": "reasoning_1", "summary": [{"type": "summary_text", "text": "transient"}]},
                    {"type": "message", "role": "assistant", "content": "first answer"},
                    {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"key\":\"value\"}"},
                    {"type": "function_call_output", "call_id": "call_1", "output": "result"},
                    {"type": "message", "role": "user", "content": "follow-up"}
                ],
                "include": ["reasoning.encrypted_content"],
                "prompt_cache_key": "must-not-send",
                "prompt_cache_retention": "24h",
                "reasoning": {"effort": effort, "summary": "concise"},
                "store": true,
            });
            provider_adapter(ModelProvider::Meta)
                .patch_responses_request(&mut request, ResponsesRequestPolicy::default());
            assert_eq!(request["reasoning"]["effort"], effort);
            assert_eq!(request["reasoning"]["summary"], "concise");
            assert_eq!(request["include"][0], "reasoning.encrypted_content");
            assert_eq!(request["prompt_cache_key"], "must-not-send");
            assert!(request.get("prompt_cache_retention").is_none());
            assert_eq!(request["store"], false);
            let input = request["input"].as_array().expect("input array");
            assert_eq!(input.len(), 6);
            assert_eq!(input[1]["type"], "reasoning");
            assert_eq!(input[0]["role"], "user");
            assert_eq!(input[2]["role"], "assistant");
            assert_eq!(input[3]["type"], "function_call");
            assert_eq!(input[4]["type"], "function_call_output");
            assert_eq!(input[5]["role"], "user");
        }
    }

    #[test]
    fn meta_responses_maps_local_effort_including_max() {
        for (effort, expected) in [
            (ReasoningEffort::None, "low"),
            (ReasoningEffort::Minimal, "low"),
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "medium"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::Xhigh, "xhigh"),
            (ReasoningEffort::Max, "max"),
            (ReasoningEffort::Ultra, "max"),
        ] {
            let mut request = serde_json::json!({
                "reasoning": {"effort": "xhigh", "summary": "concise"},
                "store": true,
            });
            provider_adapter(ModelProvider::Meta).patch_responses_request(
                &mut request,
                ResponsesRequestPolicy {
                    local_effort: Some(effort),
                    ..Default::default()
                },
            );
            assert_eq!(request["reasoning"]["effort"], expected, "{effort:?}");
            assert_eq!(request["reasoning"]["summary"], "concise");
            assert_eq!(request["store"], false);
        }
    }

    #[test]
    fn custom_provider_policy_is_fail_closed_for_untrusted_endpoints() {
        let custom = provider_adapter(ModelProvider::Custom);
        // Every wizard format is reachable, and none of them carries Codex
        // turn state into a third-party session.
        for backend in [
            ApiBackend::ChatCompletions,
            ApiBackend::Responses,
            ApiBackend::Messages,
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
        // A user-operated address gets no first-party identity or capabilities:
        // no session-derived cache key, no xAI request metadata, no hosted
        // tools, no Code Mode transport, and no xAI service access.
        assert_eq!(custom.prompt_cache_key(Some("session")), None);
        assert!(!custom.sends_doom_loop_opt_in());
        assert!(custom.normalizes_response_events());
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
        use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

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
        assert_eq!(request.reasoning_effort, None);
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
            // Stand-ins for whatever `extra_headers` or a header injector put
            // on the request before provider defaults are applied.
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
        for backend in [ApiBackend::ChatCompletions, ApiBackend::Responses] {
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

        // Stateless full-input replay. Custom endpoints must not be asked for
        // encrypted CoT they cannot decrypt; `store: false` survives so a
        // vanilla OpenAI host does not persist the conversation.
        assert_eq!(request["input"].as_array().expect("input").len(), 2);
        assert!(
            request["input"][1].get("encrypted_content").is_none(),
            "Custom endpoints must never receive opaque encrypted_content blobs"
        );
        assert_eq!(request["store"], false);
        assert!(request.get("include").is_none());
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

        // No effort selected means no `reasoning` block at all, and an empty
        // `include` array is dropped rather than sent as `[]`.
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

    #[test]
    fn fireworks_forwards_standard_sampling_parameters_unchanged() {
        let mut request =
            ChatCompletionRequest::new("accounts/fireworks/models/glm-5p2", Vec::new());
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.service_tier = Some("priority".to_owned());
        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);
        assert_eq!(request.temperature, Some(0.7));
        assert_eq!(request.top_p, Some(0.95));
        assert_eq!(request.reasoning_effort, None);
        assert_eq!(request.service_tier.as_deref(), Some("priority"));
    }

    #[test]
    fn wafer_sanitizes_internal_message_metadata_and_keeps_function_tools() {
        use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

        let assistant = ChatRequestMessage::assistant("previous turn", "wafer-model", None);
        let mut request = ChatCompletionRequest::new("wafer-model", vec![assistant]);
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.service_tier = Some("priority".to_owned());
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
        assert_eq!(request.service_tier, None);
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire["messages"][0].get("model_id").is_none());
        assert_eq!(wire["tools"][0]["type"], "function");
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");
    }

    #[test]
    fn zai_sanitizes_internal_metadata_but_keeps_reasoning_and_function_tools() {
        use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

        let assistant = ChatRequestMessage::assistant("previous turn", "glm-5.2", None);
        let mut request = ChatCompletionRequest::new("glm-5.2", vec![assistant]);
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.reasoning_effort = Some(ReasoningEffort::High);
        request.service_tier = Some("priority".to_owned());
        request.tools = Some(vec![ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }),
        )]);

        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);

        // Internal Grok metadata is stripped...
        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.service_tier, None);
        // ...but reasoning_effort is preserved so callers can drive thinking
        // mode, and a requested effort turns on Z AI's `thinking` object.
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(
            request.thinking,
            Some(xai_grok_sampling_types::ChatThinkingMode::enabled())
        );
        assert_eq!(request.temperature, Some(0.7));
        assert_eq!(request.top_p, Some(0.95));
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire["messages"][0].get("model_id").is_none());
        assert_eq!(wire["reasoning_effort"], "high");
        assert_eq!(
            wire["thinking"],
            serde_json::json!({"type": "enabled", "clear_thinking": false})
        );
        assert_eq!(wire["tools"][0]["type"], "function");
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");
        assert_eq!(wire["tool_choice"], "auto");
        assert_eq!(wire["tool_stream"], true);
    }

    #[test]
    fn zai_drops_json_schema_and_remaps_illegal_glm53_efforts() {
        let mut request = ChatCompletionRequest::new(
            "custom-zai-alias",
            vec![xai_grok_sampling_types::types::ChatRequestMessage::user(
                "hi",
            )],
        );
        request.wire_capabilities.remap_unsupported_efforts_to_high = true;
        request.reasoning_effort = Some(ReasoningEffort::Medium);
        request.response_format = Some(xai_grok_sampling_types::rs::ResponseFormat::JsonSchema {
            json_schema: xai_grok_sampling_types::rs::ResponseFormatJsonSchema {
                description: None,
                name: "schema".to_string(),
                schema: Some(serde_json::json!({"type": "object"})),
                strict: Some(true),
            },
        });
        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
        assert!(request.response_format.is_none());
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire.get("response_format").is_none());
        assert_eq!(wire["reasoning_effort"], "high");
    }

    #[test]
    fn zai_thinking_follows_reasoning_effort() {
        // Without reasoning_effort, no `thinking` object is sent.
        let mut request = ChatCompletionRequest::new(
            "glm-5.2",
            vec![xai_grok_sampling_types::types::ChatRequestMessage::user(
                "hi",
            )],
        );
        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire.get("thinking").is_none());
        assert!(wire.get("reasoning_effort").is_none());

        // Z AI's documented top effort serializes as "max" and enables thinking.
        request.reasoning_effort = Some(ReasoningEffort::Max);
        provider_adapter(ModelProvider::Zai).sanitize_chat_request(&mut request);
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "max");
        assert_eq!(
            wire["thinking"],
            serde_json::json!({"type": "enabled", "clear_thinking": false})
        );
    }

    #[test]
    fn runinfra_keeps_reasoning_and_clamps_glm_flash_none() {
        use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

        let assistant =
            ChatRequestMessage::assistant("previous turn", "custom-runinfra-alias", None);
        let mut request = ChatCompletionRequest::new("custom-runinfra-alias", vec![assistant]);
        request.wire_capabilities.clamp_none_effort_to_low = true;
        request.temperature = Some(0.7);
        request.reasoning_effort = Some(ReasoningEffort::None);
        request.service_tier = Some("priority".to_owned());
        request.tools = Some(vec![ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }),
        )]);

        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.service_tier, None);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Low));
        assert!(request.thinking.is_none());
        assert_eq!(request.temperature, Some(0.7));
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "low");
        assert!(wire.get("thinking").is_none());
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");

        let mut flash =
            ChatCompletionRequest::new("deepseek-v4-1-flash", vec![ChatRequestMessage::user("hi")]);
        flash.reasoning_effort = Some(ReasoningEffort::High);
        provider_adapter(ModelProvider::Runinfra).sanitize_chat_request(&mut flash);
        assert_eq!(flash.reasoning_effort, Some(ReasoningEffort::High));
    }

    #[test]
    fn gemini_keeps_reasoning_and_rewrites_unsupported_efforts() {
        use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

        let assistant = ChatRequestMessage::assistant("previous turn", "custom-gemini-alias", None);
        let mut request = ChatCompletionRequest::new("custom-gemini-alias", vec![assistant]);
        request.wire_capabilities.rejects_minimal_effort = true;
        request.wire_capabilities.omits_sampling_params = true;
        request.temperature = Some(0.7);
        request.reasoning_effort = Some(ReasoningEffort::Minimal);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
        request.tools = Some(vec![ToolDefinition::function(
            "lookup",
            Some("Look up a value"),
            serde_json::json!({
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }),
        )]);

        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut request);

        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        assert_eq!(request.service_tier, None);
        assert!(request.thinking.is_none());
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Low));
        assert_eq!(request.temperature, None);
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "low");
        assert!(wire.get("thinking").is_none());
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");

        let mut none_off =
            ChatCompletionRequest::new("gemini-3.6-flash", vec![ChatRequestMessage::user("hi")]);
        none_off.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut none_off);
        assert_eq!(none_off.reasoning_effort, None);

        let mut lite = ChatCompletionRequest::new(
            "gemini-3.5-flash-lite",
            vec![ChatRequestMessage::user("hi")],
        );
        lite.reasoning_effort = Some(ReasoningEffort::Minimal);
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut lite);
        assert_eq!(lite.reasoning_effort, Some(ReasoningEffort::Minimal));

        let mut pro = ChatCompletionRequest::new(
            "gemini-3.1-pro-preview",
            vec![ChatRequestMessage::user("hi")],
        );
        pro.reasoning_effort = Some(ReasoningEffort::Ultra);
        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut pro);
        assert_eq!(pro.reasoning_effort, Some(ReasoningEffort::High));

        let rejects_min = xai_grok_sampling_types::ModelWireCapabilities {
            rejects_minimal_effort: true,
            ..Default::default()
        };
        let keeps_xhigh = xai_grok_sampling_types::ModelWireCapabilities {
            supports_xhigh_effort: true,
            ..Default::default()
        };
        assert_eq!(
            normalize_gemini_reasoning_effort(rejects_min, ReasoningEffort::Minimal),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            normalize_gemini_reasoning_effort(Default::default(), ReasoningEffort::Minimal),
            Some(ReasoningEffort::Minimal)
        );
        assert_eq!(
            normalize_gemini_reasoning_effort(keeps_xhigh, ReasoningEffort::Ultra),
            Some(ReasoningEffort::Xhigh)
        );
    }

    #[test]
    fn gemini_chat_hoists_tool_image_url_parts_into_followup_user_message() {
        use xai_grok_sampling_types::types::{ChatContentBlock, ChatRequestMessage, ImageUrl};

        let mut tool_with_image = ChatRequestMessage::tool("call_1", "");
        tool_with_image.content = MessageContent::Blocks(vec![
            ChatContentBlock::Text {
                text: "Read image file: diagram.png".to_owned(),
            },
            ChatContentBlock::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/png;base64,iVBOR".to_owned(),
                },
            },
        ]);
        let tool_text_only = ChatRequestMessage::tool("call_2", "ok");

        let mut request = ChatCompletionRequest::new(
            "gemini-4-hydrogen",
            vec![
                ChatRequestMessage::user("Read both"),
                ChatRequestMessage::assistant("", "gemini-4-hydrogen", None),
                tool_with_image,
                tool_text_only,
            ],
        );

        provider_adapter(ModelProvider::Gemini).sanitize_chat_request(&mut request);

        assert_eq!(request.messages.len(), 5);
        assert_eq!(request.messages[2].role, Role::Tool);
        assert_eq!(
            request.messages[2].content,
            MessageContent::Text("Read image file: diagram.png".to_owned())
        );
        assert_eq!(request.messages[3].role, Role::Tool);
        assert_eq!(
            request.messages[3].content,
            MessageContent::Text("ok".to_owned())
        );
        assert_eq!(request.messages[4].role, Role::User);
        let MessageContent::Blocks(blocks) = &request.messages[4].content else {
            panic!("expected multimodal follow-up user message");
        };
        assert!(matches!(
            &blocks[1],
            ChatContentBlock::ImageUrl { image_url } if image_url.url == "data:image/png;base64,iVBOR"
        ));
    }

    #[test]
    fn openrouter_uses_nested_reasoning_and_message_field() {
        use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};

        let assistant = ChatRequestMessage::assistant(
            "previous turn",
            "anthropic/claude-sonnet-4",
            Some("prior thoughts".to_owned()),
        );
        let mut request = ChatCompletionRequest::new("anthropic/claude-sonnet-4", vec![assistant]);
        request.temperature = Some(0.2);
        request.reasoning_effort = Some(ReasoningEffort::Ultra);
        request.service_tier = Some("priority".to_owned());
        request.thinking = Some(ChatThinkingMode::enabled());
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
        assert_eq!(request.service_tier, None);
        assert!(request.thinking.is_none());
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
        assert!(wire.get("thinking").is_none());
        assert_eq!(wire["messages"][0]["reasoning"], "prior thoughts");
        assert!(wire["messages"][0].get("reasoning_content").is_none());
        assert_eq!(wire["tools"][0]["function"]["name"], "lookup");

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

        // Both the shared shorthand and explicitly supplied nested controls
        // must use the gateway's effort vocabulary. The shorthand is
        // authoritative when both forms are supplied.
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
    fn fireworks_expands_annotation_only_tool_schemas() {
        use xai_grok_sampling_types::types::ToolDefinition;

        let mut request =
            ChatCompletionRequest::new("accounts/fireworks/models/glm-5p2", Vec::new()).with_tools(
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
                            "name": {"type": "string"}
                        }
                    }),
                )],
            );

        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

        let parameters = &request.tools.as_ref().unwrap()[0].function.parameters;
        let args = &parameters["properties"]["args"];
        assert_eq!(args["default"], Value::Null);
        assert_eq!(
            args["description"],
            "JSON value bound to the script's args global."
        );
        assert_eq!(args["anyOf"].as_array().unwrap().len(), 7);
        assert_eq!(parameters["properties"]["name"]["type"], "string");
    }

    #[test]
    fn xai_client_version_header_always_present_and_base_semver() {
        fn config_with_version(client_version: Option<&str>) -> SamplerConfig {
            SamplerConfig {
                max_request_bytes: None,
                api_key: Some("test-key".to_string()),
                base_url: "https://api.x.ai".to_string(),
                model: "grok-4.5".to_string(),
                max_completion_tokens: None,
                temperature: None,
                top_p: None,
                api_backend: ApiBackend::ChatCompletions,
                provider: ModelProvider::Xai,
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
                client_version: client_version.map(str::to_string),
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
            }
        }
        let header_for = |client_version: Option<&str>| {
            let mut headers = HeaderMap::new();
            provider_adapter(ModelProvider::Xai)
                .apply_default_headers(&mut headers, &config_with_version(client_version));
            headers
                .get("x-grok-client-version")
                .expect("xAI requests must always carry a client version (426 gate)")
                .to_str()
                .expect("ascii")
                .to_string()
        };

        // Cross-provider paths (Codex parent → Grok child) resolve no session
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
    fn fireworks_strips_internal_model_id_from_replayed_messages() {
        use xai_grok_sampling_types::types::ChatRequestMessage;

        let assistant = ChatRequestMessage::assistant(
            "previous turn",
            "accounts/fireworks/models/glm-5p2",
            None,
        );
        assert!(assistant.model_id.is_some(), "constructor stamps model_id");
        let mut request = ChatCompletionRequest::new(
            "accounts/fireworks/models/glm-5p2",
            vec![
                ChatRequestMessage::system("s"),
                ChatRequestMessage::user("u"),
                assistant,
                ChatRequestMessage::user("follow-up"),
            ],
        );

        provider_adapter(ModelProvider::Fireworks).sanitize_chat_request(&mut request);

        assert!(request.messages.iter().all(|m| m.model_id.is_none()));
        let wire = serde_json::to_string(&request).expect("serializes");
        assert!(
            !wire.contains("model_id"),
            "Fireworks rejects extra per-message fields with 400: {wire}"
        );
    }

    #[test]
    fn kimi_omits_sampling_parameters_owned_by_the_model() {
        let mut request = ChatCompletionRequest::new("kimi-k3", Vec::new());
        request.temperature = Some(0.7);
        request.top_p = Some(0.95);
        request.frequency_penalty = Some(0.2);
        request.presence_penalty = Some(0.3);
        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut request);
        assert_eq!(request.temperature, None);
        assert_eq!(request.top_p, None);
        assert_eq!(request.frequency_penalty, None);
        assert_eq!(request.presence_penalty, None);
    }

    fn deepseek_tool_request() -> ChatCompletionRequest {
        use xai_grok_sampling_types::types::{ChatRequestMessage, ToolDefinition};
        ChatCompletionRequest::new(
            "deepseek-v4-pro",
            vec![
                ChatRequestMessage::user("hi"),
                ChatRequestMessage::assistant("prior answer", "other-provider-model", None),
            ],
        )
        .with_tools(vec![ToolDefinition::function(
            "lookup",
            Some("Look something up"),
            serde_json::json!({"type": "object", "properties": {}}),
        )])
    }

    #[test]
    fn wafer_normalizes_effort_and_backfills_tool_turn_reasoning() {
        use xai_grok_sampling_types::types::{ChatRequestMessage, ToolCallRequest};
        let mut tool_turn = ChatRequestMessage::assistant("", "other-model", None);
        tool_turn.tool_calls = vec![ToolCallRequest::function("lookup", "{}").with_id("call_1")];
        let plain_turn = ChatRequestMessage::assistant("text", "other-model", None);
        let mut request =
            ChatCompletionRequest::new("GLM-5.3", vec![tool_turn.clone(), plain_turn.clone()]);
        request.reasoning_effort = Some(ReasoningEffort::Ultra);
        provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut request);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::Max));
        assert_eq!(request.messages[0].reasoning_content.as_deref(), Some(""));
        assert!(request.messages[1].reasoning_content.is_none());

        let mut request = ChatCompletionRequest::new("GLM-5.3", vec![tool_turn]);
        request.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::Wafer).sanitize_chat_request(&mut request);
        assert!(request.messages[0].reasoning_content.is_none());
    }

    #[test]
    fn deepseek_thinking_with_tools_backfills_reasoning_content() {
        let mut request = deepseek_tool_request();
        request.reasoning_effort = Some(ReasoningEffort::Xhigh);
        provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut request);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(
            request.messages[1].reasoning_content.as_deref(),
            Some(""),
            "assistant turns need reasoning_content in thinking mode with tools"
        );
        assert!(request.messages[0].reasoning_content.is_none());
    }

    #[test]
    fn deepseek_forced_tool_choice_disables_thinking() {
        use xai_grok_sampling_types::{ChatThinkingType, ToolChoice};
        let mut request = deepseek_tool_request();
        request.reasoning_effort = Some(ReasoningEffort::Max);
        request.tool_choice = Some(ToolChoice::Preset("required".to_owned()));
        provider_adapter(ModelProvider::DeepSeek).sanitize_chat_request(&mut request);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::None));
        assert_eq!(
            request.thinking.as_ref().map(|mode| mode.thinking_type),
            Some(ChatThinkingType::Disabled)
        );
        assert!(request.messages[1].reasoning_content.is_none());
    }

    #[test]
    fn kimi_maps_reasoning_effort_to_low_high_max() {
        let mut request = ChatCompletionRequest::new(
            "k3.1-pro",
            vec![
                xai_grok_sampling_types::types::ChatRequestMessage::assistant(
                    "prior", "k3.1-pro", None,
                ),
            ],
        );
        request.reasoning_effort = Some(ReasoningEffort::Medium);
        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut request);
        assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
        assert!(
            request
                .messages
                .iter()
                .all(|message| message.model_id.is_none())
        );
        let wire = serde_json::to_value(&request).expect("serializes");
        assert_eq!(wire["reasoning_effort"], "high");

        request.reasoning_effort = Some(ReasoningEffort::None);
        provider_adapter(ModelProvider::Kimi).sanitize_chat_request(&mut request);
        assert!(request.reasoning_effort.is_none());
        let wire = serde_json::to_value(&request).expect("serializes");
        assert!(wire.get("reasoning_effort").is_none());
    }

    #[test]
    fn openrouter_responses_keeps_prompt_cache_key_and_pins_store_false() {
        let mut request = serde_json::json!({
            "input": [{"type": "message", "role": "user", "content": "hi"}],
            "prompt_cache_key": "session-identity",
            "previous_response_id": "resp_1",
            "background": true,
            "conversation": "conv_1",
            "store": true,
        });
        provider_adapter(ModelProvider::OpenRouter)
            .patch_responses_request(&mut request, ResponsesRequestPolicy::default());
        assert_eq!(request["store"], false);
        assert_eq!(request["prompt_cache_key"], "session-identity");
        assert!(request.get("previous_response_id").is_none());
        assert!(request.get("background").is_none());
        assert!(request.get("conversation").is_none());
    }

    #[test]
    fn openrouter_defers_non_core_function_tools_when_tool_search_is_present() {
        use xai_grok_sampling_types::types::ToolDefinition;

        let mut tools = vec![
            ToolDefinition::function(
                "bash",
                None::<String>,
                serde_json::json!({"type": "object"}),
            ),
            ToolDefinition::function(
                "read",
                None::<String>,
                serde_json::json!({"type": "object"}),
            ),
        ];
        for i in 0..8 {
            tools.push(ToolDefinition::function(
                format!("extra_{i}"),
                None::<String>,
                serde_json::json!({"type": "object"}),
            ));
        }
        let mut request = ChatCompletionRequest::new("openrouter/test", Vec::new());
        request.tools = Some(tools);
        request.extra_tool_entries = vec![serde_json::json!({ "type": "openrouter:tool_search" })];
        provider_adapter(ModelProvider::OpenRouter).sanitize_chat_request(&mut request);
        let tools = request.tools.as_ref().unwrap();
        assert_eq!(
            tools
                .iter()
                .find(|t| t.function.name == "bash")
                .unwrap()
                .function
                .defer_loading,
            None
        );
        assert_eq!(
            tools
                .iter()
                .find(|t| t.function.name == "extra_0")
                .unwrap()
                .function
                .defer_loading,
            Some(true)
        );
    }

    #[test]
    fn codex_ultrafast_and_prompt_cache_options_are_json_patched() {
        let mut request = base_request();
        provider_adapter(ModelProvider::Codex).patch_responses_request(
            &mut request,
            ResponsesRequestPolicy {
                service_tier: Some("ultrafast".to_owned()),
                prompt_cache_options: Some(serde_json::json!({ "ttl": "30m" })),
                ..Default::default()
            },
        );
        assert_eq!(request["service_tier"], "ultrafast");
        assert_eq!(
            request["prompt_cache_options"],
            serde_json::json!({ "ttl": "30m" })
        );
    }

    #[test]
    fn codex_omits_prompt_cache_options_by_default_and_for_null() {
        for options in [None, Some(Value::Null)] {
            let mut request = base_request();
            provider_adapter(ModelProvider::Codex).patch_responses_request(
                &mut request,
                ResponsesRequestPolicy {
                    prompt_cache_options: options,
                    ..Default::default()
                },
            );
            assert!(
                request.get("prompt_cache_options").is_none(),
                "Codex must omit prompt_cache_options unless explicitly provided: {request}"
            );
        }
    }
}
