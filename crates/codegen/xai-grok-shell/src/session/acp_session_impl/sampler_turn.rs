//! Sampler-turn pipeline for `SessionActor`: tool definitions, model auth
//! facts/gates and retry, sampler config reconstruction, sampling-failure
//! recovery, and per-response usage recording.
use super::rate_limit_waits::{RateLimitWaitBudget, RateLimitWaitDecision};
use super::*;
use xai_grok_telemetry::region;
use xai_grok_telemetry::region::Parent;

/// Independent model work that must not inherit the primary chat model's
/// provider, credentials, or reasoning budget by accident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AuxiliaryModelPurpose {
    Recap,
    TurnSummary,
    Memory,
    TitleRefresh,
}

async fn close_auxiliary_export_boundary(
    provider: xai_grok_sampling_types::ModelProvider,
    boundary: &crate::session::persistence::ProviderBoundary,
    persistence_tx: &tokio::sync::mpsc::UnboundedSender<PersistenceMsg>,
) -> std::io::Result<()> {
    if provider.profile().allows_xai_services() {
        return Ok(());
    }
    // Close the shared in-memory gate before waiting for the durable marker.
    boundary.observe(provider);
    if boundary.is_ephemeral() {
        return Ok(());
    }
    let (respond_to, response) = tokio::sync::oneshot::channel();
    persistence_tx
        .send(PersistenceMsg::CloseXaiExportAndAck { respond_to })
        .map_err(|_| std::io::Error::other("session persistence is unavailable"))?;
    response
        .await
        .map_err(|_| std::io::Error::other("session persistence acknowledgement was lost"))?
}

#[cfg(test)]
mod auxiliary_boundary_tests {
    use super::*;

    #[tokio::test]
    async fn denying_auxiliary_request_waits_for_durable_boundary_and_fails_closed() {
        let boundary = crate::session::persistence::ProviderBoundary::default();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let responder = async {
            match rx.recv().await.unwrap() {
                PersistenceMsg::CloseXaiExportAndAck { respond_to } => {
                    assert!(!boundary.allows_xai_export());
                    respond_to
                        .send(Err(std::io::Error::other("disk failure")))
                        .unwrap();
                }
                other => panic!("unexpected persistence message: {other:?}"),
            }
        };
        let request = close_auxiliary_export_boundary(
            xai_grok_sampling_types::ModelProvider::Fireworks,
            &boundary,
            &tx,
        );
        let (_, result) = tokio::join!(responder, request);
        assert!(result.is_err());
        assert!(!boundary.allows_xai_export());
    }

    #[tokio::test]
    async fn ephemeral_auxiliary_request_closes_gate_without_a_persistence_sink() {
        let persistence = crate::session::persistence::PersistenceHandle::noop();
        close_auxiliary_export_boundary(
            xai_grok_sampling_types::ModelProvider::Fireworks,
            &persistence.provider_boundary,
            &persistence.tx,
        )
        .await
        .unwrap();
        assert!(!persistence.provider_boundary.allows_xai_export());
    }
}

fn auxiliary_model_selection(
    purpose: AuxiliaryModelPurpose,
    call_override: Option<&str>,
    recap: Option<String>,
    memory: Option<String>,
    title: Option<String>,
) -> Option<String> {
    call_override
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .or_else(|| match purpose {
            AuxiliaryModelPurpose::Recap => recap,
            AuxiliaryModelPurpose::TurnSummary => None,
            AuxiliaryModelPurpose::Memory => memory,
            AuxiliaryModelPurpose::TitleRefresh => title,
        })
}

/// Fully-resolved auxiliary sampling route. Keeping the client and all of the
/// request metadata together prevents a model slug from being sent through a
/// different provider's endpoint (the old memory-flush behavior).
pub(super) struct PreparedAuxiliarySampling {
    pub client: xai_grok_sampler::SamplingClient,
    pub model: String,
    pub context_window: u64,
    pub reasoning_effort: Option<xai_grok_sampling_types::ReasoningEffort>,
    pub provider: xai_grok_sampling_types::ModelProvider,
}

const CLASSIFIER_REQUEST_TOKEN_RESERVE: u64 = 16_384;

fn overflow_context_window(
    reported: Option<u64>,
    configured: Option<std::num::NonZeroU64>,
) -> Option<std::num::NonZeroU64> {
    reported.and_then(std::num::NonZeroU64::new).or(configured)
}

fn classifier_request_fits_context(input_tokens: u64, context_window: u64) -> bool {
    input_tokens <= context_window.saturating_sub(CLASSIFIER_REQUEST_TOKEN_RESERVE)
}

const AUTOMATIC_CODEX_AUX_MODEL: &str = "gpt-5.6-terra";

fn automatic_auxiliary_model(
    provider: xai_grok_sampling_types::ModelProvider,
) -> Option<&'static str> {
    (provider == xai_grok_sampling_types::ModelProvider::Codex).then_some(AUTOMATIC_CODEX_AUX_MODEL)
}

fn auxiliary_route_allowed(
    configured: bool,
    allow_cross_provider: bool,
    selected: xai_grok_sampling_types::ModelProvider,
    active: xai_grok_sampling_types::ModelProvider,
) -> bool {
    selected == active || (configured && allow_cross_provider)
}

fn auxiliary_reasoning_effort(
    provider: xai_grok_sampling_types::ModelProvider,
    supported: bool,
    model_default: Option<xai_grok_sampling_types::ReasoningEffort>,
) -> Option<xai_grok_sampling_types::ReasoningEffort> {
    supported.then(|| {
        if provider.is_codex() {
            xai_grok_sampling_types::ReasoningEffort::Medium
        } else if provider.is_xai() {
            xai_grok_sampling_types::ReasoningEffort::Low
        } else {
            model_default.unwrap_or(xai_grok_sampling_types::ReasoningEffort::Low)
        }
    })
}

struct AuthManagerBearerResolver(std::sync::Arc<crate::auth::AuthManager>);

impl std::fmt::Debug for AuthManagerBearerResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthManagerBearerResolver").finish()
    }
}

impl xai_grok_sampler::BearerResolver for AuthManagerBearerResolver {
    fn current_bearer(&self) -> Option<String> {
        // Never put a hard-expired AT on the wire. Soft/buffer-expired tokens
        // remain wire-valid and are still returned here; hard-expired ones
        // omit so static Authorization cannot carry a dead seed either.
        self.0.current_wire_valid().map(|auth| auth.key)
    }

    fn fail_closed_on_missing(&self) -> bool {
        false
    }
}

/// Provider-owned resolver for an xAI auxiliary route selected from a Codex
/// chat. Unlike the active-session resolver above, this one must fail closed
/// rather than fall back to the static credential captured at construction.
struct XaiAuxAuthManagerBearerResolver(std::sync::Arc<crate::auth::AuthManager>);

impl std::fmt::Debug for XaiAuxAuthManagerBearerResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XaiAuxAuthManagerBearerResolver").finish()
    }
}

impl xai_grok_sampler::BearerResolver for XaiAuxAuthManagerBearerResolver {
    fn current_bearer(&self) -> Option<String> {
        self.0.current_or_expired().map(|auth| auth.key)
    }

    fn fail_closed_on_missing(&self) -> bool {
        true
    }
}

/// Per-prompt cap on the Length tool-call salvage streak. Matches the agent implementation's `MAX_RETRY_ITERATIONS`.
pub(super) const MAX_OUTPUT_TOKEN_LIMIT_RETRIES: u32 = 5;

/// Resubmits per sampling step: automates the manual "Continue" that revives dead sessions.
pub(super) const MAX_TRANSIENT_TURN_RETRIES: u32 = 3;

/// Cumulative resubmit cap for the whole prompt.
/// Long agentic prompts re-earn the per-step budget every successful sample, so without this a partial outage multiplies retries by round count.
/// It is prompt-scoped (an actor `Cell`, not a turn-loop local).
/// Auto-recovery, stop-hook continuations, and the goal loop re-enter `process_conversation_turn` within one prompt and would reset a local.
pub(super) const MAX_TRANSIENT_RETRIES_PER_PROMPT: u32 = 10;

/// Floor of the per-episode wall clock; `transient_retry_window` is the effective bound.
pub(super) const TRANSIENT_RETRY_WINDOW_FLOOR: std::time::Duration =
    std::time::Duration::from_secs(10 * 60);

/// Checked at each failure; a stalled retry burns a detector cycle, so `2 * idle_timeout` keeps at least two admissible.
pub(super) fn transient_retry_window(idle_timeout: std::time::Duration) -> std::time::Duration {
    TRANSIENT_RETRY_WINDOW_FLOOR.max(idle_timeout.saturating_mul(2))
}

/// Turn-loop retry state for the transient arm.
/// The window is evaluated at failure time (`tokio::time::Instant` so paused-clock tests can drive it).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TransientRetryState {
    /// Resubmits used this sampling step (resets on success/compaction).
    pub(crate) step_attempts: u32,
    /// Resubmits used across the whole prompt (never resets mid-prompt).
    pub(crate) prompt_attempts: u32,
    /// First transient failure of the current recovery episode (`None` until one happens; cleared on success).
    pub(crate) episode_start: Option<tokio::time::Instant>,
    pub(crate) enabled: bool,
}

/// Ceiling shown to the user (`Retrying (N/M)`): attempts used this step plus whatever further attempts both remaining budgets allow.
pub(super) fn transient_display_ceiling(step_attempts: u32, prompt_attempts: u32) -> u32 {
    step_attempts
        + MAX_TRANSIENT_TURN_RETRIES
            .saturating_sub(step_attempts)
            .min(MAX_TRANSIENT_RETRIES_PER_PROMPT.saturating_sub(prompt_attempts))
}

impl TransientRetryState {
    fn budget_remaining(&self, window: std::time::Duration) -> bool {
        self.step_attempts < MAX_TRANSIENT_TURN_RETRIES
            && self.prompt_attempts < MAX_TRANSIENT_RETRIES_PER_PROMPT
            && self.episode_start.is_none_or(|s| s.elapsed() < window)
    }
}

/// Slower than the sampler's ladder (already spent).
/// Jittered at the sleep site: idle timeouts skip the sampler's jitter and fire in lockstep.
pub(super) const TRANSIENT_TURN_RETRY_BACKOFF: [std::time::Duration; 3] = [
    std::time::Duration::from_secs(2),
    std::time::Duration::from_secs(10),
    std::time::Duration::from_secs(30),
];

const _: () = assert!(MAX_TRANSIENT_TURN_RETRIES as usize == TRANSIENT_TURN_RETRY_BACKOFF.len());

/// Delay before resubmit `attempts_used + 1`, clamped to the last rung.
pub(super) fn transient_backoff_delay(attempts_used: u32) -> std::time::Duration {
    TRANSIENT_TURN_RETRY_BACKOFF[usize::min(
        attempts_used as usize,
        TRANSIENT_TURN_RETRY_BACKOFF.len() - 1,
    )]
}

/// Stream stalls (never retried internally), transport errors, retryable 5xx.
/// Vetoes mirror `is_retry_vetoed`. Status-less `Api` fails closed; other kinds keep their dedicated recovery or terminal path.
pub(super) fn transient_retry_eligible(error: &xai_grok_sampler::SamplingErrorInfo) -> bool {
    use xai_grok_sampler::SamplingErrorKind;
    if error.should_retry == Some(false)
        || xai_grok_sampling_types::is_context_length_error(&error.message)
        || matches!(
            error.error_code,
            Some(xai_grok_sampling_types::ApiErrorCode::InvalidImage)
        )
    {
        return false;
    }
    match error.kind {
        SamplingErrorKind::IdleTimeout | SamplingErrorKind::Http => true,
        SamplingErrorKind::Api => error.status_code.is_some_and(|status| {
            status != 429
                && reqwest::StatusCode::from_u16(status)
                    .is_ok_and(xai_grok_sampling_types::is_retryable_api_status)
        }),
        SamplingErrorKind::Auth
        | SamplingErrorKind::Serialization
        | SamplingErrorKind::RateLimited
        | SamplingErrorKind::EmptyResponse
        | SamplingErrorKind::MaxTokensTruncation
        | SamplingErrorKind::DoomLoopDetected => false,
    }
}

/// Injected once per Length tool-call salvage streak so the model knows its output was cut mid-turn.
/// The text-continuation path injects `length_salvage::LENGTH_CONTINUE_REMINDER_BODY` instead.
pub(super) const OUTPUT_TOKEN_LIMIT_REMINDER: &str = "Your response was cut off because it exceeded the output token limit. \
     Please break your work into smaller pieces. Continue from where you left off.";

/// Consecutive Length-salvaged tool-call samples within one prompt.
/// Each salvage grows the context, so under a hard window cap an unbounded streak could loop forever once compaction stops freeing room.
/// Past the cap the turn fails like it did before salvage existed.
#[derive(Default)]
pub(super) struct LengthSalvageStreak {
    consecutive: u32,
}

/// What the turn loop does with a completed sample, per the salvage streak.
#[derive(Debug)]
pub(super) enum LengthSalvageAction {
    /// Not a Length-salvaged tool-call sample; the streak resets.
    NotSalvage,
    /// Execute the salvaged calls.
    /// `inject_reminder` is set on the first salvage of a streak (the reminder stays in context afterwards).
    Proceed { inject_reminder: bool },
    /// The streak exceeded [`MAX_OUTPUT_TOKEN_LIMIT_RETRIES`]; fail the turn.
    Exhausted,
}

impl LengthSalvageStreak {
    pub(super) fn on_sample(&mut self, length_with_tool_calls: bool) -> LengthSalvageAction {
        if !length_with_tool_calls {
            self.consecutive = 0;
            return LengthSalvageAction::NotSalvage;
        }
        self.consecutive += 1;
        if self.consecutive > MAX_OUTPUT_TOKEN_LIMIT_RETRIES {
            LengthSalvageAction::Exhausted
        } else {
            LengthSalvageAction::Proceed {
                inject_reminder: self.consecutive == 1,
            }
        }
    }
}

/// Auth-failure detector for tool errors.
/// Matches strictly on HTTP 401 when the error carries a structured status code, mirroring `SamplingError::is_auth_error` in xai-grok-sampling-types.
/// 403 is deliberately excluded because it means "authenticated but forbidden" (content-safety blocks, ZDR-gated requests, remote settings gates).
/// A token refresh there would be a no-op and would show the client a spurious auth_required teardown.
///
/// String fallbacks remain for tools that report auth failures without going through the structured `HttpFailure` path.
/// Examples: JSON-only `invalid_token` payloads, BYOK key-validation messages.
pub(super) fn is_auth_tool_error(err: &xai_tool_runtime::ToolError) -> bool {
    if let Some(details) = &err.details
        && let Some(status) = details
            .get(HTTP_STATUS_DETAILS_KEY)
            .and_then(|s| s.as_u64())
    {
        return status == 401;
    }
    let lower = err.to_string().to_ascii_lowercase();
    lower.contains("unauthorized")
        || lower.contains("invalid api key")
        || lower.contains("invalid_token")
}
/// Gate inputs bundled with the composed decision so the 401-recovery log can
/// report the components.
#[derive(Clone, Copy)]
struct SessionTokenAuthGate {
    is_session_based: bool,
    model_byok: crate::agent::auth_method::ModelByok,
    /// Whether the request targets a first-party host. Lets an `Unknown`
    /// BYOK status still refresh against cli-chat-proxy / `*.x.ai` without
    /// risking a session-token leak to a third-party BYOK endpoint.
    endpoint_is_first_party: bool,
}
impl SessionTokenAuthGate {
    /// Single place `is_session_based` / `endpoint_is_first_party` are derived,
    /// so all call sites assemble the gate identically.
    fn new(
        auth_method_id: Option<&acp::AuthMethodId>,
        model_byok: crate::agent::auth_method::ModelByok,
        base_url: &str,
    ) -> Self {
        Self {
            is_session_based: auth_method_id
                .is_some_and(crate::agent::auth_method::is_session_based_method),
            model_byok,
            // Fork gate requires a first-party host even for `NotByok` (session
            // tokens must not cross to custom endpoints). Integration tests that
            // drive a loopback mock can opt in via
            // [`trust_loopback_session_auth_for_tests`].
            endpoint_is_first_party: crate::util::is_xai_api_url(base_url)
                || (cfg!(test)
                    && trust_loopback_session_auth_for_tests_enabled()
                    && is_loopback_base_url(base_url)),
        }
    }
    fn active(self) -> bool {
        crate::agent::auth_method::session_token_auth_gate(
            self.is_session_based,
            self.model_byok,
            self.endpoint_is_first_party,
        )
    }
}

/// Opt-in for shell integration tests that exercise session-token 401 recovery
/// against a loopback mock. Production and default test builds keep the fork
/// first-party gate closed for loopback.
///
/// Ref-counted (not a bare bool) so parallel `#[test]`s that each enable the
/// hook cannot clear it out from under each other on Drop — that race made
/// `fail_closed_401_is_uncharged_and_turn_survives` surface Unauthorized
/// instead of recovering when `authenticated_401s_*` finished first.
#[cfg(test)]
static TRUST_LOOPBACK_SESSION_AUTH_FOR_TESTS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn trust_loopback_session_auth_for_tests(trust: bool) {
    use std::sync::atomic::Ordering;
    if trust {
        TRUST_LOOPBACK_SESSION_AUTH_FOR_TESTS.fetch_add(1, Ordering::SeqCst);
    } else {
        let _ = TRUST_LOOPBACK_SESSION_AUTH_FOR_TESTS.fetch_update(
            Ordering::SeqCst,
            Ordering::SeqCst,
            |v| Some(v.saturating_sub(1)),
        );
    }
}

fn trust_loopback_session_auth_for_tests_enabled() -> bool {
    #[cfg(test)]
    {
        TRUST_LOOPBACK_SESSION_AUTH_FOR_TESTS.load(std::sync::atomic::Ordering::SeqCst) > 0
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn is_loopback_base_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    match parsed.host() {
        Some(url::Host::Domain(host)) => host.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

fn image_tool_allowed_for_provider(
    image_provider: Option<crate::agent::config::ImageGenerationProvider>,
    active_provider: xai_grok_sampling_types::ModelProvider,
) -> bool {
    use crate::agent::config::ImageGenerationProvider;
    match image_provider {
        Some(ImageGenerationProvider::OpenAi) => true,
        Some(ImageGenerationProvider::Grok) => active_provider.profile().allows_xai_services(),
        None => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TurnAuthRefreshRoute {
    CodexOAuth,
    XaiSession,
    ConfigApiKey,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ToolAuthRefreshRoute {
    XaiSession,
    CodexOAuth,
}

fn tool_auth_refresh_route_for_provider(
    tool_name: &str,
    image_provider: Option<crate::agent::config::ImageGenerationProvider>,
) -> ToolAuthRefreshRoute {
    if matches!(tool_name, "image_gen" | "image_edit")
        && image_provider == Some(crate::agent::config::ImageGenerationProvider::OpenAi)
    {
        ToolAuthRefreshRoute::CodexOAuth
    } else {
        ToolAuthRefreshRoute::XaiSession
    }
}

pub(super) fn turn_auth_refresh_route(
    provider: xai_grok_sampling_types::ModelProvider,
    auth_type: xai_chat_state::AuthType,
    xai_session_gate_active: bool,
) -> TurnAuthRefreshRoute {
    match provider.profile().session_auth {
        xai_grok_sampling_types::BuiltInSessionAuthKind::ApiKeyOnly => {
            TurnAuthRefreshRoute::ConfigApiKey
        }
        xai_grok_sampling_types::BuiltInSessionAuthKind::CodexOAuth
            if auth_type == xai_chat_state::AuthType::SessionToken =>
        {
            TurnAuthRefreshRoute::CodexOAuth
        }
        xai_grok_sampling_types::BuiltInSessionAuthKind::XaiSession if xai_session_gate_active => {
            TurnAuthRefreshRoute::XaiSession
        }
        xai_grok_sampling_types::BuiltInSessionAuthKind::CodexOAuth
        | xai_grok_sampling_types::BuiltInSessionAuthKind::XaiSession => {
            TurnAuthRefreshRoute::ConfigApiKey
        }
    }
}
/// Run a tool call; on an auth-shaped failure, attempt one provider-specific
/// refresh and one retry. When `shared_recovery` is `Some`, concurrent 401s in
/// the same provider partition deduplicate via `OnceCell::get_or_init`.
pub(super) async fn call_with_auth_retry<F, Fut>(
    auth_manager: Option<&std::sync::Arc<crate::auth::AuthManager>>,
    refresh_route: ToolAuthRefreshRoute,
    shared_recovery: Option<&tokio::sync::OnceCell<bool>>,
    tool_name: &str,
    mut call: F,
) -> Result<xai_grok_tools::types::output::ToolRunResult, xai_tool_runtime::ToolError>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<
            Output = Result<
                xai_grok_tools::types::output::ToolRunResult,
                xai_tool_runtime::ToolError,
            >,
        >,
{
    let result = call().await;
    let Err(ref err) = result else { return result };
    if !is_auth_tool_error(err) {
        return result;
    }
    let recover = || async {
        match refresh_route {
            ToolAuthRefreshRoute::XaiSession => {
                let Some(am) = auth_manager else {
                    return false;
                };
                am.try_recover_unauthorized(crate::auth::recovery::RecoverySource::Background)
                    .await
            }
            ToolAuthRefreshRoute::CodexOAuth => {
                matches!(crate::codex_auth::force_refresh().await, Ok(Some(_)))
            }
        }
    };
    let recovered = match shared_recovery {
        Some(cell) => *cell.get_or_init(recover).await,
        None => recover().await,
    };
    if recovered {
        tracing::info!(
            tool = tool_name,
            "auth recovery: tool 401, recovered, retrying"
        );
        call().await
    } else {
        tracing::warn!(tool = tool_name, "auth recovery: tool 401, refresh failed");
        xai_grok_telemetry::unified_log::warn(
            "auth recovery: tool 401, refresh failed",
            None,
            Some(serde_json::json!({ "tool": tool_name })),
        );
        result
    }
}

const STREAM_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamDrainOutcome {
    Acknowledged,
    TimedOut,
    Revoked,
}

async fn stream_drain_outcome(rx: tokio::sync::oneshot::Receiver<()>) -> StreamDrainOutcome {
    match tokio::time::timeout(STREAM_DRAIN_TIMEOUT, rx).await {
        Ok(Ok(())) => StreamDrainOutcome::Acknowledged,
        Ok(Err(_)) => StreamDrainOutcome::Revoked,
        Err(_) => StreamDrainOutcome::TimedOut,
    }
}

fn error_after_stream_drain(
    outcome: StreamDrainOutcome,
    original: xai_grok_sampler::SamplingErrorInfo,
) -> xai_grok_sampler::SamplingErrorInfo {
    if outcome == StreamDrainOutcome::Revoked {
        revoked_sampling_info()
    } else {
        original
    }
}

fn revoked_sampling_info() -> xai_grok_sampler::SamplingErrorInfo {
    xai_grok_sampler::SamplingErrorInfo {
        kind: xai_grok_sampler::SamplingErrorKind::Api,
        status_code: None,
        message: "sampling result revoked by turn cancellation or rewind".to_string(),
        is_retryable: false,
        retry_after_secs: None,
        should_retry: None,
        error_code: None,
        model_metadata: None,
        empty_response_context: None,
        doom_loop_triggers: None,
        doom_loop_aborted_at_chunk: None,
        credential: xai_grok_sampling_types::SentCredential::Unknown,
    }
}

impl SessionActor {
    pub(super) async fn prepare_tool_definitions_timed(&self) -> (Vec<ToolDefinition>, u64) {
        let mcp_wait_start = std::time::Instant::now();
        match self.mcp_strategy.get() {
            McpInitStrategy::Blocking => {
                if !self.mcp_state.lock().await.is_initialized() {
                    tracing::info!(
                        "Blocking strategy: waiting for MCP initialization before first prompt..."
                    );
                    self.wait_for_mcp_initialized().await;
                }
            }
            McpInitStrategy::Progressive => {}
        }
        let mcp_wait_ms = mcp_wait_start.elapsed().as_millis() as u64;
        let defs = self.prepare_tool_definitions_inner().await;
        (defs, mcp_wait_ms)
    }
    pub(super) async fn prepare_tool_definitions(&self) -> Vec<ToolDefinition> {
        self.prepare_tool_definitions_timed().await.0
    }
    /// The exact tool specs a turn sends, BEFORE the turn-specific
    /// structured-output append. Single source of truth shared by the turn
    /// (`acp_session_impl/turn.rs`) and the `SnapshotToolDefinitions` handler, so
    /// a verbatim-fork child's tool prefix can never silently drift from what the
    /// parent turn actually sends. `defs` is the already-resolved tool list
    /// (`prepare_tool_definitions_*`); this applies only the `web_search` drop
    /// under backend search and the `ToolSpec::from` mapping.
    pub(crate) fn turn_base_tool_specs(
        &self,
        defs: &[ToolDefinition],
        provider: xai_grok_sampling_types::ModelProvider,
    ) -> Vec<ToolSpec> {
        let use_backend_search =
            self.agent.borrow().backend_search_enabled() && self.supports_backend_search.get();
        defs.iter()
            .filter(|td| {
                self.local_tool_allowed_for_provider(&td.function.name, provider)
                    && (!use_backend_search || td.function.name != "web_search")
            })
            .cloned()
            .map(ToolSpec::from)
            .collect()
    }

    /// Revalidate a persisted/forked ordinary-tool snapshot against the active
    /// provider. A later model switch must not carry xAI-only search/media
    /// tools into Codex or Kimi merely because the fork prefix was cached.
    pub(crate) fn provider_filtered_tool_specs(
        &self,
        tools: &[ToolSpec],
        provider: xai_grok_sampling_types::ModelProvider,
    ) -> Vec<ToolSpec> {
        tools
            .iter()
            .filter(|tool| self.local_tool_allowed_for_provider(&tool.name, provider))
            .cloned()
            .collect()
    }

    /// Reconstruct the active policy for a verbatim-fork snapshot from the
    /// same model metadata and restart-scoped preference used at spawn/switch.
    /// This preserves the precedence source as well as the mode; in particular
    /// a Codex hard requirement must not be mislabeled as a user preference.
    pub(crate) fn snapshot_resolved_tool_policy(
        &self,
        sampling_config: &xai_grok_sampling_types::SamplingConfig,
    ) -> Option<crate::session::tool_surface::ResolvedToolPolicy> {
        let model_mode = crate::agent::models::resolve_model_tool_mode(
            &self.models_manager.models(),
            &acp::ModelId::new(sampling_config.model.clone()),
        );
        let mut resolved = crate::agent::config::effective_tool_mode(
            sampling_config.provider,
            &sampling_config.api_backend,
            model_mode,
            self.rebuild_spec.tool_mode_preference,
        )
        .ok()?;
        let active_mode = self.agent.borrow().tool_mode();
        if resolved.mode != active_mode {
            tracing::warn!(
                active_mode = ?active_mode,
                recomputed_mode = ?resolved.mode,
                model = %sampling_config.model,
                "fork snapshot could not recover the active tool-policy source exactly"
            );
            resolved = crate::agent::config::ResolvedToolMode {
                mode: active_mode,
                source: if active_mode == xai_grok_sampling_types::ToolMode::Direct
                    && self.rebuild_spec.tool_mode_preference.is_none()
                {
                    crate::agent::config::ToolModeSource::Default
                } else {
                    crate::agent::config::ToolModeSource::UserPreference
                },
            };
        }
        crate::session::tool_surface::ResolvedToolPolicy::for_route(
            resolved,
            sampling_config.provider,
            &sampling_config.api_backend,
        )
        .ok()
    }

    pub(super) fn tool_auth_refresh_route(&self, tool_name: &str) -> ToolAuthRefreshRoute {
        tool_auth_refresh_route_for_provider(
            tool_name,
            self.rebuild_spec.image_gen_config.provider(),
        )
    }

    /// Keep provider-specific local tools out of incompatible requests and
    /// Code Mode dispatch. Selecting OpenAI Images is an explicit
    /// cross-provider opt-in backed by isolated Codex credentials; the default
    /// Grok Imagine route remains xAI-only.
    pub(crate) fn local_tool_allowed_for_provider(
        &self,
        tool_name: &str,
        provider: xai_grok_sampling_types::ModelProvider,
    ) -> bool {
        if xai_grok_tools::implementations::codex::context_management::TOOL_NAMES
            .contains(&tool_name)
        {
            let enabled = self.experimental_context_store().is_some();
            return provider == xai_grok_sampling_types::ModelProvider::Codex && enabled;
        }
        let web_search = self.rebuild_spec.web_search_state();
        if matches!(tool_name, "spawn_agent" | "interrupt_agent") {
            let sampling = self.rebuild_spec.active_sampling_config.read();
            return provider == xai_grok_sampling_types::ModelProvider::Codex
                && sampling.api_backend == xai_grok_sampling_types::ApiBackend::Responses
                && self
                    .models_manager
                    .model_supports_codex_multi_agent_v2(&sampling.model);
        }
        if tool_name == "send_user_message_async" {
            let sampling = self.rebuild_spec.active_sampling_config.read();
            return provider == xai_grok_sampling_types::ModelProvider::Codex
                && self.rebuild_spec.subagent_depth == 0
                && sampling.supports_async_user_messages();
        }
        if tool_name == "web_search" {
            return web_search.allowed_for_provider(provider);
        }
        if tool_name == "x_search" {
            // The client x_search tool serves non-xAI providers; xAI sessions
            // keep the provider-hosted X search declaration instead, so the
            // two never coexist on one request.
            return !provider.profile().allows_xai_services();
        }
        if matches!(tool_name, "image_gen" | "image_edit") {
            return image_tool_allowed_for_provider(
                self.rebuild_spec.image_gen_config.provider(),
                provider,
            );
        }
        if provider.profile().allows_xai_services() {
            return true;
        }
        match tool_name {
            "image_to_video" | "reference_to_video" => false,
            // Memory storage and FTS are local/provider-neutral. Semantic
            // search may independently use the user's connected xAI embedding
            // route while chat runs through Codex.
            "memory_search" | "experience_search" | "memory_get" => self.memory.is_enabled(),
            _ => true,
        }
    }

    /// Hosted tools with overrides applied, plus the applied overrides to echo, in one pass.
    fn resolve_hosted(
        &self,
    ) -> (
        Vec<xai_grok_sampling_types::HostedTool>,
        xai_grok_sampling_types::ToolOverrides,
    ) {
        let mut tools = self.agent.borrow().hosted_tools().to_vec();
        let applied = xai_grok_sampling_types::apply_tool_overrides(
            &mut tools,
            self.tool_overrides.borrow().as_ref(),
        );
        (tools, applied)
    }
    /// Ungated. Prefer [`Self::hosted_tools_for_turn`], which folds in the backend-search gate.
    pub(crate) fn effective_hosted_tools(&self) -> Vec<xai_grok_sampling_types::HostedTool> {
        self.resolve_hosted().0
    }
    pub(crate) fn hosted_tools_for_turn(&self) -> Vec<xai_grok_sampling_types::HostedTool> {
        if self.backend_search_active() {
            self.effective_hosted_tools()
        } else {
            Vec::new()
        }
    }
    /// The applied overrides to echo, or `None` when backend search is off.
    pub(crate) fn effective_tool_overrides(
        &self,
    ) -> Option<xai_grok_sampling_types::ToolOverrides> {
        if !self.backend_search_active() {
            return None;
        }
        let applied = self.resolve_hosted().1;
        (!applied.is_empty()).then_some(applied)
    }
    pub(crate) fn backend_search_active(&self) -> bool {
        self.agent.borrow().backend_search_enabled() && self.supports_backend_search.get()
    }
    /// Set the per-turn override and emit it before any turn runs, so a subagent spawned this turn
    /// inherits it.
    pub(crate) fn set_tool_overrides(&self, overrides: xai_grok_sampling_types::ToolOverrides) {
        *self.tool_overrides.borrow_mut() = Some(overrides);
        self.emit_resolved_tool_overrides();
    }
    /// Fold a per-turn update at promotion: an object sets, `null` clears to the seed, absent leaves.
    pub(crate) fn apply_tool_overrides_update(
        &self,
        update: Option<xai_grok_sampling_types::ToolOverridesUpdate>,
    ) {
        let Some(update) = update else { return };
        {
            let mut slot = self.tool_overrides.borrow_mut();
            *slot = update.apply(slot.take());
        }
        self.emit_resolved_tool_overrides();
    }
    /// Store this session's cutoff in the cell a subagent spawn reads. Not gated on backend search,
    /// so a bounded parent bounds a searching child even if it isn't searching.
    pub(crate) fn emit_resolved_tool_overrides(&self) {
        let seed = self.agent.borrow().definition().tool_overrides.clone();
        let effective = resolve_configured_cutoff(seed, self.tool_overrides.borrow().as_ref());
        self.resolved_tool_overrides
            .store((!effective.is_empty()).then(|| std::sync::Arc::new(effective)));
    }
    pub(super) async fn prepare_tool_definitions_inner(&self) -> Vec<ToolDefinition> {
        let bridge = self.agent.borrow().tool_bridge().clone();

        // Local mode: tool search is always enabled
        let defs = if self.mcp_file_forms_hidden().await {
            bridge.tool_definitions_builtins_only_inline_mcp().await
        } else {
            bridge.tool_definitions_builtins_only().await
        };

        let plan_active = self.plan_mode.lock().is_active();
        filter_cursor_tools_by_plan_mode(defs, plan_active)
    }

    /// Messages-backed models never see `use_tool`'s file forms: the Anthropic Messages API rejects the schema's
    /// root-level union (`oneOf`) with HTTP 400, which fails every turn. Checked per request because a model switch
    /// mid-session keeps the finalized toolset.
    pub(crate) async fn mcp_file_forms_hidden(&self) -> bool {
        self.chat_state_handle
            .get_sampling_config()
            .await
            .is_some_and(|config| {
                config.api_backend == xai_grok_sampling_types::ApiBackend::Messages
            })
    }

    pub(super) fn model_auth_facts(&self, model_id: &str) -> crate::agent::config::ModelAuthFacts {
        self.model_auth_state(model_id).0
    }
    pub(super) fn model_auth_provider(
        &self,
        model_id: &str,
    ) -> Option<crate::auth::AuthProviderRef> {
        self.model_auth_state(model_id).1
    }
    /// Drop the memoized per-model auth state; see [`Self::model_auth_memo`]
    /// for why each model/credential chokepoint must call this.
    pub(crate) fn invalidate_model_auth_memo(&self) {
        self.model_auth_memo.replace(None);
    }
    /// Reads and populates [`Self::model_auth_memo`]; a fresh `Unknown`
    /// falls back to the last definite entry (see the field's contract).
    fn model_auth_state(
        &self,
        model_id: &str,
    ) -> (
        crate::agent::config::ModelAuthFacts,
        Option<crate::auth::AuthProviderRef>,
    ) {
        use crate::agent::auth_method::ModelByok;
        use crate::session::acp_session::ModelAuthMemo;
        if let Some(memo) = self.model_auth_memo.borrow().as_ref()
            && memo.model_id == model_id
            && memo.facts.byok != ModelByok::Unknown
        {
            return (memo.facts, memo.provider.clone());
        }
        let (fresh, provider) =
            crate::agent::config::resolve_model_auth_facts_and_provider(model_id);
        if fresh.byok == ModelByok::Unknown {
            if let Some(memo) = self.model_auth_memo.borrow().as_ref()
                && memo.model_id == model_id
            {
                return (memo.facts, memo.provider.clone());
            }
            return (fresh, provider);
        }
        *self.model_auth_memo.borrow_mut() = Some(ModelAuthMemo {
            model_id: model_id.to_string(),
            facts: fresh,
            provider: provider.clone(),
        });
        (fresh, provider)
    }
    /// The single writer of a provider mint/rotation into chat-state credentials.
    async fn set_chat_api_key(&self, new_key: String) {
        let mut creds = self.chat_state_handle.get_credentials().await;
        creds.api_key = Some(new_key);
        self.chat_state_handle.update_credentials(creds);
    }
    /// Pre-turn arm for a provider-backed model: mint on a cold cache,
    /// re-mint near expiry, and adopt a rotation chat-state missed. No-op
    /// when `current_key` is already the fresh cached token.
    async fn refresh_provider_token_pre_turn(
        &self,
        provider: &crate::auth::AuthProviderRef,
        current_key: Option<&str>,
        model_id: &str,
    ) {
        match provider.ensure_fresh_token(current_key).await {
            crate::auth::ProviderRefreshOutcome::Rotated(new_key) => {
                tracing::info!(
                    model = %model_id,
                    provider = %provider.name,
                    cold = current_key.is_none(),
                    "auth provider token rotated pre-turn"
                );
                self.set_chat_api_key(new_key).await;
            }
            crate::auth::ProviderRefreshOutcome::Unchanged => {}
            crate::auth::ProviderRefreshOutcome::MintFailed => {
                tracing::warn!(
                    session_id = %self.session_info.id.0,
                    provider = %provider.name,
                    model = %model_id,
                    "auth provider pre-turn refresh failed"
                );
                xai_grok_telemetry::unified_log::warn(
                    "auth provider pre-turn refresh failed",
                    Some(self.session_info.id.0.as_ref()),
                    Some(serde_json::json!({
                        "provider": provider.name,
                        "model": model_id,
                        "cold": current_key.is_none(),
                    })),
                );
            }
            crate::auth::ProviderRefreshOutcome::Unusable => {}
        }
    }
    /// 401 arm for a provider-backed model: re-run the helper once and
    /// resubmit. A missing key means the cold mint failed and the request
    /// went out unauthenticated, so mint instead. Returns `false` when the
    /// fresh-mint guard blocked the re-run or the helper failed; the 401
    /// then surfaces as a terminal error.
    async fn try_provider_401_recovery(&self, provider: &crate::auth::AuthProviderRef) -> bool {
        let rejected_key = self.chat_state_handle.get_credentials().await.api_key;
        let recovered = match rejected_key {
            Some(ref rejected_key) => provider.recover_rejected_token(rejected_key).await,
            None => provider.ensure_fresh_token(None).await.rotated(),
        };
        let Some(new_key) = recovered else {
            tracing::warn!(
                session_id = %self.session_info.id.0,
                provider = %provider.name,
                "auth recovery: sampler 401, provider re-mint declined or failed"
            );
            xai_grok_telemetry::unified_log::warn(
                "auth recovery: sampler 401, provider re-mint declined or failed",
                Some(self.session_info.id.0.as_ref()),
                Some(serde_json::json!({ "provider": provider.name })),
            );
            return false;
        };
        tracing::info!(
            session_id = %self.session_info.id.0,
            provider = %provider.name,
            "auth recovery: sampler 401, auth provider re-mint, retrying"
        );
        xai_grok_telemetry::unified_log::info(
            "auth recovery: sampler 401, auth provider re-mint, retrying",
            Some(self.session_info.id.0.as_ref()),
            None,
        );
        self.set_chat_api_key(new_key).await;
        true
    }
    /// Gate inputs for `model_id` routed to `base_url`. See
    /// [`crate::agent::auth_method::session_token_auth_gate`] for the rationale
    /// (`base_url` keeps every session-token refresh restricted to first-party
    /// xAI hosts, including models classified as definitely non-BYOK).
    fn auth_gate(&self, model_id: &str, base_url: &str) -> SessionTokenAuthGate {
        let byok = self.model_auth_facts(model_id).byok;
        let auth_method = self.auth_method_id.load();
        SessionTokenAuthGate::new(auth_method.as_deref(), byok, base_url)
    }
    /// Emit a unified-log breadcrumb whenever the session-token refresh gate is
    /// evaluated with an **`Unknown`** per-model BYOK status on a session-based
    /// method — the condition that (pre-fix) silently demoted live sessions to
    /// stale-token 401s. The uploaded per-turn unified log then shows whether
    /// the first-party-endpoint fallback kept refresh active or withheld it, so
    /// we can confirm the fix works (or catch a residual demotion) per session
    /// even when server-side metrics only show the aggregate 401. No-op for a
    /// definite `Byok`/`NotByok`, so steady-state turns stay quiet — a burst of
    /// these is itself the signal that `Unknown` is being hit in the field.
    fn log_auth_gate_unknown(&self, site: &str, gate: SessionTokenAuthGate, base_url: &str) {
        use crate::agent::auth_method::ModelByok;
        if gate.model_byok != ModelByok::Unknown || !gate.is_session_based {
            return;
        }
        let refresh_active = gate.active();
        let ctx = serde_json::json!({
            "site": site,
            "model_byok": gate.model_byok.as_str(),
            "is_session_based": gate.is_session_based,
            "endpoint_is_first_party": gate.endpoint_is_first_party,
            "refresh_active": refresh_active,
            "base_url": base_url,
        });
        let sid = Some(self.session_info.id.0.as_ref());
        if refresh_active {
            xai_grok_telemetry::unified_log::info(
                "auth gate: Unknown BYOK on first-party endpoint — session-token refresh kept active",
                sid,
                Some(ctx),
            );
        } else {
            xai_grok_telemetry::unified_log::warn(
                "auth gate: Unknown BYOK on non-first-party endpoint — refresh withheld (may surface stale-token 401)",
                sid,
                Some(ctx),
            );
        }
    }
    /// Reconstruct a full `SamplerConfig` (with credentials) by combining
    /// the actor's `SamplingConfig` and `Credentials`. Folds in the
    /// URL-derived headers (cli-chat-proxy auth, the staging auth header)
    /// so the sampler crate stays URL-agnostic.
    pub(super) async fn reconstruct_full_config(&self) -> SamplingConfig {
        #[allow(clippy::items_after_statements)]
        #[derive(Debug)]
        struct TraceContextInjector;
        impl xai_grok_sampler::HeaderInjector for TraceContextInjector {
            fn inject(&self, headers: &mut reqwest::header::HeaderMap) {
                if let Some(tp) = xai_file_utils::trace_context::current_traceparent()
                    && let Ok(v) = reqwest::header::HeaderValue::from_str(&tp)
                {
                    headers.insert("traceparent", v);
                }
            }
        }
        let cfg = self
            .chat_state_handle
            .get_sampling_config()
            .await
            .unwrap_or_else(|| xai_grok_sampling_types::SamplingConfig {
                base_url: String::new(),
                model: String::new(),
                max_completion_tokens: None,
                temperature: None,
                top_p: None,
                api_backend: Default::default(),
                provider: Default::default(),
                extra_headers: Default::default(),
                query_params: Default::default(),
                env_http_headers: Default::default(),
                context_window: std::num::NonZeroU64::new(256_000).unwrap(),
                max_request_bytes: None,
                reasoning_effort: None,
                service_tier: None,
                stream_tool_calls: None,
            });
        let creds = self.chat_state_handle.get_credentials().await;
        let model_facts = self.model_auth_facts(cfg.model.as_str());
        let auth_method = self.auth_method_id.load();
        let gate =
            SessionTokenAuthGate::new(auth_method.as_deref(), model_facts.byok, &cfg.base_url);
        let uses_xai_session_auth = cfg.provider.profile().session_auth.is_xai();
        let use_bearer_resolver = uses_xai_session_auth && gate.active();
        if uses_xai_session_auth {
            self.log_auth_gate_unknown("reconstruct_full_config", gate, &cfg.base_url);
        }
        if use_bearer_resolver && let Some(am) = self.auth_manager.as_ref() {
            let _ = am.auth().await;
        }
        // xAI session-token path: seed Authorization only from a wire-valid
        // AT. Hard-expired seeds must not ride as a static fallback beside
        // the bearer resolver. Codex / BYOK / third-party keys keep the
        // chat-state credential (multi-provider 401 recovery uses those).
        let api_key = if use_bearer_resolver {
            self.auth_manager
                .as_ref()
                .and_then(|am| am.current_wire_valid().map(|a| a.key))
        } else {
            creds.api_key
        };
        let active_sampling = self.rebuild_spec.active_sampling_config();
        let models = self.models_manager.models();
        let auth_scheme = crate::agent::config::resolve_route_auth_scheme(
            &cfg,
            Some(&active_sampling),
            &models,
            model_facts.auth_scheme,
        );
        let mut extra_headers = cfg.extra_headers;
        crate::agent::config::inject_url_derived_headers(
            &mut extra_headers,
            creds.alpha_test_key.as_deref(),
            &cfg.base_url,
        );
        let compaction_at_tokens = self.compaction_at_tokens.get();
        let compactions_remaining = self.compactions_remaining.get();
        if compactions_remaining.is_some() || compaction_at_tokens.is_some() {
            let has_compaction_summary = self
                .chat_state_handle
                .get_last_compaction_prompt_index()
                .await
                .is_some();
            if let Some(value) =
                compactions_remaining.and_then(|c| c.resolve(has_compaction_summary))
            {
                extra_headers.insert("x-compactions-remaining".to_string(), value.to_string());
            }
            if !has_compaction_summary
                && let Some(value) = compaction_at_tokens.and_then(|c| {
                    c.resolve(
                        cfg.context_window.get(),
                        self.compaction.threshold_percent.get(),
                    )
                })
            {
                extra_headers.insert("x-compaction-at".to_string(), value.to_string());
            }
        }
        // Chat state carries the provider resolved from the live model entry.
        // This is authoritative for prefetched remote-only models that the
        // disk-backed model-facts resolver cannot see.
        let provider = cfg.provider;
        let profile = provider.profile();
        let use_codex_bearer_resolver = profile.session_auth.is_codex()
            && creds.auth_type == xai_chat_state::AuthType::SessionToken;
        let codex_bearer_resolver = use_codex_bearer_resolver.then(|| {
            std::sync::Arc::new(crate::codex_auth::CodexBearerResolver::from_headers(
                &extra_headers,
            )) as xai_grok_sampler::SharedBearerResolver
        });
        let codex_multi_agent_v2 = session_codex_multi_agent_v2(
            self.models_manager
                .model_supports_codex_multi_agent_v2(&cfg.model),
            self.rebuild_spec.multi_agent_policy_enabled,
        );
        let reasoning_summary = self.models_manager.model_reasoning_summary(&cfg.model);
        let mut codex_model = self.models_manager.codex_model_metadata(&cfg.model);
        codex_model.persistent_mode =
            !self.startup_hints.is_subagent && self.models_manager.codex_persistent_mode();
        // The active route preserves per-entry overrides even when an API alias
        // shares its wire model slug with a different catalog entry. Re-resolving
        // by cfg.model here would restore that other entry's Lite/tool flags.
        // Model/settings switches replace this snapshot together with the agent.
        let use_responses_lite = active_sampling.uses_responses_lite();
        let experimental_supported_tools = active_sampling.experimental_supported_tools.clone();
        let stream_tool_calls = crate::agent::config::resolve_stream_tool_calls_inject(
            self.models_manager
                .model_stream_tool_calls_override(&cfg.model)
                .or(cfg.stream_tool_calls),
            provider,
            cfg.api_backend,
        );
        let codex_permissions = (provider == xai_grok_sampling_types::ModelProvider::Codex)
            .then(|| self.codex_permissions());
        SamplingConfig {
            api_key,
            base_url: cfg.base_url,
            model: cfg.model,
            max_completion_tokens: cfg.max_completion_tokens,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
            api_backend: cfg.api_backend,
            provider,
            auth_scheme,
            extra_headers,
            query_params: cfg.query_params.clone(),
            env_http_headers: cfg.env_http_headers.clone(),
            context_window: cfg.context_window.get(),
            max_request_bytes: cfg.max_request_bytes,
            client_version: creds.client_version,
            reasoning_effort: cfg.reasoning_effort,
            service_tier: cfg.service_tier.clone(),
            reasoning_summary,
            force_http1: false,
            max_retries: Some(self.max_retries),
            stream_tool_calls,
            idle_timeout_secs: None,
            client_identifier: profile
                .request_metadata
                .sends_x_grok_headers()
                .then(|| self.client_identifier.clone())
                .flatten(),
            deployment_id: profile
                .request_metadata
                .sends_x_grok_headers()
                .then(|| {
                    crate::managed_config::resolve_deployment_id(
                        crate::managed_config::resolve_deployment_key().as_deref(),
                    )
                })
                .flatten(),
            user_id: profile
                .request_metadata
                .sends_x_grok_headers()
                .then(|| {
                    self.auth_manager
                        .as_ref()
                        .and_then(|am| am.current_or_expired())
                        .filter(|a| a.is_xai_auth())
                        .map(|a| a.user_id)
                })
                .flatten(),
            origin_client: self.origin_client.clone(),
            attribution_callback: profile
                .session_auth
                .is_xai()
                .then(|| self.attribution_callback.clone())
                .flatten(),
            bearer_resolver: if use_codex_bearer_resolver {
                codex_bearer_resolver
            } else if profile.session_auth.is_xai() && use_bearer_resolver {
                self.auth_manager
                    .as_ref()
                    .map(|am| -> xai_grok_sampler::SharedBearerResolver {
                        std::sync::Arc::new(AuthManagerBearerResolver(am.clone()))
                    })
            } else {
                None
            },
            supports_backend_search: self.supports_backend_search.get(),
            supports_standalone_web_search: active_sampling.supports_standalone_web_search,
            codex_multi_agent_v2,
            codex_model,
            use_responses_lite,
            experimental_supported_tools,
            codex_permissions,
            compactions_remaining: self.compactions_remaining.get(),
            compaction_at_tokens: self.compaction_at_tokens.get(),
            doom_loop_recovery: self.doom_loop_recovery,
            header_injector: Some(std::sync::Arc::new(TraceContextInjector)),
        }
    }

    fn codex_permissions(&self) -> xai_grok_sampler::CodexPermissions {
        let active_profile = xai_grok_sandbox::profile_name();
        let sandbox_mode = match active_profile {
            None => "danger-full-access",
            Some("read-only" | "readonly") => "read-only",
            Some(_) => "workspace-write",
        };
        let sandbox = if active_profile.is_none() {
            "none"
        } else if cfg!(target_os = "macos") {
            "seatbelt"
        } else if cfg!(target_os = "linux") {
            "landlock"
        } else if cfg!(target_os = "windows") {
            "windows_sandbox"
        } else {
            "external"
        };
        let cwd = std::path::Path::new(self.session_info.cwd.as_str());
        let writable_roots = active_profile
            .and_then(|profile| profile.parse::<xai_grok_sandbox::ProfileName>().ok())
            .and_then(|profile| {
                let config = xai_grok_sandbox::load_sandbox_config(cwd);
                profile.resolve_profile(cwd, &config).ok()
            })
            .map(|profile| {
                profile
                    .read_write
                    .into_iter()
                    .map(|path| path.to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        let auto_review_enabled = self.permissions.is_auto_mode();
        let approval_policy = if self.permissions.is_yolo_mode() {
            xai_grok_sampler::CodexApprovalPolicy::Never
        } else {
            xai_grok_sampler::CodexApprovalPolicy::OnRequest
        };
        xai_grok_sampler::CodexPermissions {
            sandbox: sandbox.to_owned(),
            sandbox_mode: sandbox_mode.to_owned(),
            sandbox_profile: active_profile.map(str::to_owned),
            network_access: !xai_grok_sandbox::should_restrict_child_network(),
            writable_roots,
            approval_policy,
            auto_review_enabled,
        }
    }
    /// Install auto-mode permission classifier with a live LLM side-query
    /// (laziness-classifier pattern: `prepare_chat_completion` +
    /// `conversation_collect` on a LocalSet task; channel bridges the
    /// `Send` permission actor). Heuristic runs only when the side-query
    /// errors or returns unparseable text.
    pub(crate) async fn wire_permission_auto_llm_classifier(self: &Arc<Self>) {
        if !self.permissions.is_auto_mode() {
            return;
        }
        if self.permissions.has_llm_side_query() {
            return;
        }
        let (auto_cfg, locally_selected_classifier) =
            crate::util::config::resolve_auto_mode_config_from_disk();
        let session_model = self
            .chat_state_handle
            .get_sampling_config()
            .await
            .map(|c| c.model)
            .unwrap_or_default();
        let models = self.models_manager.models();
        let effective_supports_re = crate::agent::config::effective_classifier_supports_re(
            auto_cfg.classifier_model.as_deref(),
            &session_model,
            &models,
        );
        let (prompt_type, _) =
            crate::util::config::auto_mode_classifier_defaults(&auto_cfg, effective_supports_re);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(
            Vec<xai_grok_workspace::permission::ClassifierMessage>,
            tokio::sync::oneshot::Sender<
                Result<String, xai_grok_workspace::permission::ClassifierFailure>,
            >,
        )>();
        let session = Arc::clone(self);
        tokio::task::spawn_local(async move {
            while let Some((messages, respond_to)) = rx.recv().await {
                let request_span = region!("permission.classifier_request", Parent::Root);
                let result = async {
                    // Provider keys and model routing can change while the
                    // session is live. Never retain a classifier client with
                    // a static credential across separate review requests.
                    let candidate = if let Some(slug) = auto_cfg.classifier_model.as_deref() {
                        let models = session.models_manager.models();
                        let intended_provider = crate::agent::config::find_model_by_id(&models, slug)
                            .map(|entry| entry.info().provider);
                        let active_provider = session.reconstruct_full_config().await.provider;
                        if crate::agent::config::auxiliary_recommendation_allowed(
                            locally_selected_classifier, intended_provider, active_provider,
                        ) {
                            let resolved = session.resolve_auto_classifier_sampler(slug).await;
                            if !locally_selected_classifier {
                                let active_provider = session.reconstruct_full_config().await.provider;
                                resolved.filter(|(client, _, _)| client.provider() == active_provider)
                            } else {
                                resolved
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if locally_selected_classifier && candidate.is_none() {
                        return Err(xai_grok_workspace::permission::ClassifierFailure::TransportError(
                            "configured permission classifier route is unavailable".to_owned(),
                        ));
                    }
                    let (sampling_client, model, context_window) = match candidate {
                        Some(route) => route,
                        None => {
                            let client = session
                                .prepare_chat_completion(false)
                                .await
                                .map_err(|e| xai_grok_workspace::permission::ClassifierFailure::TransportError(
                                    e.to_string(),
                                ))?;
                            let (model, context_window) = session
                                .chat_state_handle
                                .get_sampling_config()
                                .await
                                .map(|config| (config.model, config.context_window.get()))
                                .unwrap_or_default();
                            (client, model, context_window)
                        }
                    };
                    let models = session.models_manager.models();
                    let supports_re = crate::agent::config::effective_classifier_supports_re(
                        auto_cfg.classifier_model.as_ref().map(|_| model.as_str()),
                        &model,
                        &models,
                    );
                    let (_, classifier_reasoning_effort) =
                        crate::util::config::auto_mode_classifier_defaults(&auto_cfg, supports_re);
                    let classify_timeout = crate::util::config::auto_mode_classify_timeout(&auto_cfg);
                    let session_id = session.session_info.id.to_string();
                    let items = messages
                        .into_iter()
                        .map(|m| match m.role {
                            xai_grok_workspace::permission::ClassifierMessageRole::System => {
                                ConversationItem::system(m.text)
                            }
                            xai_grok_workspace::permission::ClassifierMessageRole::User => {
                                ConversationItem::user(m.text)
                            }
                        })
                        .collect::<Vec<_>>();
                    let input_tokens = xai_chat_state::estimate_conversation_tokens(&items);
                    if !classifier_request_fits_context(input_tokens, context_window) {
                        return Err(xai_grok_workspace::permission::ClassifierFailure::TransportError(
                            "permission auto classifier request exceeds context window".to_owned(),
                        ));
                    }
                    session.ensure_auxiliary_export_boundary(sampling_client.provider()).await
                        .map_err(|error| xai_grok_workspace::permission::ClassifierFailure::TransportError(error.to_string()))?;
                    let request = ConversationRequest {
                        items,
                        tools: vec![],
                        hosted_tools: vec![],
                        tool_choice: None,
                        model: Some(model),
                        temperature: None,
                        max_output_tokens: None,
                        json_schema: Some(
                            xai_grok_workspace::permission::classifier_output_json_schema(),
                        ),
                        reasoning_effort: classifier_reasoning_effort,
                        x_grok_conv_id: Some(format!("perm-classifier-{}", uuid::Uuid::new_v4())),
                        x_grok_req_id: Some(format!("xai-perm-auto-{}", uuid::Uuid::new_v4())),
                        x_grok_session_id: Some(session_id),
                        x_grok_agent_id: Some(xai_grok_telemetry::id::agent_id()),
                        ..ConversationRequest::default()
                    };
                    let fut = sampling_client.conversation_collect(request);
                    let response = tokio::time::timeout(classify_timeout, fut)
                        .await
                        .map_err(|_| xai_grok_workspace::permission::ClassifierFailure::Timeout)?
                        .map_err(|e| {
                            xai_grok_workspace::permission::ClassifierFailure::TransportError(
                                e.to_string(),
                            )
                        })?;
                    Ok(response.assistant_text())
                }
                    .await;
                if let Err(error) = &result {
                    tracing::warn!(%error, "permission auto classifier side-query failed");
                }
                request_span.close();
                let _ = respond_to.send(result);
            }
        });
        let clf =
            xai_grok_workspace::permission::LlmPermissionClassifier::with_channel(tx, prompt_type);
        debug_assert!(
            clf.has_side_query(),
            "channel-wired classifier must report has_side_query"
        );
        self.permissions.set_classifier_with_side_query(clf, true);
        tracing::info!(
            session_id = %self.session_info.id,
            "Wired live LLM permission auto-mode classifier (session sampling channel)"
        );
    }
    /// Resolve a standalone aux-model `SamplerConfig` for `slug` via the shared
    /// catalog routing (Tier-1 catalog creds / Tier-2 xAI-proxy via session token
    /// / `XAI_API_KEY` / deployment key), gathering the session-local auth context
    /// once. Shared by image-describe and the classifier so the gather can't
    /// drift. `None` ⇒ caller falls back to the session model.
    pub(super) async fn resolve_aux_sampler_config(
        &self,
        slug: &str,
    ) -> Option<xai_grok_sampler::SamplerConfig> {
        let creds = self.chat_state_handle.get_credentials().await;
        let models = self.models_manager.models();
        let target_provider = crate::agent::config::find_model_by_id(&models, slug)
            .map(|entry| entry.info().provider);
        // Resolve and refresh xAI auth independently of the active chat
        // provider. This keeps a long-lived Codex session's explicit xAI
        // recap/memory helper alive without ever borrowing the Codex bearer.
        // Only an xAI helper may consult xAI auth. Third-party API-key
        // providers must never read or refresh an unrelated xAI credential.
        let xai_auth = (target_provider == Some(xai_grok_sampling_types::ModelProvider::Xai))
            .then(|| self.auth_manager.as_ref())
            .flatten()
            .and_then(|manager| manager.current_or_expired().map(|auth| (manager, auth.key)));
        let session_key = if let Some((manager, fallback)) = xai_auth {
            manager.get_valid_token().await.ok().or(Some(fallback))
        } else {
            None
        };
        let endpoints = self.models_manager.endpoints();
        let disable_api_key_auth = self
            .auth_manager
            .as_ref()
            .map(|am| am.grok_com_config().api_key_auth_disabled())
            .unwrap_or(false);
        let mut resolved = crate::agent::config::resolve_aux_model_sampling_config(
            slug,
            &models,
            &endpoints,
            session_key.as_deref(),
            disable_api_key_auth,
            creds.alpha_test_key.clone(),
            creds.client_version.clone(),
        )?;
        let uses_live_xai_credential = resolved.provider
            == xai_grok_sampling_types::ModelProvider::Xai
            && crate::util::is_xai_api_bearer_url(&resolved.base_url)
            && session_key
                .as_ref()
                .zip(resolved.api_key.as_ref())
                .is_some_and(|(live, resolved)| live == resolved);
        if uses_live_xai_credential && let Some(manager) = self.auth_manager.as_ref() {
            resolved.bearer_resolver = Some(std::sync::Arc::new(XaiAuxAuthManagerBearerResolver(
                manager.clone(),
            )));
        }
        Some(resolved)
    }

    pub(super) async fn ensure_auxiliary_export_boundary(
        &self,
        provider: xai_grok_sampling_types::ModelProvider,
    ) -> Result<(), acp::Error> {
        close_auxiliary_export_boundary(
            provider,
            &self.feedback_manager.provider_boundary(),
            &self.notifications.persistence_tx,
        )
        .await
        .map_err(|error| {
            acp::Error::internal_error().data(format!(
                "failed to persist auxiliary provider boundary: {error}"
            ))
        })
    }

    /// Resolve a recap, memory, or title model as an independent, provider-correct
    /// sampling route.
    ///
    /// Automatic selection never crosses providers: Codex sessions prefer
    /// `gpt-5.6-terra`, while xAI/BYOK sessions keep their active model. An
    /// explicit Settings/config choice may cross providers, but only when the
    /// selected catalog entry has credentials for its own provider.
    pub(super) async fn prepare_auxiliary_sampling(
        &self,
        purpose: AuxiliaryModelPurpose,
        call_override: Option<&str>,
    ) -> Result<PreparedAuxiliarySampling, acp::Error> {
        self.prepare_auxiliary_sampling_with_effort(purpose, call_override, None, true)
            .await
    }

    /// A remote model preference may select only a route in the active
    /// provider. A local user-selected model can opt into a different route.
    pub(super) async fn prepare_auxiliary_sampling_with_effort(
        &self,
        purpose: AuxiliaryModelPurpose,
        call_override: Option<&str>,
        effort_override: Option<xai_grok_sampling_types::ReasoningEffort>,
        allow_cross_provider: bool,
    ) -> Result<PreparedAuxiliarySampling, acp::Error> {
        let active = self.reconstruct_full_config().await;
        let title_model = if purpose == AuxiliaryModelPurpose::TitleRefresh {
            crate::util::config::load_config()
                .await
                .models
                .session_summary
        } else {
            None
        };
        let configured = auxiliary_model_selection(
            purpose,
            call_override,
            self.models_manager.recap_model(),
            self.models_manager.memory_model(),
            title_model,
        );
        let models = self.models_manager.models();

        let desired = configured
            .clone()
            .or_else(|| automatic_auxiliary_model(active.provider).map(str::to_owned));

        let mut selected = None;
        if let Some(slug) = desired.as_deref() {
            let intended_provider = crate::agent::config::find_model_by_id(&models, slug)
                .map(|entry| entry.info().provider);
            if let Some(intended_provider) = intended_provider {
                match self.resolve_aux_sampler_config(slug).await {
                    Some(mut cfg) if cfg.provider == intended_provider => {
                        crate::agent::config::stamp_session_local_sampler_fields(
                            &mut cfg,
                            &active,
                            self.client_identifier.clone(),
                            Some(self.max_retries),
                        );
                        // An automatic helper choice is provider-local by
                        // contract. Explicit choices are the only opt-in to
                        // sending recap/memory content to another provider.
                        if auxiliary_route_allowed(
                            configured.is_some(),
                            allow_cross_provider,
                            cfg.provider,
                            active.provider,
                        ) {
                            selected = Some(cfg);
                        }
                    }
                    Some(cfg) => tracing::warn!(
                        auxiliary_purpose = ?purpose,
                        auxiliary_model = %slug,
                        intended_provider = ?intended_provider,
                        resolved_provider = ?cfg.provider,
                        "auxiliary model resolved through the wrong provider; using active model"
                    ),
                    None => tracing::warn!(
                        auxiliary_purpose = ?purpose,
                        auxiliary_model = %slug,
                        "auxiliary model has no usable provider credentials; using active model"
                    ),
                }
            } else {
                tracing::warn!(
                    auxiliary_purpose = ?purpose,
                    auxiliary_model = %slug,
                    "auxiliary model is not in the authenticated catalog; using active model"
                );
            }
        }

        if configured.is_some() && allow_cross_provider && selected.is_none() {
            return Err(acp::Error::auth_required()
                .data("the configured auxiliary model has no usable provider route"));
        }
        let mut config = selected.unwrap_or(active);
        let supports_reasoning_effort =
            crate::agent::config::find_model_by_id(&models, &config.model)
                .is_some_and(|entry| entry.info().supports_reasoning_effort);
        let model_default = self
            .models_manager
            .model_default_reasoning_effort(&config.model);
        let reasoning_effort = effort_override
            .filter(|effort| {
                supports_reasoning_effort
                    && self
                        .models_manager
                        .model_accepts_reasoning_effort(&config.model, *effort)
            })
            .or_else(|| {
                auxiliary_reasoning_effort(
                    config.provider,
                    supports_reasoning_effort,
                    model_default,
                )
            })
            .filter(|effort| {
                self.models_manager
                    .model_accepts_reasoning_effort(&config.model, *effort)
            });
        config.reasoning_effort = reasoning_effort;

        let model = config.model.clone();
        let context_window = config.context_window;
        let provider = config.provider;
        let client = xai_grok_sampler::SamplingClient::new(config)
            .map_err(|error| self.to_acp_error(error))?;
        self.ensure_auxiliary_export_boundary(provider).await?;
        tracing::info!(
            auxiliary_purpose = ?purpose,
            auxiliary_model = %model,
            auxiliary_provider = ?provider,
            auxiliary_reasoning_effort = ?reasoning_effort,
            explicit = configured.is_some(),
            "prepared auxiliary sampling route"
        );
        Ok(PreparedAuxiliarySampling {
            client,
            model,
            context_window,
            reasoning_effort,
            provider,
        })
    }
    /// Resolve a dedicated sampler for the Auto-mode classifier model `slug`,
    /// stamping session-local auth/attribution like image-describe (which relies
    /// on the resolver, not a config override, for `base_url`/`api_backend` so
    /// credentials stay consistent). A missing or mismatched route fails closed.
    async fn resolve_auto_classifier_sampler(
        &self,
        slug: &str,
    ) -> Option<(xai_grok_sampler::SamplingClient, String, u64)> {
        let models = self.models_manager.models();
        let intended_provider = crate::agent::config::find_model_by_id(&models, slug)
            .map(|entry| entry.info().provider)?;
        let active_session_config = self.reconstruct_full_config().await;
        let mut cfg = self.resolve_aux_sampler_config(slug).await?;
        if cfg.provider != intended_provider
            || (cfg.api_key.is_none() && cfg.bearer_resolver.is_none())
        {
            return None;
        }
        crate::agent::config::stamp_session_local_sampler_fields(
            &mut cfg,
            &active_session_config,
            self.client_identifier.clone(),
            Some(self.max_retries),
        );
        let model = cfg.model.clone();
        let context_window = cfg.context_window;
        let client = xai_grok_sampler::SamplingClient::new(cfg)
            .map_err(
                |e| tracing::warn!(error = %e, "auto classifier auxiliary sampler build failed"),
            )
            .ok()?;
        Some((client, model, context_window))
    }
    #[tracing::instrument(
        name = "session.prepare_chat_completion",
        skip_all,
        fields(force_http1)
    )]
    pub(super) async fn prepare_chat_completion(
        &self,
        force_http1: bool,
    ) -> Result<xai_grok_sampler::SamplingClient, acp::Error> {
        self.refresh_token_if_expired().await;
        let mut full_config = self.reconstruct_full_config().await;
        full_config.force_http1 = force_http1;
        let sampling_client =
            xai_grok_sampler::SamplingClient::new(full_config).map_err(|e| self.to_acp_error(e))?;
        Ok(sampling_client)
    }

    /// Build a direct client that participates in the active logical Codex
    /// turn. This is reserved for the remote compact endpoint; auxiliary
    /// sampling clients deliberately remain detached from main-turn sticky
    /// routing state.
    pub(super) async fn prepare_chat_completion_with_codex_turn_state(
        &self,
        force_http1: bool,
        codex_turn_state: std::sync::Arc<std::sync::OnceLock<String>>,
    ) -> Result<xai_grok_sampler::SamplingClient, acp::Error> {
        self.refresh_token_if_expired().await;
        let mut full_config = self.reconstruct_full_config().await;
        full_config.force_http1 = force_http1;
        xai_grok_sampler::SamplingClient::new_with_codex_turn_state(full_config, codex_turn_state)
            .map_err(|e| self.to_acp_error(e))
    }
    /// Push a fresh `SamplerConfig` into the per-session sampler actor
    /// before each turn. Mirrors `prepare_chat_completion`'s
    /// auth-refresh + config rebuild, but routes the result to the
    /// `xai-grok-sampler` instead of constructing a new
    /// `OaiCompatClient`.
    ///
    /// Behaviour parity: we run the same `refresh_token_if_expired()`
    /// and `reconstruct_full_config()` so the sampler picks up any
    /// newly issued session token. The previous client cache inside
    /// the sampler actor is invalidated automatically by
    /// `update_config`.
    pub(crate) async fn prepare_sampler_for_turn(&self) {
        self.refresh_token_if_expired().await;
        let mut sampler_config = self.reconstruct_full_config().await;
        if self.tool_context.task_output_token_budget.is_some()
            || self.tool_context.sampler_retry_only_before_output
        {
            sampler_config.doom_loop_recovery = None;
        }
        sampler_config.idle_timeout_secs = Some(self.inference_idle_timeout.as_secs());
        self.sampler_handle.update_config(sampler_config);
    }
    /// Fold an auth remedy into a turn failure: its advice becomes the tail of
    /// the message, and its `turn_error_type` the classification the client
    /// keys its re-auth prompt off.
    fn apply_auth_remedy(
        &self,
        remedy: &crate::auth::AuthRemedy,
        message: String,
        status_code: Option<u16>,
    ) -> (&'static str, String) {
        xai_grok_telemetry::unified_log::info(
            "auth: turn failure classified",
            Some(self.session_info.id.0.as_ref()),
            Some(serde_json::json!({
                "status_code": status_code,
                "remedy": format!("{remedy:?}"),
            })),
        );
        let message = match remedy.advice() {
            Some(advice) => format!("{message}\n\n{advice}"),
            None => message,
        };
        (remedy.turn_error_type(), message)
    }
    /// Terminal failure for a turn the auth-retry budget gave up on — the one
    /// terminal path that lives outside [`Self::handle_sampling_failure`].
    ///
    /// Every terminal path owes the client one `RetryState::Failed`: it is what raises the pager's re-auth prompt and its turn-failed block.
    /// This arm used to return its `acp::Error` without one, so a turn that died on repeated 401s ended in silence.
    /// Terminal failure when consecutive Length salvages exceed the cap.
    /// Executing more calls is not converging, so report the pre-salvage `MaxTokensTruncation` failure.
    /// The sampler emitted only Completed events for these samples, so the error signal is recorded here.
    pub(crate) async fn fail_turn_length_salvage_exhausted(&self) -> acp::Error {
        let kind = xai_grok_sampler::SamplingErrorKind::MaxTokensTruncation;
        let message = xai_grok_sampling_types::SamplingError::MaxTokensTruncation.to_string();
        self.signals_handle().record_error_typed(kind.as_str());
        let provider = self
            .chat_state_handle
            .get_sampling_config()
            .await
            .map(|config| config.provider)
            .unwrap_or_default();
        self.log_terminal_failure(kind.as_str(), None, &message, provider);
        self.send_xai_notification(XaiSessionUpdate::RetryState(
            crate::extensions::notification::RetryState::Failed {
                error_type: kind.as_str().to_owned(),
                message: message.clone(),
            },
        ))
        .await;
        acp::Error::internal_error().data(crate::sampling::error::terminal_error_data(
            message, None, kind,
        ))
    }

    pub(crate) async fn fail_turn_auth_budget_exhausted(&self, message: String) -> acp::Error {
        const STATUS: Option<u16> = Some(401);
        let (error_type, message) = match self.auth_manager.as_ref() {
            Some(auth_manager) => self.apply_auth_remedy(
                &auth_manager
                    .auth_remedy_after_server_rejection()
                    .after_retries_exhausted(),
                message,
                STATUS,
            ),
            None => ("auth", message),
        };
        self.log_terminal_failure(
            error_type,
            STATUS,
            &message,
            xai_grok_sampling_types::ModelProvider::Xai,
        );
        self.send_xai_notification(XaiSessionUpdate::RetryState(
            crate::extensions::notification::RetryState::Failed {
                error_type: error_type.to_owned(),
                message: message.clone(),
            },
        ))
        .await;
        acp::Error::internal_error().data(crate::sampling::error::error_data_with_status(
            message, STATUS,
        ))
    }
    fn log_terminal_failure(
        &self,
        error_type: &str,
        status_code: Option<u16>,
        message: &str,
        provider: xai_grok_sampling_types::ModelProvider,
    ) {
        let auth = provider
            .profile()
            .session_auth
            .is_xai()
            .then(|| {
                self.auth_manager
                    .as_ref()
                    .and_then(|am| am.current_or_expired())
            })
            .flatten();
        let reauthable = is_reauthable_failure(Some(error_type), message);
        xai_grok_telemetry::unified_log::warn(
            "turn.terminal_failure",
            Some(self.session_info.id.0.as_ref()),
            Some(serde_json::json!({
                "error_type": error_type,
                "status_code": status_code,
                "provider": format!("{provider:?}"),
                "reauthable": reauthable,
                "auth_mode": auth.as_ref().map(|a| format!("{:?}", a.auth_mode)),
                "key_prefix": auth.as_ref().map(|a| xai_grok_auth::bearer_suffix(&a.key).to_owned()),
                "expires_at": auth
                    .as_ref()
                    .and_then(|a| a.expires_at.map(|e| e.to_rfc3339())),
                "message": crate::util::truncate(message, 300),
            })),
        );
    }

    /// The failed request's usage never arrived: fail the task budget closed (budgeted children) or mark the session totals incomplete.
    /// Send-only, not spawned: the mark must be in the actor's mailbox before the completing turn's billing epilogue reads the ledger.
    /// It must also land before a queued prompt promotes and resets the ledger.
    fn mark_turn_usage_unaccounted(self: &Arc<Self>) {
        if self.tool_context.task_output_token_budget.is_some() {
            self.tool_context.fail_task_output_usage_closed();
        } else {
            self.chat_state_handle
                .mark_usage_incomplete_nowait(true, true);
        }
    }

    /// Classify a terminal sampler failure and decide recovery.
    /// `transient`: turn-loop retry state (the loop owns the counters).
    pub(crate) async fn handle_sampling_failure(
        self: &Arc<Self>,
        error: xai_grok_sampler::SamplingErrorInfo,
    ) -> Result<SamplerFailureRecovery, acp::Error> {
        self.handle_sampling_failure_with_policy(error, true).await
    }

    #[cfg(test)]
    pub(super) async fn handle_sampling_failure_with_recovery(
        self: &Arc<Self>,
        error: xai_grok_sampler::SamplingErrorInfo,
        rate_limit_waits: u32,
        transient: TransientRetryState,
        mid_salvage_continuation: bool,
    ) -> Result<SamplerFailureRecovery, acp::Error> {
        self.handle_sampling_failure_with_recovery_policy(
            error,
            true,
            rate_limit_waits,
            transient,
            mid_salvage_continuation,
            None,
        )
        .await
    }

    pub(super) async fn handle_sampling_failure_with_policy(
        self: &Arc<Self>,
        error: xai_grok_sampler::SamplingErrorInfo,
        codex_auth_refresh_allowed: bool,
    ) -> Result<SamplerFailureRecovery, acp::Error> {
        self.handle_sampling_failure_with_recovery_policy(
            error,
            codex_auth_refresh_allowed,
            0,
            TransientRetryState {
                step_attempts: 0,
                prompt_attempts: 0,
                episode_start: None,
                enabled: false,
            },
            false,
            None,
        )
        .await
    }

    async fn handle_sampling_failure_with_recovery_policy(
        self: &Arc<Self>,
        error: xai_grok_sampler::SamplingErrorInfo,
        codex_auth_refresh_allowed: bool,
        rate_limit_waits: u32,
        transient: TransientRetryState,
        mid_salvage_continuation: bool,
        compaction_refills: Option<&mut super::turn::AutoCompactionRefillGuard>,
    ) -> Result<SamplerFailureRecovery, acp::Error> {
        use xai_grok_sampler::SamplingErrorKind;

        let request_config = self.chat_state_handle.get_sampling_config().await;
        let request_provider = request_config
            .as_ref()
            .map(|config| config.provider)
            .unwrap_or_default();
        let request_auth_type = self.chat_state_handle.get_credentials().await.auth_type;

        let encrypted_content_mismatch = matches!(error.kind, SamplingErrorKind::Api)
            && error.status_code == Some(400)
            && error.message.contains("encrypted_content");
        let quiet_mid_salvage = mid_salvage_continuation
            && (error.kind == SamplingErrorKind::MaxTokensTruncation
                || xai_grok_sampling_types::is_context_length_error(&error.message)
                || (!matches!(
                    error.kind,
                    SamplingErrorKind::Auth | SamplingErrorKind::RateLimited
                ) && !encrypted_content_mismatch
                    && self.estimate_exceeds_error_context_window(&error).await));
        if quiet_mid_salvage {
            self.mark_turn_usage_unaccounted();
            let mut data = crate::sampling::error::terminal_error_data(
                error.message,
                error.status_code,
                SamplingErrorKind::MaxTokensTruncation,
            );
            if let Some(obj) = data.as_object_mut() {
                obj.insert(
                    crate::sampling::error::SALVAGE_CAUSE_KEY.to_owned(),
                    serde_json::json!(if error.kind == SamplingErrorKind::MaxTokensTruncation {
                        crate::sampling::error::SALVAGE_CAUSE_EMPTY
                    } else {
                        crate::sampling::error::SALVAGE_CAUSE_OVERFLOW
                    }),
                );
            }
            return Err(acp::Error::internal_error().data(data));
        }

        if self.tool_context.task_output_token_budget.is_some() {
            self.tool_context.fail_task_output_usage_closed();
            let message = format!(
                "budgeted workflow child model request failed; output grant exhausted: {}",
                error.message
            );
            self.log_terminal_failure(
                "output_budget_usage_unknown",
                error.status_code,
                &message,
                request_provider,
            );
            return Err(acp::Error::internal_error().data(message));
        }
        if self.tool_context.sampler_retry_only_before_output {
            self.mark_turn_usage_unaccounted();
            let message = format!(
                "workflow child model request failed; usage may understate real spend: {}",
                error.message
            );
            self.log_terminal_failure(
                "workflow_child_sampling_failed",
                error.status_code,
                &message,
                request_provider,
            );
            return Err(acp::Error::internal_error().data(message));
        }

        if !mid_salvage_continuation && self.should_compact_on_error(&error).await {
            let reported_window = error
                .model_metadata
                .as_ref()
                .and_then(|m| m.context_window)
                .and_then(std::num::NonZeroU64::new);
            let Some(cw) = overflow_context_window(
                reported_window.map(std::num::NonZeroU64::get),
                request_config.as_ref().map(|cfg| cfg.context_window),
            ) else {
                return Err(acp::Error::internal_error().data(
                    "Context overflow cannot be recovered without an active context window",
                ));
            };
            let cw = cw.get();
            if let Some(guard) = compaction_refills {
                guard.record_compaction()?;
            }
            {
                let total_tokens = self.chat_state_handle.get_estimated_total_tokens().await;
                let percentage = xai_token_estimation::usage_percentage_u8(total_tokens, cw);
                if let Some(mut cfg) = request_config
                    && let Some(new_cw) = reported_window
                    && self.compaction.context_window_override.is_none()
                {
                    cfg.context_window = self.context_window_after_overflow(&cfg, new_cw);
                    self.chat_state_handle.update_sampling_config(cfg);
                }
                let trigger_info = compaction::AutoCompactTriggerInfo {
                    tokens_used: total_tokens,
                    context_window: cw,
                    percentage,
                };
                if let Err(e) = self.run_compact_only(trigger_info).await {
                    if Self::is_auth_compact_error(&e) {
                        return Err(self.surface_compact_auth_failure(e).await);
                    }
                    return Err(e);
                }
                return Ok(SamplerFailureRecovery::CompactAndResubmit);
            }
        }

        // Telemetry and notification for terminal failures
        // The drainer already recorded `record_error_typed` from the `SamplingEvent::Failed` event
        // Here we send the `RetryState::Failed` notification, which the drainer intentionally skips because it would fire mid-retry
        let detailed_message = if error.kind == SamplingErrorKind::IdleTimeout {
            crate::sampling::error::idle_timeout_user_message(self.inference_idle_timeout.as_secs())
        } else {
            error.message.clone()
        };

        if encrypted_content_mismatch {
            self.signals_handle()
                .record_error_typed("encrypted_content_mismatch");
            let friendly = "This session's conversation history is incompatible \
                            with the current model. Please start a new session."
                .to_string();
            self.log_terminal_failure(
                "encrypted_content_mismatch",
                error.status_code,
                &friendly,
                request_provider,
            );
            self.send_xai_notification(XaiSessionUpdate::RetryState(
                crate::extensions::notification::RetryState::Failed {
                    error_type: "encrypted_content_mismatch".to_string(),
                    message: friendly.clone(),
                },
            ))
            .await;
            return Err(acp::Error::invalid_params().data(friendly));
        }
        if matches!(error.kind, SamplingErrorKind::RateLimited) {
            if self.startup_hints.subagent_status_tx.is_none() {
                self.log_terminal_failure(
                    "rate_limited",
                    error.status_code,
                    &detailed_message,
                    request_provider,
                );
                self.send_xai_notification(XaiSessionUpdate::RetryState(
                    crate::extensions::notification::RetryState::Exhausted {
                        attempts: rate_limit_waits,
                        reason: detailed_message.clone(),
                        is_rate_limited: true,
                    },
                ))
                .await;
            }
            let acp_err = acp::Error::new(
                crate::sampling::error::RATE_LIMITED_ERROR_CODE,
                "Rate limited".to_string(),
            )
            .data(detailed_message);
            return Err(acp_err);
        }
        let (failed_model_id, _failed_base_url) = self
            .chat_state_handle
            .get_sampling_config()
            .await
            .map(|c| (c.model, c.base_url))
            .unwrap_or_default();
        let auth_provider =
            if matches!(error.kind, SamplingErrorKind::Auth) || error.status_code == Some(401) {
                self.model_auth_provider(&failed_model_id)
            } else {
                None
            };
        let auth_recovery_eligible = matches!(error.kind, SamplingErrorKind::Auth)
            && match request_provider {
                xai_grok_sampling_types::ModelProvider::Codex => {
                    let eligible = request_auth_type == xai_chat_state::AuthType::SessionToken
                        && codex_auth_refresh_allowed;
                    if !eligible {
                        tracing::warn!(
                            session_id = % self.session_info.id.0,
                            auth_type = ?request_auth_type,
                            codex_auth_refresh_allowed,
                            "Codex auth recovery unavailable; surfacing 401",
                        );
                    }
                    eligible
                }
                xai_grok_sampling_types::ModelProvider::Xai => {
                    let (model_id, base_url) = request_config
                        .as_ref()
                        .map(|config| (config.model.as_str(), config.base_url.as_str()))
                        .unwrap_or_default();
                    let gate = self.auth_gate(model_id, base_url);
                    // Open Grok requires a first-party host for xAI session
                    // tokens (fork hardening vs upstream). Operator
                    // `auth_provider_command` credentials are not those
                    // tokens: skip only the endpoint arm so a rejected
                    // external session can still remint on custom/loopback
                    // deployments without reopening the OIDC leak path.
                    let external_provider_remint = gate.is_session_based
                        && gate.model_byok != crate::agent::auth_method::ModelByok::Byok
                        && self
                            .auth_manager
                            .as_ref()
                            .is_some_and(|am| am.is_external_provider_refresh_authority());
                    let eligible = gate.active() || external_provider_remint;
                    self.log_auth_gate_unknown("handle_sampling_failure", gate, base_url);
                    if !eligible && auth_provider.is_none() {
                        tracing::warn!(
                            session_id = % self.session_info.id.0, is_session_based = gate
                            .is_session_based, model_byok = gate.model_byok.as_str(),
                            endpoint_is_first_party = gate.endpoint_is_first_party,
                            "auth recovery: sampler 401 not refreshable (api-key auth) — surfacing 401",
                        );
                        xai_grok_telemetry::unified_log::warn(
                            "auth recovery: sampler 401 not eligible (api-key auth)",
                            Some(self.session_info.id.0.as_ref()),
                            Some(serde_json::json!(
                                { "kind" : error.kind.as_str(), "status_code" : error
                                .status_code, "is_session_based" : gate.is_session_based,
                                "model_byok" : gate.model_byok.as_str(),
                                "endpoint_is_first_party" : gate.endpoint_is_first_party, }
                            )),
                        );
                    }
                    eligible
                }
                xai_grok_sampling_types::ModelProvider::Custom => {
                    // A user endpoint is authenticated only by what the user
                    // saved, so there is nothing to remint: the key, header
                    // name, or format is wrong and only they can fix it.
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "Custom endpoint authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::Kimi => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "Kimi API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::Fireworks => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "Fireworks AI API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::DeepSeek => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "DeepSeek API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::Meta => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "Meta API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::Wafer => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "Wafer API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::Zai => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "Z AI API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::Runinfra => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "RunInfra API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::Gemini => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "Gemini API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::OpenCodeGo => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "OpenCode Go API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
                xai_grok_sampling_types::ModelProvider::OpenRouter => {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "OpenRouter API-key authentication cannot be refreshed; surfacing 401",
                    );
                    false
                }
            };
        debug_assert!(
            !(auth_recovery_eligible && auth_provider.is_some()),
            "a provider-backed model must not be session-recovery-eligible"
        );
        if !matches!(error.kind, SamplingErrorKind::Auth)
            && error.status_code == Some(401)
            && auth_provider.is_none()
        {
            xai_grok_telemetry::unified_log::warn(
                "auth recovery: sampler 401 not eligible (non-auth error kind)",
                Some(self.session_info.id.0.as_ref()),
                Some(serde_json::json!({
                    "kind": error.kind.as_str(),
                    "status_code": error.status_code,
                })),
            );
        }
        if auth_recovery_eligible
            && request_provider == xai_grok_sampling_types::ModelProvider::Codex
        {
            match crate::codex_auth::force_refresh().await {
                Ok(Some(credentials)) => {
                    if self.update_codex_chat_credentials(Some(credentials)).await {
                        self.prepare_sampler_for_turn().await;
                        return Ok(SamplerFailureRecovery::RefreshAuthAndResubmit {
                            provider: request_provider,
                            credential: error.credential,
                            store: RecoveredStore::AuthProvider,
                        });
                    }
                    tracing::warn!(
                        session_id = % self.session_info.id.0,
                        "Codex auth recovery rejected an account identity change"
                    );
                }
                Ok(None) => {
                    tracing::warn!(
                        session_id = % self.session_info.id.0,
                        "Codex auth recovery failed: no isolated Codex account"
                    );
                }
                Err(error) => {
                    tracing::warn!(
                        session_id = % self.session_info.id.0,
                        %error,
                        "Codex auth recovery failed"
                    );
                }
            }
        }
        if auth_recovery_eligible
            && request_provider == xai_grok_sampling_types::ModelProvider::Xai
            && let Some(ref am) = self.auth_manager
        {
            if am
                .try_recover_unauthorized(crate::auth::recovery::RecoverySource::Turn)
                .await
            {
                tracing::info!(session_id = %self.session_info.id.0, "auth recovery: sampler 401, recovered, retrying");
                xai_grok_telemetry::unified_log::info(
                    "auth recovery: sampler 401, recovered, retrying",
                    Some(self.session_info.id.0.as_ref()),
                    None,
                );
                self.prepare_sampler_for_turn().await;
                return Ok(SamplerFailureRecovery::RefreshAuthAndResubmit {
                    provider: request_provider,
                    credential: error.credential,
                    store: RecoveredStore::SessionToken,
                });
            }
            tracing::warn!(session_id = %self.session_info.id.0, "auth recovery: sampler 401, refresh failed");
            xai_grok_telemetry::unified_log::warn(
                "auth recovery: sampler 401, refresh failed",
                Some(self.session_info.id.0.as_ref()),
                None,
            );
        }
        if let Some(ref provider) = auth_provider
            && self.try_provider_401_recovery(provider).await
        {
            self.prepare_sampler_for_turn().await;
            return Ok(SamplerFailureRecovery::RefreshAuthAndResubmit {
                provider: request_provider,
                credential: error.credential,
                store: RecoveredStore::AuthProvider,
            });
        }

        if transient_retry_eligible(&error) && transient.enabled {
            if transient.budget_remaining(transient_retry_window(self.inference_idle_timeout)) {
                // Count intercepted attempts; section 5 sees only the final one.
                if matches!(error.kind, SamplingErrorKind::IdleTimeout) {
                    self.signals_handle().record_idle_timeout();
                }
                return Ok(SamplerFailureRecovery::RetryTransient {
                    kind: error.kind,
                    status_code: error.status_code,
                });
            }
            xai_grok_telemetry::unified_log::error(
                "shell.turn.transient_retry_exhausted",
                Some(self.session_info.id.0.as_ref()),
                Some(serde_json::json!({
                    "kind": error.kind.as_str(),
                    "status_code": error.status_code,
                    "step_retries_used": transient.step_attempts,
                    "prompt_retries_used": transient.prompt_attempts,
                    "episode_elapsed_ms": transient
                        .episode_start
                        .map_or(0, |started| started.elapsed().as_millis() as u64),
                    "max_retries":
                        transient_display_ceiling(transient.step_attempts, transient.prompt_attempts),
                })),
            );
        }
        if matches!(error.kind, SamplingErrorKind::IdleTimeout) {
            self.signals_handle().record_idle_timeout();
        }
        if matches!(error.kind, SamplingErrorKind::EmptyResponse) {
            if let Some(ref ctx) = error.empty_response_context {
                tracing::warn!(
                    empty_response = true,
                    empty_reason = ctx.reason.as_str(),
                    had_reasoning = ctx.had_reasoning,
                    content_len = ctx.content_len,
                    tool_call_count = ctx.tool_call_count,
                    completion_tokens = ctx.completion_tokens.unwrap_or(0),
                    reasoning_tokens = ctx.reasoning_tokens.unwrap_or(0),
                    finish_reason = ctx.finish_reason_str(),
                    first_choice_seen = ctx.first_choice_seen,
                    model = %ctx.model,
                    "empty response after retries exhausted: {reason}",
                    reason = ctx.reason,
                );
                {
                    let mut cap = self.streaming_turn_capture.lock();
                    cap.reasoning_tokens = ctx.reasoning_tokens;
                    cap.completion_tokens = ctx.completion_tokens;
                    cap.finish_reason = ctx.finish_reason.clone();
                    cap.empty_reason = Some(ctx.reason.as_str().to_owned());
                }
            }
            self.signals_handle().record_error_typed("empty_response");
        }
        let auth_mode = self
            .auth_manager
            .as_ref()
            .and_then(|am| am.current_or_expired())
            .map(|a| a.auth_mode)
            .unwrap_or(crate::auth::AuthMode::ApiKey);
        let auth_mode_str = if request_provider == xai_grok_sampling_types::ModelProvider::Codex {
            match request_auth_type {
                xai_chat_state::AuthType::SessionToken => "CodexOAuth".to_owned(),
                xai_chat_state::AuthType::ApiKey => "ApiKey".to_owned(),
            }
        } else {
            format!("{auth_mode:?}")
        };
        let client_version = xai_grok_version::version();
        if request_provider == xai_grok_sampling_types::ModelProvider::Xai
            && auth_mode == crate::auth::AuthMode::WebLogin
        {
            let msg = format!(
                "{detailed_message}\n\n\
                 You are using a deprecated authentication method (WebLogin).\n\
                 This auth method is no longer supported and will cause errors.\n\n\
                 To fix: run `open-grok update`, then `open-grok logout`, then `open-grok login` to re-authenticate with OAuth2.\n\n\
                 Version: {client_version}"
            );
            self.log_terminal_failure("legacy_auth", error.status_code, &msg, request_provider);
            self.send_xai_notification(XaiSessionUpdate::RetryState(
                crate::extensions::notification::RetryState::Failed {
                    error_type: "legacy_auth".to_string(),
                    message: msg.clone(),
                },
            ))
            .await;
            return Err(acp::Error::internal_error().data(msg));
        }
        let is_model_404 =
            error.status_code == Some(404) && detailed_message.contains("does not exist");
        let is_auth_401 =
            error.status_code == Some(401) || matches!(error.kind, SamplingErrorKind::Auth);
        let detailed_message = if is_model_404 || is_auth_401 {
            let current_model = self
                .chat_state_handle
                .get_sampling_config()
                .await
                .map(|c| c.model)
                .unwrap_or_else(|| "unknown".to_string());
            let available: Vec<String> = self
                .models_manager
                .models()
                .values()
                .map(|m| m.model.clone())
                .collect();
            let mut msg = format!("{detailed_message}\n");
            msg.push_str(&format!("\n  Model:     {current_model}"));
            msg.push_str(&format!("\n  Auth:      {auth_mode_str}"));
            if let Some(ref provider) = auth_provider {
                msg.push_str(&format!(
                    "\n  Provider:  [auth_provider.{}] (check the provider command and the debug log)",
                    provider.name
                ));
            }
            msg.push_str(&format!("\n  Version:   {client_version}"));
            if available.is_empty() {
                msg.push_str("\n  Available: (none)");
            } else {
                msg.push_str(&format!("\n  Available: {}", available.join(", ")));
            }
            if is_model_404 && !available.iter().any(|m| m == &current_model) {
                msg.push_str(&format!(
                    "\n\n  '{}' is not in your available models.",
                    current_model
                ));
                msg.push_str("\n  Switch models with /model or start a new session.");
            }
            if is_auth_401
                && request_provider == xai_grok_sampling_types::ModelProvider::Codex
                && request_auth_type == xai_chat_state::AuthType::SessionToken
            {
                msg.push_str("\n\n  Reconnect with `open-grok login --codex`.");
            }
            msg
        } else {
            detailed_message
        };

        let error_type = if error
            .error_code
            .as_ref()
            .is_some_and(xai_grok_sampling_types::ApiErrorCode::is_size_overflow)
            || xai_grok_sampling_types::is_context_length_error(&error.message)
        {
            crate::extensions::notification::CONTEXT_LENGTH_ERROR_TYPE
        } else {
            error.kind.as_str()
        };
        // xAI AuthRemedy describes the xAI credential store only. Applying it
        // to a Codex (or other non-xAI) 401 relabels a provider-local login as
        // `auth_transient`, appends "no need to run /login", and hides the
        // re-auth banner (`is_reauthable_failure` excludes that type).
        let (error_type, detailed_message) = match self.auth_manager.as_ref() {
            Some(auth_manager)
                if error_type == "auth"
                    && request_provider == xai_grok_sampling_types::ModelProvider::Xai =>
            {
                self.apply_auth_remedy(
                    &auth_manager.auth_remedy_after_server_rejection(),
                    detailed_message,
                    error.status_code,
                )
            }
            _ => (error_type, detailed_message),
        };
        self.log_terminal_failure(
            error_type,
            error.status_code,
            &detailed_message,
            request_provider,
        );
        self.send_xai_notification(XaiSessionUpdate::RetryState(
            crate::extensions::notification::RetryState::Failed {
                error_type: error_type.to_string(),
                message: detailed_message.clone(),
            },
        ))
        .await;
        Err(
            acp::Error::internal_error().data(crate::sampling::error::terminal_error_data(
                detailed_message,
                error.status_code,
                error.kind,
            )),
        )
    }

    fn context_window_after_overflow(
        &self,
        cfg: &xai_grok_sampling_types::SamplingConfig,
        server_window: std::num::NonZeroU64,
    ) -> std::num::NonZeroU64 {
        let selected = std::num::NonZeroU64::new(
            self.compaction
                .context_window_selection
                .load(std::sync::atomic::Ordering::Relaxed),
        );
        let Some(selected) = selected.filter(|selected| *selected == cfg.context_window) else {
            return server_window;
        };
        if selected <= server_window {
            return selected;
        }
        self.compaction
            .context_window_selection
            .store(0, std::sync::atomic::Ordering::Relaxed);
        // Restrict catalog resolution to the active provider, so a shared slug
        // never borrows another provider's identity.
        let models = self.models_manager.models();
        let model_id = models
            .iter()
            .find(|(_, entry)| {
                entry.info.provider == cfg.provider && entry.info.has_model_id(&cfg.model)
            })
            .map(|(key, _)| acp::ModelId::new(key.clone()))
            .unwrap_or_else(|| acp::ModelId::new(cfg.model.clone()));
        let _ = self
            .notifications
            .persistence_tx
            .send(PersistenceMsg::CurrentModel {
                model_id: model_id.clone(),
                provider: cfg.provider,
                agent: crate::session::persistence::PersistedAgent::Named(
                    self.agent.borrow().definition().name.clone(),
                ),
                reasoning_effort: None,
                context_window: Some(None),
                resolved_tool_policy: None,
            });
        self.send_xai_notification_transient(XaiSessionUpdate::model_changed(
            model_id.0.to_string(),
            cfg.reasoning_effort.map(|effort| effort.to_string()),
            None,
        ));
        server_window
    }

    async fn wait_for_stream_drain(
        &self,
        request_id: &xai_grok_sampler::RequestId,
        stream_drained_rx: tokio::sync::oneshot::Receiver<()>,
        timeout_message: &'static str,
    ) -> StreamDrainOutcome {
        let outcome = stream_drain_outcome(stream_drained_rx).await;
        if outcome == StreamDrainOutcome::TimedOut {
            self.mark_stream_drain_timed_out(request_id);
            tracing::warn!("{timeout_message}");
        }
        outcome
    }

    #[cfg(test)]
    pub(crate) async fn run_turn_via_sampler(
        self: &Arc<Self>,
        request: ConversationRequest,
        codex_auth_refresh_allowed: bool,
        budget: &mut RateLimitWaitBudget,
        transient: TransientRetryState,
        mid_salvage_continuation: bool,
    ) -> Result<SamplerTurnOutcome, acp::Error> {
        self.run_turn_via_sampler_bounded(
            request,
            codex_auth_refresh_allowed,
            budget,
            transient,
            mid_salvage_continuation,
            &mut super::turn::AutoCompactionRefillGuard::default(),
        )
        .await
    }

    /// Drive one turn through the sampler, pacing a subagent's 429s via `budget`.
    pub(super) async fn run_turn_via_sampler_bounded(
        self: &Arc<Self>,
        request: ConversationRequest,
        codex_auth_refresh_allowed: bool,
        budget: &mut RateLimitWaitBudget,
        transient: TransientRetryState,
        mid_salvage_continuation: bool,
        compaction_refills: &mut super::turn::AutoCompactionRefillGuard,
    ) -> Result<SamplerTurnOutcome, acp::Error> {
        self.prepare_sampler_for_turn().await;

        if !budget.can_wait() {
            return match self.submit_turn_request(request).await {
                Ok(outcome) => Ok(outcome),
                Err(info) => {
                    self.recover_from_sampling_failure(
                        info,
                        budget,
                        transient,
                        mid_salvage_continuation,
                        codex_auth_refresh_allowed,
                        compaction_refills,
                    )
                    .await
                }
            };
        }

        loop {
            match self.submit_turn_request(request.clone()).await {
                Ok(outcome) => {
                    budget.record_submission_accepted();
                    return Ok(outcome);
                }
                Err(info) => {
                    let decision = budget.decide(&info);
                    let RateLimitWaitDecision::Wait { attempt, backoff } = decision else {
                        self.log_rate_limit_budget_spent(decision, &info);
                        return self
                            .recover_from_sampling_failure(
                                info,
                                budget,
                                transient,
                                mid_salvage_continuation,
                                codex_auth_refresh_allowed,
                                compaction_refills,
                            )
                            .await;
                    };
                    self.notify_rate_limit_wait(attempt, budget, backoff).await;
                    sleep(backoff).await;
                    self.prepare_sampler_for_turn().await;
                }
            }
        }
    }

    async fn submit_turn_request(
        self: &Arc<Self>,
        request: ConversationRequest,
    ) -> Result<SamplerTurnOutcome, xai_grok_sampler::SamplingErrorInfo> {
        let request_id = xai_grok_sampler::RequestId::random();
        let stream_drained_rx = {
            let (tx, rx) = tokio::sync::oneshot::channel();
            self.turn_stream_drained
                .lock()
                .insert(request_id.clone(), Some(tx));
            rx
        };

        let request_id_str = request_id.as_str().to_string();
        let collected = {
            let gate_span = region!("turn.sampling_gate", Parent::Inherit);
            let _permit = acquire_subagent_sampling_permit(&self.sampling_gate).await;
            gate_span.close();
            let _sampling_span = region!("turn.sampling", Parent::Inherit);
            if let Some(status_tx) = self.startup_hints.subagent_status_tx.clone() {
                let _ = status_tx.send(
                    xai_grok_tools::implementations::grok_build::task::types::SubagentStatusEvent::ProviderRequestStarted {
                        subagent_id: self.session_info.id.0.to_string(),
                    },
                );
            }
            self.sampler_handle
                .submit_and_collect_with_metadata(request_id.clone(), request)
                .await
        };
        let terminal_event_queued = collected.terminal_event_queued;
        let recovery_attempts = collected.doom_loop_recovery_attempts;
        let recovery_attempt_count = u32::try_from(recovery_attempts.len()).unwrap_or(u32::MAX);
        {
            let ownership = self.turn_stream_drained.lock();
            let counted = crate::session::doom_loop_telemetry::reconcile_request_metadata(
                &mut self.doom_loop_turn_tally.lock(),
                ownership.contains_key(&request_id),
                &request_id_str,
                &collected.doom_loop_signals,
                &recovery_attempts,
            );
            for (triggers, aborted_at_chunk) in counted {
                self.signals_handle()
                    .record_doom_loop_recovery_attempt(triggers, aborted_at_chunk);
            }
        }
        match collected.result {
            Ok((response, metrics)) => {
                let span = tracing::Span::current();
                span.record("request_id", request_id_str.as_str());
                if let Some(ttft) = metrics.time_to_first_token_ms {
                    span.record("ttft_ms", ttft as i64);
                }
                if metrics.attempts > 0 {
                    span.record("attempt", i64::from(metrics.attempts));
                }
                if terminal_event_queued {
                    let _drain_span = region!("turn.stream_drain_barrier", Parent::Inherit);
                    if self
                        .wait_for_stream_drain(
                            &request_id,
                            stream_drained_rx,
                            "stream-drain barrier timed out; proceeding to emit tool calls",
                        )
                        .await
                        == StreamDrainOutcome::Revoked
                    {
                        return Err(revoked_sampling_info());
                    }
                } else if !self.turn_stream_drained.lock().contains_key(&request_id) {
                    return Err(revoked_sampling_info());
                }

                self.record_api_request_time();
                self.signals_handle()
                    .record_inference_metrics(metrics.clone());
                let confident_triggers = self
                    .doom_loop_recovery
                    .map(|policy| policy.confident_triggers(&response.doom_loop_signals))
                    .unwrap_or_default();
                if recovery_attempt_count > 0 && !confident_triggers.is_empty() {
                    let should_record = {
                        let ownership = self.turn_stream_drained.lock();
                        if ownership.contains_key(&request_id) {
                            let mut tally = self.doom_loop_turn_tally.lock();
                            let inserted = tally.mark_accepted_request(&request_id_str);
                            if inserted {
                                tally.merge_recovery_triggers(&confident_triggers);
                            }
                            inserted
                        } else {
                            false
                        }
                    };
                    if should_record {
                        self.signals_handle()
                            .record_doom_loop_accepted_after_budget(confident_triggers);
                    }
                }
                if !terminal_event_queued {
                    self.turn_stream_drained.lock().remove(&request_id);
                }
                Ok(SamplerTurnOutcome::Response(
                    Box::new(response),
                    Box::new(metrics),
                ))
            }
            Err(rich_err) => {
                let original = xai_grok_sampler::SamplingErrorInfo::from(&rich_err);
                let outcome = if terminal_event_queued {
                    self.wait_for_stream_drain(
                        &request_id,
                        stream_drained_rx,
                        "failed-event drain barrier timed out; continuing recovery",
                    )
                    .await
                } else if self
                    .turn_stream_drained
                    .lock()
                    .remove(&request_id)
                    .is_some()
                {
                    StreamDrainOutcome::Acknowledged
                } else {
                    StreamDrainOutcome::Revoked
                };
                Err(error_after_stream_drain(outcome, original))
            }
        }
    }

    async fn recover_from_sampling_failure(
        self: &Arc<Self>,
        info: xai_grok_sampler::SamplingErrorInfo,
        budget: &RateLimitWaitBudget,
        transient: TransientRetryState,
        mid_salvage_continuation: bool,
        codex_auth_refresh_allowed: bool,
        compaction_refills: &mut super::turn::AutoCompactionRefillGuard,
    ) -> Result<SamplerTurnOutcome, acp::Error> {
        super::turn::record_failed_sample_on_turn_span(&tracing::Span::current(), info.kind);
        match self
            .handle_sampling_failure_with_recovery_policy(
                info,
                codex_auth_refresh_allowed,
                budget.attempts_used(),
                transient,
                mid_salvage_continuation,
                Some(compaction_refills),
            )
            .await?
        {
            SamplerFailureRecovery::CompactAndResubmit => {
                Ok(SamplerTurnOutcome::CompactAndResubmit)
            }
            SamplerFailureRecovery::RefreshAuthAndResubmit {
                provider,
                credential,
                store,
            } => Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                provider,
                credential,
                store,
            }),
            SamplerFailureRecovery::RetryTransient { kind, status_code } => {
                Ok(SamplerTurnOutcome::RetryTransient { kind, status_code })
            }
        }
    }

    /// Mirror the auth-retry path's `RetryState::Retrying` marker so the paced wait is observable to the client.
    async fn notify_rate_limit_wait(
        &self,
        attempt: u32,
        budget: &RateLimitWaitBudget,
        backoff: Duration,
    ) {
        tracing::debug!(
            attempt,
            delay_ms = backoff.as_millis() as u64,
            "subagent turn rate limited; waiting for sampling capacity"
        );
        xai_grok_telemetry::unified_log::info(
            "shell.turn.subagent_rate_limit_backoff",
            Some(self.session_info.id.0.as_ref()),
            Some(serde_json::json!({
                "attempt": attempt,
                "max_attempts": budget.max_attempts(),
                "delay_ms": backoff.as_millis() as u64,
            })),
        );
        let announced = Duration::from_secs(backoff.as_secs_f64().round().max(1.0) as u64);
        self.send_xai_notification(XaiSessionUpdate::RetryState(
            crate::extensions::notification::RetryState::Retrying {
                attempt,
                max_retries: budget.max_attempts(),
                reason: format!(
                    "Too many requests in flight; waiting {} before trying again",
                    human_duration(announced)
                ),
                error_type: None,
            },
        ))
        .await;
    }

    fn log_rate_limit_budget_spent(
        &self,
        decision: RateLimitWaitDecision,
        error: &xai_grok_sampler::SamplingErrorInfo,
    ) {
        let RateLimitWaitDecision::BudgetSpent { attempts, limit } = decision else {
            return;
        };
        tracing::warn!(
            attempts,
            cause = limit.as_str(),
            retry_after_secs = ?error.retry_after_secs,
            "subagent stopped waiting out rate limits; failing the turn"
        );
        xai_grok_telemetry::unified_log::warn(
            "shell.turn.subagent_rate_limit_exhausted",
            Some(self.session_info.id.0.as_ref()),
            Some(serde_json::json!({
                "attempts": attempts,
                "cause": limit.as_str(),
                "retry_after_secs": error.retry_after_secs,
                "status_code": error.status_code,
            })),
        );
    }

    pub(super) async fn update_codex_chat_credentials(
        &self,
        credentials: Option<crate::codex_auth::CodexCredentials>,
    ) -> bool {
        let mut adopted_identity = false;
        if let Some(credentials) = credentials.as_ref() {
            let Some(mut sampling_config) = self.chat_state_handle.get_sampling_config().await
            else {
                return false;
            };
            match crate::codex_auth::credentials_match_identity_anchor(
                &sampling_config.extra_headers,
                credentials,
            ) {
                Some(true) => {}
                Some(false) => {
                    let mut chat_credentials = self.chat_state_handle.get_credentials().await;
                    chat_credentials.api_key = None;
                    chat_credentials.auth_type = xai_chat_state::AuthType::SessionToken;
                    self.chat_state_handle.update_credentials(chat_credentials);
                    return false;
                }
                None => {
                    // A session started before Codex login adopts the first
                    // authenticated identity exactly once. Later account or
                    // workspace changes fail closed against this anchor.
                    crate::codex_auth::set_oauth_identity_anchor(
                        &mut sampling_config.extra_headers,
                        Some(credentials),
                    );
                    self.chat_state_handle
                        .update_sampling_config(sampling_config);
                    adopted_identity = true;
                }
            }
        }
        let mut chat_credentials = self.chat_state_handle.get_credentials().await;
        let has_access_token = credentials.is_some();
        let access_token = credentials
            .as_ref()
            .map(|credentials| credentials.access_token.clone());
        if chat_credentials.api_key != access_token
            || chat_credentials.auth_type != xai_chat_state::AuthType::SessionToken
        {
            chat_credentials.api_key = access_token;
            chat_credentials.auth_type = xai_chat_state::AuthType::SessionToken;
            self.chat_state_handle.update_credentials(chat_credentials);
        }
        if has_access_token && adopted_identity {
            let bearer_resolver = std::sync::Arc::new(
                crate::codex_auth::CodexBearerResolver::from_credentials(credentials.as_ref()),
            ) as xai_grok_sampler::SharedBearerResolver;
            let _ = self
                .notifications
                .persistence_tx
                .send(PersistenceMsg::RefreshCodexSummaryAuth { bearer_resolver });
        }
        has_access_token
    }

    /// Mirror the auth-retry path's `RetryState::Retrying` marker so the paced wait is observable to the client.

    /// Proactively refresh the auth token if near expiry.
    ///
    /// Session-token path is best-effort: on success, update credentials and
    /// return. On failure, do **not** fall through to the JWT/config.toml
    /// branch when the session gate was active — that path is for BYOK JWTs
    /// only. Falling through after a failed session refresh left hard-expired
    /// opaque tokens (External/OIDC) on the wire and guaranteed a 401.
    /// Hard-expired + failed refresh strips the chat-state seed so default
    /// headers cannot carry a dead AT. Soft failures with a still-usable
    /// (wire-valid / buffer-window) access token retain the seed; 401
    /// recovery remains the safety net for that case.
    pub(crate) async fn refresh_token_if_expired(&self) {
        let mut creds = self.chat_state_handle.get_credentials().await;
        let sampling_config = self.chat_state_handle.get_sampling_config().await;
        let provider = sampling_config
            .as_ref()
            .map(|config| config.provider)
            .unwrap_or_default();
        let (model_id, base_url) = sampling_config
            .as_ref()
            .map(|config| (config.model.as_str(), config.base_url.as_str()))
            .unwrap_or_default();
        let xai_session_gate_active = provider == xai_grok_sampling_types::ModelProvider::Xai
            && self.auth_gate(model_id, base_url).active();

        match turn_auth_refresh_route(provider, creds.auth_type, xai_session_gate_active) {
            TurnAuthRefreshRoute::CodexOAuth => {
                let credentials = match crate::codex_auth::fresh_credentials().await {
                    Ok(credentials) => credentials,
                    Err(error) => {
                        tracing::warn!(
                            %error,
                            "Codex OAuth preflight refresh failed; using isolated cached token"
                        );
                        crate::codex_auth::load_credentials().ok().flatten()
                    }
                };
                // `None` is intentional after Codex logout or an unreadable
                // auth store: it prevents the sampler's static Authorization
                // fallback from retaining any prior-provider token.
                self.update_codex_chat_credentials(credentials).await;
                return;
            }
            TurnAuthRefreshRoute::XaiSession => {
                let Some(ref am) = self.auth_manager else {
                    xai_grok_telemetry::unified_log::debug(
                        "xAI token refresh skipped: no auth manager",
                        Some(self.session_info.id.0.as_ref()),
                        None,
                    );
                    return;
                };
                if self.auth_gate(model_id, base_url).active() {
                    match am.get_valid_token().await {
                        Ok(key) => {
                            if creds.api_key.as_deref() != Some(&key) {
                                creds.api_key = Some(key);
                                self.chat_state_handle.update_credentials(creds);
                            }
                        }
                        Err(error) => {
                            let hard_expired = !am.has_usable_token();
                            // Hard-expired: strip the chat-state seed so
                            // reconstruct_full_config / static Authorization
                            // cannot keep sending a dead AT. Soft/buffer
                            // failures keep the seed (still wire-accepted).
                            if hard_expired && creds.api_key.is_some() {
                                let mut cleared = creds;
                                cleared.api_key = None;
                                self.chat_state_handle.update_credentials(cleared);
                            }
                            tracing::warn!(
                                %error,
                                hard_expired,
                                model = %model_id,
                                "auth: preflight get_valid_token failed"
                            );
                            xai_grok_telemetry::unified_log::warn(
                                "auth.preflight.refresh_failed",
                                Some(self.session_info.id.0.as_ref()),
                                Some(serde_json::json!({
                                    "error": format!("{error}"),
                                    "hard_expired": hard_expired,
                                    "model": model_id,
                                })),
                            );
                        }
                    }
                    return;
                }
            }
            TurnAuthRefreshRoute::ConfigApiKey => {}
        }
        use crate::auth::{is_jwt_expired_or_near, parse_jwt_expiration};
        const REFRESH_THRESHOLD: chrono::Duration = chrono::Duration::minutes(5);
        let creds = self.chat_state_handle.get_credentials().await;
        let current_key = creds.api_key;
        let current_model_id = self
            .chat_state_handle
            .get_sampling_config()
            .await
            .map(|c| c.model)
            .unwrap_or_default();
        if let Some(provider) = self.model_auth_provider(&current_model_id) {
            self.refresh_provider_token_pre_turn(
                &provider,
                current_key.as_deref(),
                &current_model_id,
            )
            .await;
            return;
        }
        let Some(ref key) = current_key else { return };
        if !is_jwt_expired_or_near(key, REFRESH_THRESHOLD) {
            if let Some(exp) = parse_jwt_expiration(key) {
                let remaining_secs = (exp - chrono::Utc::now()).num_seconds();
                tracing::debug!(
                    model = %current_model_id,
                    remaining_secs,
                    "JWT token valid, no refresh needed"
                );
            } else {
                tracing::debug!(
                    model = %current_model_id,
                    key_len = key.len(),
                    "Token is not a JWT, expiry-based refresh not applicable"
                );
            }
            return;
        }
        let remaining_secs =
            parse_jwt_expiration(key).map_or(0, |exp| (exp - chrono::Utc::now()).num_seconds());
        tracing::info!(
            model = %current_model_id,
            remaining_secs,
            "JWT near expiry, refreshing from config.toml"
        );
        let Some(new_key) = self.reload_api_key_from_config(&current_model_id) else {
            return; // specific failure already logged
        };
        if key == &new_key {
            tracing::warn!(
                model = %current_model_id,
                "Config.toml returned same token (not yet rotated by external process?)"
            );
            return;
        }
        let new_remaining_secs = parse_jwt_expiration(&new_key)
            .map_or(0, |exp| (exp - chrono::Utc::now()).num_seconds());
        tracing::info!(
            model = %current_model_id,
            new_remaining_secs,
            key_len = new_key.len(),
            "Refreshed API token from config.toml"
        );
        let mut creds = self.chat_state_handle.get_credentials().await;
        creds.api_key = Some(new_key);
        self.chat_state_handle.update_credentials(creds);
    }
    fn reload_api_key_from_config(&self, current_model_id: &str) -> Option<String> {
        let raw_config = crate::config::load_effective_config()
            .map_err(|e| tracing::warn!(error = %e, "Failed to reload config"))
            .ok()?;
        let config = crate::agent::config::Config::new_from_toml_cfg(&raw_config)
            .map_err(|e| tracing::warn!(error = %e, "Failed to parse reloaded config.toml"))
            .ok()?;
        let config_model = config
            .config_models
            .iter()
            .find(|(k, v)| v.model.as_deref().unwrap_or(k.as_str()) == current_model_id)
            .map(|(_, v)| v);
        let Some(model) = config_model else {
            tracing::warn!(
                model = %current_model_id,
                available = ?config.config_models.keys().collect::<Vec<_>>(),
                "Model not found in config.toml [model.*]"
            );
            return None;
        };
        let key = crate::agent::config::first_own_credential(
            model.api_key.as_deref(),
            model.env_key.as_ref(),
        );
        if key.is_none() {
            tracing::warn!(
                model = %current_model_id,
                env_key = ?model.env_key,
                "No api_key or env_key resolved for model"
            );
        }
        key
    }
    /// Propagate the model-reported token usage from a turn response into
    /// chat state, the per-prompt usage ledger, and per-turn signals.
    ///
    /// This is the only place per-turn `total_tokens` is refreshed in the
    /// post-sampler-refactor path; without it `state.total_tokens` would
    /// stay frozen at the `estimate_conversation_tokens` seed from
    /// `ChatState::new`, freezing `/context` and corrupting the resume
    /// restore that reads `meta.totalTokens` from `updates.jsonl`.
    /// Resetting `estimated_tokens_since_model = 0` here also keeps the
    /// preflight-overflow guard accurate against the next turn's
    /// tool-result deltas.
    pub(crate) fn record_response_token_usage(
        &self,
        response: &ConversationResponse,
        api_duration_ms: Option<u64>,
    ) {
        if let Some(ref u) = response.usage {
            self.tool_context
                .record_task_model_output(u64::from(u.completion_tokens));
            self.chat_state_handle
                .record_token_usage(u64::from(u.total_tokens));
            self.chat_state_handle.record_last_turn_usage(u.clone());
            self.chat_state_handle.record_model_call_usage(
                response.assistant().and_then(|a| a.model_id.clone()),
                u.clone(),
                api_duration_ms,
                response.cost_usd_ticks,
            );
            self.signals_handle()
                .record_token_usage(u.completion_tokens, u.reasoning_tokens);
        } else if self.tool_context.task_output_token_budget.is_some() {
            self.tool_context.fail_task_output_usage_closed();
            self.chat_state_handle
                .mark_usage_incomplete_nowait(true, true);
        } else if self.tool_context.sampler_retry_only_before_output {
            self.chat_state_handle
                .mark_usage_incomplete_nowait(true, true);
        }
    }

    /// Persist one response's items without re-estimating model output when provider usage already includes it.
    pub(super) async fn record_response_items(
        &self,
        items: Vec<ConversationItem>,
        usage_reported: bool,
    ) {
        for item in items {
            match item {
                ConversationItem::Assistant(_) => {
                    self.record_assistant_response(item, usage_reported).await;
                }
                _ if usage_reported => self.chat_state_handle.push_model_output(item),
                _ => self.chat_state_handle.push_tool_result(item),
            }
        }
    }

    pub(super) async fn record_assistant_response(
        &self,
        assistant_item: ConversationItem,
        usage_reported: bool,
    ) {
        self.signals_handle().record_assistant_message();
        if let ConversationItem::Assistant(ref a) = assistant_item {
            tracing::info!(model_id = ?a.model_id, "DEBUG record_assistant_response model_id");
        }
        if let ConversationItem::Assistant(ref a) = assistant_item
            && let Some(first_call) = a.tool_calls.first()
        {
            tracing::info!("Assistant requested tool call: {}", first_call.id);
        }

        if usage_reported {
            self.chat_state_handle
                .push_assistant_response(assistant_item);
        } else {
            self.chat_state_handle
                .push_unreported_model_output(assistant_item);
        }
    }
}

fn session_codex_multi_agent_v2(model_supports_policy: bool, session_policy_enabled: bool) -> bool {
    model_supports_policy && session_policy_enabled
}

#[cfg(test)]
mod image_tool_provider_tests {
    use super::{
        ToolAuthRefreshRoute, image_tool_allowed_for_provider, tool_auth_refresh_route_for_provider,
    };
    use crate::agent::config::ImageGenerationProvider;
    use xai_grok_sampling_types::ModelProvider;

    #[test]
    fn grok_stays_xai_only_while_openai_is_explicitly_cross_provider() {
        assert!(image_tool_allowed_for_provider(
            Some(ImageGenerationProvider::Grok),
            ModelProvider::Xai,
        ));
        assert!(!image_tool_allowed_for_provider(
            Some(ImageGenerationProvider::Grok),
            ModelProvider::Codex,
        ));
        assert!(image_tool_allowed_for_provider(
            Some(ImageGenerationProvider::OpenAi),
            ModelProvider::Codex,
        ));
        assert!(image_tool_allowed_for_provider(
            Some(ImageGenerationProvider::OpenAi),
            ModelProvider::Xai,
        ));
        assert!(!image_tool_allowed_for_provider(None, ModelProvider::Xai));
    }

    #[test]
    fn openai_image_401s_refresh_only_codex_auth() {
        assert_eq!(
            tool_auth_refresh_route_for_provider(
                "image_gen",
                Some(ImageGenerationProvider::OpenAi),
            ),
            ToolAuthRefreshRoute::CodexOAuth,
        );
        assert_eq!(
            tool_auth_refresh_route_for_provider("image_edit", Some(ImageGenerationProvider::Grok)),
            ToolAuthRefreshRoute::XaiSession,
        );
        assert_eq!(
            tool_auth_refresh_route_for_provider(
                "web_search",
                Some(ImageGenerationProvider::OpenAi)
            ),
            ToolAuthRefreshRoute::XaiSession,
        );
    }
}

#[cfg(test)]
mod loopback_trust_tests {
    use super::{
        trust_loopback_session_auth_for_tests, trust_loopback_session_auth_for_tests_enabled,
    };

    #[test]
    fn nested_enables_survive_partial_disable() {
        // Other parallel tests may already hold permits; assert nesting only.
        let before = trust_loopback_session_auth_for_tests_enabled();
        trust_loopback_session_auth_for_tests(true);
        trust_loopback_session_auth_for_tests(true);
        assert!(trust_loopback_session_auth_for_tests_enabled());
        trust_loopback_session_auth_for_tests(false);
        assert!(
            trust_loopback_session_auth_for_tests_enabled(),
            "first Drop must not clear a still-active nested enable"
        );
        trust_loopback_session_auth_for_tests(false);
        assert_eq!(trust_loopback_session_auth_for_tests_enabled(), before);
    }
}

#[cfg(test)]
mod multi_agent_policy_tests {
    use super::session_codex_multi_agent_v2;

    #[test]
    fn flat_child_cannot_reenable_codex_multi_agent_policy() {
        assert!(session_codex_multi_agent_v2(true, true));
        assert!(!session_codex_multi_agent_v2(true, false));
        assert!(!session_codex_multi_agent_v2(false, true));
    }
}

#[cfg(test)]
mod auxiliary_model_policy_tests {
    use super::*;
    use xai_grok_sampling_types::{ModelProvider, ReasoningEffort};

    #[test]
    fn title_model_selection_does_not_inherit_recap_or_memory() {
        let selection = |call_override, title| {
            auxiliary_model_selection(
                AuxiliaryModelPurpose::TitleRefresh,
                call_override,
                Some("recap-model".into()),
                Some("memory-model".into()),
                title,
            )
        };
        assert_eq!(
            selection(None, Some("title-model".into())),
            Some("title-model".into())
        );
        assert_eq!(selection(None, None), None);
        assert_eq!(selection(Some("  "), None), None);
        assert_eq!(
            selection(Some(" override "), Some("title-model".into())),
            Some("override".into())
        );
    }

    #[test]
    fn automatic_helpers_stay_provider_local() {
        assert_eq!(
            automatic_auxiliary_model(ModelProvider::Codex),
            Some("gpt-5.6-terra")
        );
        assert_eq!(automatic_auxiliary_model(ModelProvider::Xai), None);
    }

    #[test]
    fn turn_summary_does_not_inherit_other_auxiliary_overrides() {
        assert_eq!(
            auxiliary_model_selection(
                AuxiliaryModelPurpose::TurnSummary,
                None,
                Some("recap-model".into()),
                Some("memory-model".into()),
                Some("title-model".into()),
            ),
            None
        );
        assert_eq!(
            auxiliary_model_selection(
                AuxiliaryModelPurpose::TurnSummary,
                Some("summary-model"),
                None,
                None,
                None,
            ),
            Some("summary-model".into())
        );
    }

    #[test]
    fn auxiliary_remote_model_cannot_cross_provider() {
        assert!(!auxiliary_route_allowed(
            true,
            false,
            ModelProvider::Xai,
            ModelProvider::Codex
        ));
        assert!(auxiliary_route_allowed(
            true,
            false,
            ModelProvider::Codex,
            ModelProvider::Codex
        ));
        assert!(auxiliary_route_allowed(
            true,
            true,
            ModelProvider::Xai,
            ModelProvider::Codex
        ));
        assert!(!auxiliary_route_allowed(
            false,
            true,
            ModelProvider::Xai,
            ModelProvider::Codex
        ));
    }

    #[test]
    fn auxiliary_reasoning_is_provider_appropriate_and_capability_gated() {
        assert_eq!(
            auxiliary_reasoning_effort(ModelProvider::Codex, true, Some(ReasoningEffort::High)),
            Some(ReasoningEffort::Medium)
        );
        assert_eq!(
            auxiliary_reasoning_effort(ModelProvider::Xai, true, Some(ReasoningEffort::High)),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            auxiliary_reasoning_effort(ModelProvider::Kimi, true, Some(ReasoningEffort::Max)),
            Some(ReasoningEffort::Max)
        );
        assert_eq!(
            auxiliary_reasoning_effort(ModelProvider::Wafer, true, Some(ReasoningEffort::High)),
            Some(ReasoningEffort::High)
        );
        assert_eq!(
            auxiliary_reasoning_effort(ModelProvider::Codex, false, Some(ReasoningEffort::High),),
            None
        );
        assert_eq!(
            auxiliary_reasoning_effort(ModelProvider::Kimi, false, Some(ReasoningEffort::Max)),
            None
        );
    }
}

/// Per-tool precedence: a non-empty `over` wins, else the non-empty `seed`.
fn prefer_non_empty<T>(
    over: Option<T>,
    seed: Option<T>,
    is_empty: impl Fn(&T) -> bool,
) -> Option<T> {
    over.filter(|o| !is_empty(o))
        .or_else(|| seed.filter(|s| !is_empty(s)))
}
/// The cutoff a subagent inherits: a non-empty per-turn `base` wins per tool, else the `seed`.
fn resolve_configured_cutoff(
    seed: Option<xai_grok_sampling_types::ToolOverrides>,
    base: Option<&xai_grok_sampling_types::ToolOverrides>,
) -> xai_grok_sampling_types::ToolOverrides {
    use xai_grok_sampling_types::{ToolOverrides, WebSearchOptions, XSearchOptions};
    let ToolOverrides {
        x_search: seed_x,
        web_search: seed_w,
    } = seed.unwrap_or_default();
    let (over_x, over_w) =
        base.map_or((None, None), |b| (b.x_search.clone(), b.web_search.clone()));
    ToolOverrides {
        x_search: prefer_non_empty(over_x, seed_x, XSearchOptions::is_empty),
        web_search: prefer_non_empty(over_w, seed_w, WebSearchOptions::is_empty),
    }
}
#[cfg(test)]
mod configured_cutoff_tests {
    use xai_grok_sampling_types::{
        SearchDateBound, ToolOverrides, WebSearchOptions, XSearchOptions,
    };
    fn x_cut(to: &str) -> XSearchOptions {
        XSearchOptions {
            date_bound: Some(SearchDateBound::new(None, Some(to.into())).unwrap()),
        }
    }
    #[test]
    fn seed_only_is_inherited_without_a_per_turn_update() {
        let seed = ToolOverrides {
            x_search: Some(x_cut("2020-01-01")),
            web_search: None,
        };
        assert_eq!(
            super::resolve_configured_cutoff(Some(seed.clone()), None),
            seed
        );
    }
    #[test]
    fn non_empty_base_wins_per_tool_and_empty_reverts_to_seed() {
        let seed = ToolOverrides {
            x_search: Some(x_cut("2020-01-01")),
            web_search: Some(WebSearchOptions {
                allowed_domains: Some(vec!["x.com".into()]),
                excluded_domains: None,
            }),
        };
        let base = ToolOverrides {
            x_search: Some(x_cut("2019-06-01")),
            web_search: Some(WebSearchOptions {
                allowed_domains: Some(vec![]),
                excluded_domains: None,
            }),
        };
        let got = super::resolve_configured_cutoff(Some(seed.clone()), Some(&base));
        assert_eq!(got.x_search, Some(x_cut("2019-06-01")));
        assert_eq!(got.web_search, seed.web_search);
    }
    /// The contamination invariant: `resolve_configured_cutoff` (inheritance) must resolve the same
    /// bound the wire/echo path (`apply_tool_overrides`) does for the same seed and per-turn base.
    /// Two independent precedence implementations, so drift on the inherited boundary fails CI.
    #[test]
    fn inherited_cutoff_agrees_with_the_wire_echo() {
        use xai_grok_sampling_types::{HostedTool, apply_tool_overrides};
        let web = WebSearchOptions {
            allowed_domains: Some(vec!["x.com".into()]),
            excluded_domains: None,
        };
        let cases = [
            (
                Some(ToolOverrides {
                    x_search: Some(x_cut("2020-01-01")),
                    web_search: None,
                }),
                None,
            ),
            (
                Some(ToolOverrides {
                    x_search: Some(x_cut("2020-01-01")),
                    web_search: Some(web.clone()),
                }),
                Some(ToolOverrides {
                    x_search: Some(x_cut("2019-06-01")),
                    web_search: None,
                }),
            ),
            (
                None,
                Some(ToolOverrides {
                    x_search: Some(x_cut("2018-01-01")),
                    web_search: Some(web.clone()),
                }),
            ),
        ];
        for (seed, base) in cases {
            let mut tools = vec![
                HostedTool::WebSearch { options: None },
                HostedTool::XSearch { options: None },
            ];
            apply_tool_overrides(&mut tools, seed.as_ref());
            let wire_echo = apply_tool_overrides(&mut tools, base.as_ref());
            let inherited = super::resolve_configured_cutoff(seed.clone(), base.as_ref());
            assert_eq!(wire_echo, inherited, "seed={seed:?} base={base:?}");
        }
    }
}

#[cfg(test)]
mod overflow_window_tests {
    use super::overflow_context_window;
    use std::num::NonZeroU64;

    #[test]
    fn reported_window_wins_and_missing_or_zero_falls_back_to_active_route() {
        let configured = NonZeroU64::new(100_000);
        assert_eq!(
            overflow_context_window(Some(50_000), configured)
                .unwrap()
                .get(),
            50_000
        );
        assert_eq!(
            overflow_context_window(None, configured).unwrap().get(),
            100_000
        );
        assert_eq!(
            overflow_context_window(Some(0), configured).unwrap().get(),
            100_000
        );
        assert!(overflow_context_window(Some(0), None).is_none());
    }
}

#[cfg(test)]
#[path = "sampler_turn_tests.rs"]
mod recovery_tests;

#[cfg(test)]
mod stream_drain_tests {
    use super::{StreamDrainOutcome, error_after_stream_drain, stream_drain_outcome};

    #[tokio::test(start_paused = true)]
    async fn acknowledged_barrier_is_distinct_from_revocation() {
        let (tx, rx) = tokio::sync::oneshot::channel();
        tx.send(()).expect("receiver stays live");
        assert_eq!(
            stream_drain_outcome(rx).await,
            StreamDrainOutcome::Acknowledged
        );

        let (tx, rx) = tokio::sync::oneshot::channel();
        drop(tx);
        assert_eq!(stream_drain_outcome(rx).await, StreamDrainOutcome::Revoked);
    }

    #[tokio::test(start_paused = true)]
    async fn live_stalled_barrier_times_out() {
        let (_tx, rx) = tokio::sync::oneshot::channel();
        assert_eq!(stream_drain_outcome(rx).await, StreamDrainOutcome::TimedOut);
    }

    #[test]
    fn failed_drain_revocation_supersedes_original_error() {
        let original = xai_grok_sampler::SamplingErrorInfo {
            kind: xai_grok_sampler::SamplingErrorKind::RateLimited,
            status_code: Some(429),
            message: "original sampling failure".to_string(),
            is_retryable: true,
            retry_after_secs: Some(1),
            should_retry: None,
            error_code: None,
            model_metadata: None,
            empty_response_context: None,
            doom_loop_triggers: None,
            doom_loop_aborted_at_chunk: None,
            credential: xai_grok_sampling_types::SentCredential::Unknown,
        };
        let result = error_after_stream_drain(StreamDrainOutcome::Revoked, original);
        assert_eq!(
            result.message,
            "sampling result revoked by turn cancellation or rewind"
        );
        assert!(!result.is_retryable);
    }
}

async fn acquire_subagent_sampling_permit(
    gate: &Option<Arc<tokio::sync::Semaphore>>,
) -> Option<tokio::sync::OwnedSemaphorePermit> {
    let semaphore = gate.as_ref()?;
    semaphore.clone().acquire_owned().await.ok()
}
