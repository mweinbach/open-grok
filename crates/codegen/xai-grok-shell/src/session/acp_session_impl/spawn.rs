//! Session bring-up concern for `acp_session`: `spawn_session_actor`, the
//! per-session OS thread (`SessionThread` / `spawn_session_on_thread`), and
//! the MCP auto-restart wiring (`SessionRestartActions`).
#![allow(clippy::items_after_test_module)]
use super::*;
use crate::agent::models::task_model_policy::{LatchedTaskModelSelection, TaskModelPolicyInputs};
use crate::remote::DEFAULT_CONTEXT_WINDOW;
use tracing::Instrument;

fn subagent_sampler_rate_limit_threshold(is_subagent: bool, pacer_max_attempts: u32) -> u32 {
    if is_subagent && pacer_max_attempts > 0 {
        xai_grok_sampler::RATE_LIMIT_RETRY_DISABLED
    } else {
        xai_grok_sampler::RATE_LIMIT_RETRY_THRESHOLD
    }
}

/// Choose the endpoint and static credential used for memory embeddings.
/// ChatGPT Codex credentials are never reused for xAI embeddings: a Codex
/// session uses an independently resolved xAI route, or the configured xAI
/// endpoint with no static key so the live xAI key provider can resolve one.
fn select_memory_embedding_route(
    active: &SamplingConfig,
    resolved_xai: Option<&xai_grok_sampler::SamplerConfig>,
    default_xai_base_url: &str,
) -> (String, Option<String>) {
    if let Some(route) = resolved_xai
        && route.provider == xai_grok_sampling_types::ModelProvider::Xai
    {
        return (route.base_url.clone(), route.api_key.clone());
    }
    if active.provider == xai_grok_sampling_types::ModelProvider::Xai
        && crate::util::is_xai_api_bearer_url(&active.base_url)
    {
        return (active.base_url.clone(), active.api_key.clone());
    }
    (default_xai_base_url.to_owned(), None)
}

fn memory_embedding_uses_live_xai_auth(
    base_url: &str,
    route_key: Option<&str>,
    xai_auth_key: Option<&str>,
) -> bool {
    crate::util::is_xai_api_bearer_url(base_url)
        && xai_auth_key.is_some_and(|xai_key| route_key.is_none_or(|key| key == xai_key))
}

fn initial_model_persistence_message(
    persist: bool,
    model_id: acp::ModelId,
    provider: xai_grok_sampling_types::ModelProvider,
    reasoning_effort: Option<xai_grok_sampling_types::ReasoningEffort>,
    agent_name: String,
    resolved_tool_policy: crate::session::tool_surface::ResolvedToolPolicy,
) -> Option<PersistenceMsg> {
    persist.then(|| PersistenceMsg::CurrentModel {
        model_id,
        provider,
        agent: crate::session::persistence::PersistedAgent::Named(agent_name),
        reasoning_effort: Some(reasoning_effort),
        context_window: None,
        resolved_tool_policy: Some(resolved_tool_policy),
    })
}

struct SpawnStep {
    span: tracing::span::EnteredSpan,
    _timer: xai_grok_telemetry::instrumentation::InstrumentationTimer,
}
impl SpawnStep {
    fn record<V: tracing::field::Value>(&self, field: &'static str, value: V) {
        self.span.record(field, value);
    }
}
/// Sync-only: the returned guard enters its span for the whole scope, so never hold a `SpawnStep` across an `.await`.
/// Reads `is_active()` once (via [`spawn_await_step!`]) so the timer and span cannot pick opposite prefixes.
/// An awaiting step uses [`spawn_await_step!`] instead.
macro_rules! spawn_step {
    ($step:literal $(, $field:ident = $value:expr)* $(,)?) => {{
        let (timer, span) = spawn_await_step!($step $(, $field = $value)*);
        SpawnStep {
            _timer: timer,
            span: span.entered(),
        }
    }};
}
/// Awaiting counterpart of [`spawn_step!`]: the step's timer and span from one literal, so the two names
/// cannot drift. `.instrument(span)` the future, then drop the timer once it resolves.
macro_rules! spawn_await_step {
    ($step:literal $(, $field:ident = $value:expr)* $(,)?) => {
        xai_grok_telemetry::startup_step_grouped!("spawn_actor", $step $(, $field = $value)*)
    };
}

/// Partition CLI `--allow` rules under the pin: blanket catch-all allows
/// (`Allow(Any)` `*` / `**`, plus bare/match-all Bash/MCP/WebFetch grants — see
/// `resolution::is_catchall_allow`) substitute for the blocked `--yolo`, so drop them when
/// `policy_block` is set; keep everything else (and everything without a pin).
/// Pure (no I/O) so the wiring is unit-testable; the caller surfaces `dropped`.
fn drop_cli_catchall_allows(
    rules: Vec<xai_grok_workspace::permission::types::PermissionRule>,
    policy_block: Option<&'static str>,
) -> (
    Vec<xai_grok_workspace::permission::types::PermissionRule>,
    Vec<xai_grok_workspace::permission::types::PermissionRule>,
) {
    if policy_block.is_none() {
        return (rules, Vec::new());
    }
    let mut kept = Vec::with_capacity(rules.len());
    let mut dropped = Vec::new();
    for rule in rules {
        if xai_grok_workspace::permission::resolution::is_catchall_allow(&rule) {
            dropped.push(rule);
        } else {
            kept.push(rule);
        }
    }
    (kept, dropped)
}

/// Prefer the model-resolved config; the separate argument remains for legacy spawn call sites.
fn session_max_retries_source(
    sampling_config_max_retries: Option<u32>,
    spawn_max_retries: Option<u32>,
) -> Option<u32> {
    sampling_config_max_retries.or(spawn_max_retries)
}

/// Build the per-session current-thread tokio runtime.
///
/// Construction acquires fds (epoll/kqueue, waker) and fails with
/// `EMFILE`/`EAGAIN` under resource pressure. Cap only — pre-warm is
/// process-lifetime (`xai_tty_utils::runtime`).
pub(crate) fn build_session_runtime() -> std::io::Result<tokio::runtime::Runtime> {
    let mut builder = tokio::runtime::Builder::new_current_thread();
    xai_tty_utils::runtime::apply_blocking_pool(builder.enable_all()).build()
}

/// Building the session runtime under fd exhaustion must return `Err`, never
/// panic (under `panic=abort` a panic kills every live session).
#[cfg(all(test, unix))]
#[path = "spawn_runtime_containment_tests.rs"]
mod runtime_containment_tests;

#[cfg(test)]
mod cli_catchall_drop_tests {
    use agent_client_protocol::ModelId;

    use super::{
        drop_cli_catchall_allows, initial_model_persistence_message,
        memory_embedding_uses_live_xai_auth, select_memory_embedding_route,
        subagent_sampler_rate_limit_threshold,
    };
    use crate::session::persistence::PersistenceMsg;
    use xai_grok_workspace::permission::resolution::YOLO_PIN_REASON_REQUIREMENTS;
    use xai_grok_workspace::permission::rules::parse_permission_rule;
    use xai_grok_workspace::permission::types::{PermissionRule, RuleAction, ToolFilter};
    fn allow(rule: &str) -> PermissionRule {
        parse_permission_rule(rule, RuleAction::Allow).expect("rule parses")
    }
    #[test]
    fn main_session_always_keeps_sampler_retry() {
        for pacer_max_attempts in [0, 1, 10] {
            assert_eq!(
                subagent_sampler_rate_limit_threshold(false, pacer_max_attempts),
                xai_grok_sampler::RATE_LIMIT_RETRY_THRESHOLD
            );
        }
    }
    #[test]
    fn subagent_with_disabled_pacer_falls_back_to_sampler_retry() {
        assert_eq!(
            subagent_sampler_rate_limit_threshold(true, 0),
            xai_grok_sampler::RATE_LIMIT_RETRY_THRESHOLD
        );
    }
    #[test]
    fn subagent_with_active_pacer_disables_sampler_retry() {
        assert_eq!(
            subagent_sampler_rate_limit_threshold(true, 1),
            xai_grok_sampler::RATE_LIMIT_RETRY_DISABLED
        );
    }
    /// Under the pin, CLI catch-all `--allow` rules (`*`, `**`) are dropped while
    /// a scoped rule (`Bash(touch *)`) survives.
    #[test]
    fn pin_drops_cli_catchalls_keeps_scoped() {
        let rules = vec![allow("*"), allow("Bash(touch *)"), allow("**")];
        let (kept, dropped) = drop_cli_catchall_allows(rules, Some(YOLO_PIN_REASON_REQUIREMENTS));
        assert_eq!(kept.len(), 1, "only the scoped Bash rule survives");
        assert_eq!(kept[0].tool, ToolFilter::Bash);
        assert_eq!(dropped.len(), 2, "both catch-alls are dropped");
    }
    /// Without the pin nothing is dropped, even catch-alls.
    #[test]
    fn no_pin_keeps_everything() {
        let rules = vec![allow("*"), allow("Bash(touch *)"), allow("**")];
        let (kept, dropped) = drop_cli_catchall_allows(rules, None);
        assert_eq!(kept.len(), 3);
        assert!(dropped.is_empty());
    }

    #[test]
    fn resumed_session_defers_initial_model_persistence_until_final_selection() {
        let provider = xai_grok_sampling_types::ModelProvider::Xai;
        let backend = xai_grok_sampling_types::ApiBackend::Responses;
        let reasoning_effort = Some(xai_grok_sampling_types::ReasoningEffort::High);
        let policy = crate::session::tool_surface::ResolvedToolPolicy::for_route(
            crate::agent::config::ResolvedToolMode {
                mode: xai_grok_sampling_types::ToolMode::CodeMode,
                source: crate::agent::config::ToolModeSource::UserPreference,
            },
            provider,
            &backend,
        )
        .expect("xAI Responses supports mixed Code Mode");

        assert!(
            initial_model_persistence_message(
                false,
                ModelId::new("grok-resume"),
                provider,
                reasoning_effort,
                "grok-build".to_string(),
                policy,
            )
            .is_none(),
            "cold resume must not persist the provisional startup route"
        );
        assert!(matches!(
            initial_model_persistence_message(
                true,
                ModelId::new("grok-new"),
                provider,
                reasoning_effort,
                "grok-build".to_string(),
                policy,
            ),
            Some(PersistenceMsg::CurrentModel {
                resolved_tool_policy: Some(saved),
                ..
            }) if saved == policy
        ));
    }
    /// FIX 2: a bare `--allow Bash` and a `?*` Bash pattern are `--yolo`
    /// substitutes on the freeform-execution dimension, so the pin drops them
    /// while a scoped `Bash(git *)` survives.
    #[test]
    fn pin_drops_cli_bare_and_prefix_bash_keeps_scoped() {
        let rules = vec![
            allow("Bash"),        // bare {Allow, Bash, None}
            allow("Bash(?*)"),    // prefix-regime catch-all
            allow("Bash(git *)"), // scoped — survives
        ];
        let (kept, dropped) = drop_cli_catchall_allows(rules, Some(YOLO_PIN_REASON_REQUIREMENTS));
        assert_eq!(kept.len(), 1, "only the scoped Bash rule survives");
        assert_eq!(kept[0].pattern.as_deref(), Some("git *"));
        assert_eq!(dropped.len(), 2, "bare Bash and ?* are dropped");
        let rules = vec![allow("Bash"), allow("Bash(?*)"), allow("Bash(git *)")];
        let (kept, dropped) = drop_cli_catchall_allows(rules, None);
        assert_eq!(kept.len(), 3);
        assert!(dropped.is_empty());
    }

    #[test]
    fn codex_memory_embeddings_use_an_independent_xai_route() {
        let active = xai_grok_sampler::SamplerConfig {
            provider: xai_grok_sampling_types::ModelProvider::Codex,
            base_url: "https://chatgpt.com/backend-api/codex".into(),
            api_key: Some("codex-token-must-not-cross".into()),
            ..Default::default()
        };
        let xai = xai_grok_sampler::SamplerConfig {
            provider: xai_grok_sampling_types::ModelProvider::Xai,
            base_url: "https://api.x.ai/v1".into(),
            api_key: Some("xai-token".into()),
            ..Default::default()
        };

        let (base_url, api_key) =
            select_memory_embedding_route(&active, Some(&xai), "https://fallback.x.ai/v1");
        assert_eq!(base_url, "https://api.x.ai/v1");
        assert_eq!(api_key.as_deref(), Some("xai-token"));

        let (base_url, api_key) =
            select_memory_embedding_route(&active, None, "https://fallback.x.ai/v1");
        assert_eq!(base_url, "https://fallback.x.ai/v1");
        assert_eq!(api_key, None, "Codex token must never become an xAI key");
    }

    #[test]
    fn custom_embedding_routes_keep_their_own_credential() {
        assert!(!memory_embedding_uses_live_xai_auth(
            "https://embeddings.example.test/v1",
            Some("byok-key"),
            Some("xai-session-key"),
        ));
        assert!(!memory_embedding_uses_live_xai_auth(
            "https://api.x.ai/v1",
            Some("deployment-key"),
            Some("xai-session-key"),
        ));
        assert!(memory_embedding_uses_live_xai_auth(
            "https://api.x.ai/v1",
            Some("xai-session-key"),
            Some("xai-session-key"),
        ));

        let active_custom = xai_grok_sampler::SamplerConfig {
            provider: xai_grok_sampling_types::ModelProvider::Xai,
            base_url: "https://custom.example.test/v1".into(),
            api_key: Some("ambiguous-active-key".into()),
            ..Default::default()
        };
        let (base_url, api_key) =
            select_memory_embedding_route(&active_custom, None, "https://api.x.ai/v1");
        assert_eq!(base_url, "https://api.x.ai/v1");
        assert_eq!(api_key, None);
    }
}
/// Spawns a session actor and returns the session handle plus a receiver for permission events.
///
/// The permission events receiver should be used to collect telemetry about permission
/// decisions (YOLO mode, user accept/reject, etc.) for upload to GCS.
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(
    name = "session.spawn",
    skip_all,
    fields(
        session_id = %session_info.id.0,
        client_type = ?client_type,
        start_type = if
        initial_prompt_texts.is_empty(){"new"}else{"resumed"},
    ),
)]
pub(crate) async fn spawn_session_actor(
    session_info: SessionInfo,
    session_bus_client: crate::session_bus::SessionBusClient,
    gateway: GatewaySender,
    sampling_config: SamplingConfig,
    credentials: xai_chat_state::Credentials,
    auth_method_id: crate::agent::auth_method::SharedAuthMethodId,
    auth_manager: Option<Arc<AuthManager>>,
    attribution_callback: Option<xai_grok_sampler::SharedAttributionCallback>,
    mut tool_context: ToolContext,
    mcp_servers: Vec<acp::McpServer>,
    initial_client_mcp_servers: Vec<acp::McpServer>,
    mcp_meta_config_map: McpMetaConfigMap,
    parent_mcp_pool: Option<crate::session::mcp_servers::SharedMcpPool>,
    acp_mcp_servers: Vec<crate::session::mcp_servers::AcpServerEntry>,
    support_permission: bool,
    telemetry_enabled: bool,
    auto_update: Option<bool>,
    persistence: PersistenceHandle,
    mut conversation: Vec<ConversationItem>,
    rewind_points_path: Option<std::path::PathBuf>,
    initial_last_compaction: Option<usize>,
    initial_prompt_texts: Vec<String>,
    fs_notify_config: Option<ClientFsConfig>,
    initial_total_tokens: u64,
    mut startup_hints: StartupHints,
    client_type: ClientType,
    auto_compact_threshold_percent: u8,
    system_prompt_label: String,
    compaction_mode: xai_chat_state::CompactionMode,
    compaction_verbatim_input: bool,
    long_reasoning_reminder: crate::session::long_reasoning_reminder::LongReasoningReminder,
    compaction_tool_choice: crate::util::config::CompactionToolChoice,
    two_pass_enabled: bool,
    remote_compaction_v2: bool,
    buffering_settings: Option<BufferingSettings>,
    origin_client: Option<crate::http::OriginClientInfo>,
    codebase_indexes: std::sync::Arc<parking_lot::Mutex<CodebaseIndexManager>>,
    code_nav_enabled: bool,
    fs_watch_caps: fs_watch::FsWatchCapabilities,
    feedback_proxy_url: Option<String>,
    feedback_user_token: Option<String>,
    feedback_alpha_test_key: Option<String>,
    deployment_key: Option<String>,
    client_terminal_capable: bool,
    client_fs_capable: bool,
    gateway_enabled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    agent_definition: AgentDefinition,
    tool_mode_preference: Option<crate::agent::config::ToolModePreference>,
    resolved_tool_policy_override: Option<crate::session::tool_surface::ResolvedToolPolicy>,
    persist_initial_model: bool,
    session_default_agent_profile: Option<String>,
    skills_config: SkillsConfig,
    preloaded_skills: Option<Vec<xai_grok_tools::implementations::skills::types::SkillInfo>>,
    compat: CompatConfig,
    incremental_bash_output: bool,
    persisted_signals: Option<crate::session::signals::SessionSignals>,
    persisted_plan_mode: Option<crate::session::plan_mode::PlanModeSnapshot>,
    persisted_goal_mode: Option<crate::session::goal_tracker::GoalOrchestration>,
    persisted_workflow_runs: Vec<crate::session::workflow::store::RestoredWorkflowRun>,
    persisted_announcement_state: Option<crate::session::announcement_state::AnnouncementState>,
    memory_config: Option<crate::config::MemoryConfig>,
    loc_tracking_enabled: bool,
    feedback_flags: crate::session::feedback_manager::FeedbackFlags,
    managed_mcp_handle: crate::session::managed_mcp::ManagedMcpStateHandle,
    managed_mcp_proxy_base_url: String,
    session_model_id: acp::ModelId,
    session_yolo_mode: bool,
    session_auto_mode: bool,
    session_swarm_mode: bool,
    session_client_identifier: Option<String>,
    inference_idle_timeout_secs: u64,
    max_retries: Option<u32>,
    web_search_config: crate::agent::config::PreparedWebSearchConfig,
    web_fetch_config: xai_grok_tools::implementations::grok_build::web_fetch::WebFetchConfig,
    image_gen_config: xai_grok_tools::implementations::grok_build::image_gen::ImageGenConfig,
    video_gen_config: xai_grok_tools::implementations::grok_build::video_gen::VideoGenConfig,
    app_builder_deployer_config: xai_grok_tools::implementations::grok_build::deploy_app::AppBuilderDeployerConfig,
    write_file_enabled: bool,
    goal_enabled: bool,
    background_workflows_enabled: bool,
    subagents_enabled: bool,
    subagents_max_depth: u32,
    workflow_max_concurrent_agents: usize,
    ask_user_question_enabled: bool,
    client_hooks: crate::extensions::hooks::ClientHooks,
    prompt_display_cwd: Option<String>,
    subagent_toggle: std::collections::HashMap<String, bool>,
    persona_summaries: Vec<String>,
    prompt_audience: xai_grok_agent::prompt::context::PromptAudience,
    role_instructions: Option<String>,
    persona_instructions: Option<String>,
    disable_web_search: bool,
    backend_tools_enabled: bool,
    respect_gitignore: bool,
    path_not_found_hints: bool,
    tool_params_json: crate::session::agent_rebuild::ResolvedToolParamsJson,
    plugin_registry: Option<std::sync::Arc<xai_grok_agent::plugins::PluginRegistry>>,
    plugin_registry_handle: Option<xai_grok_agent::plugins::SharedPluginRegistryHandle>,
    models_manager: crate::agent::models::ModelsManager,
    inherited_permission_handle: Option<xai_grok_workspace::permission::PermissionHandle>,
    api_key_provider: Option<xai_grok_tools::types::SharedApiKeyProvider>,
    image_description_model: String,
    hook_registry_override: Option<std::sync::Arc<xai_grok_hooks::discovery::HookRegistry>>,
    workspace_ops: xai_grok_workspace::WorkspaceOps,
    cli_permission_rules: Vec<xai_grok_workspace::permission::types::PermissionRule>,
    todo_gate: bool,
    remote_settings: Option<crate::util::config::RemoteSettings>,
    laziness_debug_log: Option<std::path::PathBuf>,
    parent_terminal_backend: Option<
        std::sync::Arc<dyn xai_grok_tools::computer::types::TerminalBackend>,
    >,
    parent_scheduler_handle: Option<
        xai_grok_tools::implementations::grok_build::scheduler::types::SchedulerHandle,
    >,
    max_turns: Option<usize>,
    forked_tool_override: Option<Vec<ToolSpec>>,
    subagent_model_inheritance: crate::agent::config::Resolved<bool>,
    is_chat_kind: bool,
    sampling_gate: Option<Arc<tokio::sync::Semaphore>>,
) -> Result<
    (
        SessionHandle,
        mpsc::UnboundedReceiver<PermissionEvent>,
        String,
        tokio::sync::oneshot::Receiver<()>,
    ),
    xai_grok_agent::AgentBuildError,
> {
    if max_turns == Some(0) {
        return Err(xai_grok_agent::AgentBuildError::InvalidConfig(
            "max_turns must be greater than 0".to_string(),
        ));
    }
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let mut mcp_servers = mcp_servers;
    if !startup_hints.is_subagent {
        crate::session::agent_mcp::apply_agent_mcp_overlay(
            &mut mcp_servers,
            &agent_definition,
            tool_context.cwd.as_path(),
        );
    }
    tracing::info!(
        "Session '{}' created with {} MCP servers",
        session_info.id.0,
        mcp_servers.len()
    );
    // `/add-dir` working directories persisted for this session (empty for
    // new sessions: no working_dirs.json exists yet).
    let persisted_working_dirs = super::working_dirs::read_working_dirs_file(
        &crate::session::persistence::session_dir(&session_info),
    );
    let _ = support_permission;
    let owns_permission_manager = inherited_permission_handle.is_none();
    let (permission_setup_timer, permission_setup_span) = spawn_await_step!("permission_setup");
    let (permissions, permission_events_rx, deny_read_globs) = async {
        if let Some(handle) =
            inherited_permission_handle
        {
            if let Some(parent_id) = startup_hints.parent_session_id.as_deref() {
                super::tool_calls::inherit_session_auto_approve_policy(
                    parent_id,
                    session_info.id.0.as_ref(),
                );
            }
            let (_dummy_tx, dummy_rx) = mpsc::unbounded_channel::<PermissionEvent>();
            let deny_read_globs = handle.deny_read_globs();
            (handle, dummy_rx, deny_read_globs)
        } else {
            let web_fetch_allowed_domains = match &web_fetch_config {
                WebFetchConfig::Enabled { params } => params.allowed_domains(),
                WebFetchConfig::Disabled => vec![],
            };
            let project_trusted =
                crate::agent::folder_trust::project_scope_allowed(tool_context.cwd.as_path());
            let mut permission_config =
                xai_grok_workspace::permission::resolution::resolve_permission_config_with_fallback(
                    tool_context.cwd.as_path(),
                    project_trusted,
                )
                .await;
            let yolo_pin = xai_grok_workspace::permission::resolution::yolo_disabled_by_policy();
            let (cli_permission_rules, dropped_catchalls) =
                drop_cli_catchall_allows(cli_permission_rules, yolo_pin);
            if let Some(reason) = yolo_pin
                && !dropped_catchalls.is_empty()
            {
                tracing::warn!(
                    reason,
                    dropped = dropped_catchalls.len(),
                    "CLI --allow catch-all ignored: always-approve disabled by managed policy"
                );
                if startup_hints.non_interactive {
                    eprintln!("open-grok: --allow catch-all ignored: {reason}");
                }
            }
            if !cli_permission_rules.is_empty() {
                match &mut permission_config {
                    Some(config) => {
                        let mut merged = cli_permission_rules;
                        merged.append(&mut config.rules);
                        config.rules = merged;
                    }
                    None => {
                        permission_config = Some(
                            xai_grok_workspace::permission::types::PermissionConfig::new(
                                cli_permission_rules,
                            ),
                        );
                    }
                }
            }
            let deny_read_globs = permission_config
                .as_ref()
                .map(xai_grok_workspace::permission::resolution::deny_read_globs_from_config)
                .unwrap_or_default();
            let hub_permission = if xai_grok_workspace::permission::hitl_permission_live_enabled() {
                let server = match workspace_ops.workspace_handle() {
                    Some(handle) => handle.hub_server_blocking().await,
                    None => None,
                };
                let transport = server
                    .and_then(|server| {
                        xai_grok_workspace::permission::ToolServerPermissionTransport::from_session_id(
                            server,
                            session_info.id.0.as_ref(),
                        )
                    })
                    .map(|t| {
                        std::sync::Arc::new(t)
                            as std::sync::Arc<
                                dyn xai_grok_workspace::permission::PermissionHookTransport,
                            >
                    });
                if transport.is_none() {
                    tracing::debug!(
                        session_id = %session_info.id.0,
                        "hitl permission live enabled but no remote transport available; using local prompt"
                    );
                }
                transport
            } else {
                None
            };
            if let Some(cfg) = permission_config.as_ref() {
                super::tool_calls::register_session_auto_approve_policy(
                    session_info.id.0.as_ref(),
                    cfg.clone(),
                );
            }
            let (permissions, permission_events_rx) =
                xai_grok_workspace::permission::spawn_permission_manager_with_hub(
                    session_info.id.clone(),
                    gateway.clone(),
                    tool_context.cwd.clone(),
                    client_type,
                    permission_config,
                    deny_read_globs.clone(),
                    web_fetch_allowed_domains,
                    session_yolo_mode,
                    session_client_identifier.clone(),
                    crate::util::config::remember_tool_approvals_from_disk(),
                    hub_permission,
                );
            if crate::util::config::auto_mode_session_active(
                crate::util::config::auto_permission_mode_enabled_from_disk(),
                session_auto_mode,
                session_yolo_mode,
            ) {
                permissions.set_auto_mode(true);
                let turns = build_classifier_turns(&conversation, CLASSIFIER_SPAWN_SEED_TURNS);
                if !turns.is_empty() {
                    permissions.set_classifier_transcript(turns);
                }
            }
            (permissions, permission_events_rx, deny_read_globs)
        }
    }
        .instrument(permission_setup_span)
        .await;
    drop(permission_setup_timer);
    let history_scan = spawn_step!(
        "history_scan",
        history_items = conversation.len() as i64,
        history_turns = tracing::field::Empty,
    );
    let initial_prompt_index = conversation
        .iter()
        .filter(|item| matches!(item, ConversationItem::User(_)))
        .count();
    history_scan.record("history_turns", initial_prompt_index as i64);
    let initial_conversation_len = conversation.len();
    let title_session_dir = crate::session::persistence::session_dir(&session_info);
    let title_refresh_watermark =
        crate::session::helpers::session_summary::load_title_refresh_watermark(&title_session_dir);
    let title_refresh_turns_at_spawn =
        crate::session::helpers::session_recap::main_turn_count(&conversation);
    let experience_prior_tool_result_ids =
        super::memory_state::SessionMemory::collect_prior_tool_result_ids(&conversation);
    let initial_last_recap_main_turn = crate::session::helpers::session_recap::load_recap_watermark(
        &crate::session::persistence::session_dir(&session_info),
    );
    let initial_user_count = initial_prompt_index.saturating_sub(1) as u32;
    let initial_assistant_count = conversation
        .iter()
        .filter(|item| matches!(item, ConversationItem::Assistant(_)))
        .count() as u32;
    let (initial_tool_call_count, initial_tools_used, initial_models_used) =
        if persisted_signals.is_none() {
            let mut tool_call_count: u32 = 0;
            let mut tools_used = std::collections::HashSet::new();
            let mut models_used = std::collections::HashSet::new();
            for item in &conversation {
                if let ConversationItem::Assistant(assistant) = item {
                    tool_call_count += assistant.tool_calls.len() as u32;
                    for tc in &assistant.tool_calls {
                        tools_used.insert(tc.name.clone());
                    }
                    if let Some(model_id) = &assistant.model_id {
                        models_used.insert(model_id.clone());
                    }
                }
            }
            (
                tool_call_count,
                tools_used.into_iter().collect::<Vec<_>>(),
                models_used.into_iter().collect::<Vec<_>>(),
            )
        } else {
            (0, Vec::new(), Vec::new())
        };
    drop(history_scan);
    let primary_model_id = sampling_config.model.clone();
    // `[toolset.web_search]` domain policy, resolved once and applied to both
    // search paths (hosted tool_overrides on the rebuild spec; the client-side
    // candidate configs resolve it where they are built) so they never diverge.
    let web_search_config_step = spawn_step!("web_search_config_load");
    let web_search_domains = if disable_web_search {
        None
    } else {
        crate::util::config::resolve_web_search_domains_from_disk()
    };
    // Resolve the client web-search backend for the spawn model's provider;
    // the candidates stay on the state so a model switch can re-resolve.
    let web_search_state = crate::session::agent_rebuild::ResolvedWebSearchState::resolved_for(
        if disable_web_search {
            crate::tools::config::WebSearchCandidates::disabled()
        } else {
            web_search_config.candidates
        },
        &sampling_config,
    );
    drop(web_search_config_step);
    // Memory embeddings are an independent xAI helper path. A Codex session
    // must never send its ChatGPT bearer or backend URL to the embeddings API,
    // but may use xAI credentials when the user has both providers connected.
    let endpoints = models_manager.endpoints();
    let embedding_alpha_test_key = credentials.alpha_test_key.clone();
    let embedding_model = memory_config
        .as_ref()
        .and_then(|config| config.embedding.model.as_deref());
    let xai_session_key = auth_manager
        .as_ref()
        .and_then(|manager| manager.current_or_expired())
        .map(|auth| auth.key);
    let resolved_xai_embedding = embedding_model
        .and_then(|model| {
            crate::agent::config::resolve_aux_model_sampling_config(
                model,
                &models_manager.models(),
                &endpoints,
                xai_session_key.as_deref(),
                auth_manager
                    .as_ref()
                    .is_some_and(|manager| manager.grok_com_config().api_key_auth_disabled()),
                embedding_alpha_test_key.clone(),
                credentials.client_version.clone(),
            )
        })
        .filter(|route| route.provider == xai_grok_sampling_types::ModelProvider::Xai);
    let mut memory_embedding_config = memory_config
        .as_ref()
        .map(|config| config.embedding.clone());
    if let Some(config) = memory_embedding_config.as_mut()
        && let Some(route) = resolved_xai_embedding.as_ref()
    {
        // `[memory.embedding].model` may name a catalog alias. The embedding
        // request must carry the resolved wire model, just like the endpoint
        // and credential below.
        config.model = Some(route.model.clone());
    }
    let (embed_base_url, embed_api_key) = select_memory_embedding_route(
        &sampling_config,
        resolved_xai_embedding.as_ref(),
        &endpoints.resolve_inference_base_url(),
    );
    let embedding_route_is_first_party = crate::util::is_xai_api_bearer_url(&embed_base_url);
    let embedding_uses_live_xai_auth = memory_embedding_uses_live_xai_auth(
        &embed_base_url,
        embed_api_key.as_deref(),
        xai_session_key.as_deref(),
    );
    let session_pruning_config: crate::config::PruningConfig = memory_config.as_ref().map_or_else(
        || crate::config::PruningConfig {
            enabled: false,
            ..Default::default()
        },
        |mc| mc.pruning.clone(),
    );
    let context_window_selection = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let context_window_override = std::env::var("GROK_DEBUG_CONTEXT_WINDOW")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .and_then(std::num::NonZeroU64::new);
    let baseline_context_window = std::num::NonZeroU64::new(sampling_config.context_window)
        .unwrap_or_else(|| {
            std::num::NonZeroU64::new(DEFAULT_CONTEXT_WINDOW)
                .expect("DEFAULT_CONTEXT_WINDOW is non-zero")
        });
    if let Some(cw) = context_window_override {
        tracing::warn!(
            override_context_window = cw.get(),
            original_context_window = baseline_context_window.get(),
            "GROK_DEBUG_CONTEXT_WINDOW override active"
        );
    }
    let resolved_max_retries = xai_grok_sampler::resolve_max_retries(session_max_retries_source(
        sampling_config.max_retries,
        max_retries,
    ));
    let (chat_state_timer, chat_state_span) = spawn_await_step!("chat_state_init");
    let chat_state_guard = chat_state_span.enter();
    let chat_state_sampling_config = xai_grok_sampling_types::SamplingConfig {
        base_url: sampling_config.base_url.clone(),
        model: sampling_config.model.clone(),
        max_completion_tokens: sampling_config.max_completion_tokens,
        temperature: sampling_config.temperature,
        top_p: sampling_config.top_p,
        api_backend: sampling_config.api_backend,
        provider: sampling_config.provider,
        extra_headers: sampling_config.extra_headers.clone(),
        query_params: sampling_config.query_params.clone(),
        env_http_headers: sampling_config.env_http_headers.clone(),
        context_window: context_window_override.unwrap_or(baseline_context_window),
        max_request_bytes: sampling_config.max_request_bytes,
        reasoning_effort: sampling_config.reasoning_effort,
        service_tier: sampling_config.service_tier.clone(),
        stream_tool_calls: Some(sampling_config.stream_tool_calls),
    };
    let actor_pruning_config = xai_chat_state::PruningConfig {
        enabled: session_pruning_config.enabled,
        keep_last_n_turns: session_pruning_config.keep_last_n_turns,
        soft_trim_threshold: session_pruning_config.soft_trim_threshold,
        soft_trim_head: session_pruning_config.soft_trim_head,
        soft_trim_tail: session_pruning_config.soft_trim_tail,
        hard_clear_age_turns: session_pruning_config.hard_clear_age_turns,
    };
    let (chat_state_event_tx, chat_state_event_rx) = mpsc::unbounded_channel();
    let chat_state_handle = xai_chat_state::ChatStateActor::spawn_with_pruning(
        conversation.clone(),
        chat_state_sampling_config,
        actor_pruning_config,
        Box::new(super::chat_persistence::ChannelChatPersistence::new(
            persistence.tx.clone(),
        )),
        chat_state_event_tx,
        tokio_util::sync::CancellationToken::new(),
    );
    drop(chat_state_guard);
    async {
        if !initial_prompt_texts.is_empty()
            || initial_total_tokens > 0
            || initial_last_compaction.is_some()
        {
            if let Some(mut snap) = chat_state_handle.snapshot().await {
                snap.prompt_index = initial_prompt_texts.len();
                snap.prompt_texts = initial_prompt_texts;
                if initial_total_tokens > 0 {
                    snap.total_tokens = initial_total_tokens;
                }
                snap.last_compaction_prompt_index = initial_last_compaction;
                chat_state_handle.restore_snapshot(snap);
            }
        }
    }
    .instrument(chat_state_span)
    .await;
    drop(chat_state_timer);
    chat_state_handle.update_credentials(credentials);
    let mut swarm_mode = crate::session::swarm_mode::SwarmModeTracker::default();
    if session_swarm_mode {
        swarm_mode.enter(crate::session::swarm_mode::SwarmModeTrigger::Manual);
    }
    let state = TokioMutex::new(State {
        running_task: None,
        pending_inputs: VecDeque::new(),
        edit_holds: HashMap::new(),
        pending_notifications: Vec::new(),
        lifecycle_mutation: None,
        pending_web_search_reload: None,
        notifications_suppressed: false,
        hook_block_hold: HookBlockHold::Ready,
        finalization_gate: Default::default(),
        rewindable: false,
        front_message_committed: false,
        nudges_used_this_session: 0,
        swarm_mode,
    });
    let mcp_strategy = startup_hints.resolve_mcp_strategy();
    let file_state_tracker = Arc::new(match rewind_points_path {
        Some(path) => FileStateTracker::with_lazy_source(path),
        None => FileStateTracker::new(),
    });
    let file_state_handle = FileStateHandle::new(file_state_tracker.clone());
    let task_completion_reservations =
        xai_grok_tools::reminders::task_completion::TaskCompletionReservations::default();
    let task_wake_suppressed =
        xai_grok_tools::reminders::task_completion::TaskWakeSuppressed::default();
    tool_context.task_completion_reservations = Some(task_completion_reservations.clone());
    tool_context.task_wake_suppressed = Some(task_wake_suppressed.clone());
    let synthetic_trace_tx_shared: std::sync::Arc<
        std::sync::Mutex<
            Option<
                tokio::sync::mpsc::UnboundedSender<crate::upload::turn::SyntheticTurnTraceRequest>,
            >,
        >,
    > = std::sync::Arc::new(std::sync::Mutex::new(None));
    *synthetic_trace_tx_shared.lock().unwrap() = tool_context.synthetic_trace_tx.clone();
    tool_context.synthetic_trace_tx_shared = Some(synthetic_trace_tx_shared.clone());
    let mut tool_context = tool_context.with_file_state_handle(file_state_handle);
    let index_root_for_session =
        xai_grok_workspace::session::git::find_git_root_from_path(tool_context.cwd.as_path())
            .unwrap_or_else(|_| tool_context.cwd.to_path_buf());
    let chat_state_handle_for_handle = chat_state_handle.clone();
    let hunk_tracker_handle_for_bridge = tool_context.hunk_tracker_handle.clone();
    let hunk_tracker_handle = tool_context.hunk_tracker_handle.clone();
    let prompt_index_for_bridge = tool_context.prompt_index.clone();
    let plan_mode = {
        let session_dir = crate::session::persistence::session_dir(&session_info);
        let mut tracker = if let Some(snapshot) = persisted_plan_mode {
            crate::session::plan_mode::PlanModeTracker::from_snapshot(session_dir, snapshot)
        } else {
            crate::session::plan_mode::PlanModeTracker::new(session_dir)
        };
        tracker.set_plan_file_root(xai_grok_tools::types::resources::PlanFileRoot::capture(
            &crate::util::grok_home::grok_home(),
        ));
        tracker.set_permission_handle(permissions.clone());
        Arc::new(parking_lot::Mutex::new(tracker))
    };
    let goal_was_restored = persisted_goal_mode.is_some();
    let goal_tracker = {
        let session_dir = crate::session::persistence::session_dir(&session_info);
        let tracker = if let Some(snapshot) = persisted_goal_mode {
            crate::session::goal_tracker::GoalTracker::from_snapshot(session_dir, snapshot)
        } else {
            crate::session::goal_tracker::GoalTracker::new(session_dir)
        };
        Arc::new(parking_lot::Mutex::new(tracker))
    };
    let restored_prompt_mode = plan_mode.lock().session_prompt_mode();
    let current_prompt_mode = Arc::new(parking_lot::Mutex::new(restored_prompt_mode));
    let turn_prompt_mode = Arc::new(parking_lot::Mutex::new(restored_prompt_mode));
    let task_output_tool_name = Arc::new(std::sync::OnceLock::new());
    let read_tool_name = Arc::new(std::sync::OnceLock::new());
    let queue_exit_reminder_on_approved_exit = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let tools_notification_handle = crate::tools::notification_bridge::spawn_notification_bridge(
        crate::tools::notification_bridge::NotificationBridgeConfig {
            gateway: gateway.clone(),
            session_id: session_info.id.clone(),
            hunk_tracker_handle: hunk_tracker_handle_for_bridge.clone(),
            file_state_tracker: file_state_tracker.clone(),
            prompt_index: prompt_index_for_bridge,
            cwd: tool_context.cwd.as_path().to_path_buf(),
            gateway_enabled: gateway_enabled.clone(),
            persistence: persistence.clone(),
            incremental_bash_output,
            plan_mode: plan_mode.clone(),
            current_prompt_mode: current_prompt_mode.clone(),
            turn_prompt_mode: turn_prompt_mode.clone(),
            session_cmd_tx: cmd_tx.clone(),
            task_completion_reservations: task_completion_reservations.clone(),
            task_wake_suppressed: task_wake_suppressed.clone(),
            synthetic_trace_tx: synthetic_trace_tx_shared.clone(),
            task_output_tool_name: task_output_tool_name.clone(),
            read_tool_name: read_tool_name.clone(),
            auto_wake_enabled: tool_context.auto_wake_enabled,
            queue_exit_reminder_on_approved_exit: queue_exit_reminder_on_approved_exit.clone(),
            goal_loop_active: tool_context.goal_loop_active_gate.clone(),
        },
    );
    let tool_context_for_handle = tool_context.clone();
    let cursor_harness = false;
    let (terminal_backend_timer, terminal_backend_span) = spawn_await_step!("terminal_backend");
    let terminal_backend_guard = terminal_backend_span.enter();
    let terminal_backend_kind = select_terminal_backend_kind(
        startup_hints.is_subagent,
        parent_terminal_backend.is_some(),
        client_terminal_capable,
        tool_context.gateway.is_some(),
        cursor_harness,
    );
    let effective_cfg = matches!(
        terminal_backend_kind,
        TerminalBackendKind::LocalPersistent | TerminalBackendKind::LocalNonPersistent
    )
    .then(crate::config::load_effective_config)
    .and_then(Result::ok);
    let resolve_search_shadows = || {
        let requirements = crate::config::load_merged_requirements();
        let (find_bfs, grep_ugrep) = crate::util::config::resolve_search_tools_enabled(
            requirements.as_ref(),
            effective_cfg.as_ref(),
            None,
        );
        xai_grok_tools::computer::local::SearchShadowConfig {
            find_bfs,
            grep_ugrep,
        }
    };
    let resolve_policy = || crate::util::config::resolve_shell_env_policy(effective_cfg.as_ref());
    // The workspace owns the mutable policy; retain its hook for both the
    // terminal and static-shell tools, including across harness rebuilds.
    let sandbox_launch = workspace_ops
        .sandbox_launch(remote_settings.as_ref())
        .await
        .map_err(|error| {
            xai_grok_agent::AgentBuildError::ToolError(format!(
                "Could not prepare workspace sandbox: {error}"
            ))
        })?;
    let terminal_backend: std::sync::Arc<dyn xai_grok_tools::computer::types::TerminalBackend> =
        match terminal_backend_kind {
            TerminalBackendKind::ReuseParent => parent_terminal_backend
                .expect("ReuseParent is only selected when a parent backend is present"),
            TerminalBackendKind::AcpClient => std::sync::Arc::new(
                crate::terminal::AcpTerminalAdapter::new(
                    tool_context.gateway.clone().unwrap(),
                    tool_context.session_id.clone().unwrap(),
                )
                .with_workspace_sandbox(workspace_ops.clone()),
            )
                as std::sync::Arc<dyn xai_grok_tools::computer::types::TerminalBackend>,
            TerminalBackendKind::LocalPersistent => {
                std::sync::Arc::new(LocalTerminalBackend::new_local_with_sandbox_launch(
                    resolve_search_shadows(),
                    true,
                    false,
                    resolve_policy(),
                    tool_context.process_scope.clone(),
                    sandbox_launch.clone(),
                ))
            }
            TerminalBackendKind::LocalNonPersistent => {
                let login_shell_capture = crate::util::config::resolve_login_shell_capture(
                    remote_settings.as_ref().and_then(|r| r.login_shell_capture),
                );
                std::sync::Arc::new(LocalTerminalBackend::new_local_with_sandbox_launch(
                    resolve_search_shadows(),
                    false,
                    login_shell_capture,
                    resolve_policy(),
                    tool_context.process_scope.clone(),
                    sandbox_launch.clone(),
                ))
            }
        };
    drop(terminal_backend_guard);
    if matches!(
        terminal_backend_kind,
        TerminalBackendKind::LocalPersistent | TerminalBackendKind::LocalNonPersistent
    ) {
        terminal_backend
            .warm_shell(tool_context.cwd.as_path())
            .await;
    }
    drop(terminal_backend_timer);
    let fs_backend: std::sync::Arc<dyn xai_grok_tools::computer::types::AsyncFileSystem> =
        if client_fs_capable && tool_context.gateway.is_some() {
            std::sync::Arc::new(xai_grok_workspace::file_system::AcpFsAdapter::new(
                tool_context.gateway.clone().unwrap(),
                tool_context.session_id.clone().unwrap(),
            ))
        } else {
            std::sync::Arc::new(xai_grok_tools::computer::local::LocalFs)
        };
    let bridge_state_path =
        crate::session::persistence::session_dir(&session_info).join("tool_state.json");
    let initial_agent_type = Some(agent_definition.name.clone());
    let harness_metrics = if telemetry_enabled || xai_grok_telemetry::external::is_active() {
        let plugin_names = plugin_registry
            .as_ref()
            .map(|reg| {
                reg.active_plugins()
                    .iter()
                    .map(|p| p.name.clone())
                    .collect()
            })
            .unwrap_or_default();
        Some(super::telemetry::SessionHarnessMetrics {
            session_id: session_info.id.0.to_string(),
            client_identifier: session_client_identifier.clone(),
            model_id: session_model_id.0.to_string(),
            agent_name: agent_definition.name.clone(),
            permission_mode: if session_yolo_mode {
                xai_grok_telemetry::enums::PermissionMode::AlwaysApprove
            } else if session_auto_mode
                && crate::util::config::auto_permission_mode_enabled_from_disk()
            {
                xai_grok_telemetry::enums::PermissionMode::Auto
            } else {
                xai_grok_telemetry::enums::PermissionMode::Ask
            },
            mcp_server_names: mcp_servers
                .iter()
                .map(|s| mcp_server_name(s).to_owned())
                .collect(),
            lsp_server_names: tool_context.lsp_server_names.clone(),
            memory_enabled: memory_config.is_some(),
            auto_update,
            cwd: tool_context.cwd.as_str().to_owned(),
            skill_names: Vec::new(),
            compat,
            plugin_registry: plugin_registry.clone(),
            plugin_names,
        })
    } else {
        None
    };
    let compaction_policy = xai_grok_agent::CompactionPolicy {
        auto_compact_threshold_percent: auto_compact_threshold_percent as u32,
        compact_model: None,
        memory_flush_enabled: memory_config.as_ref().is_some_and(|mc| mc.flush.enabled),
        wall_clock_budget_secs: crate::util::config::resolve_compaction_wall_clock_budget_secs(
            remote_settings
                .as_ref()
                .and_then(|r| r.compaction_wall_clock_budget_secs),
        ),
        two_pass_enabled,
        remote_compaction_v2,
    };
    let reminder_policy = resolve_reminder_policy(remote_settings.as_ref(), todo_gate);
    let (user_question_tx, user_question_rx) = tokio::sync::mpsc::unbounded_channel::<
        xai_grok_tools::implementations::grok_build::ask_user_question::types::UserQuestionRequest,
    >();
    let attribution_callback_for_spec = auth_manager.as_ref().map(|am| {
        crate::auth::attribution::ShellAttribution::new_tool_callback(
            am.clone(),
            Some(session_info.id.0.to_string()),
        )
    });
    // Local storage/FTS is provider-neutral. The user may also keep xAI
    // connected as the semantic embedding backend while chatting through
    // Codex, so this path is intentionally independent of the chat provider.
    let (memory_init_timer, memory_init_span) = spawn_await_step!(
        "memory_init",
        memory_chunks = tracing::field::Empty,
        memory_files = tracing::field::Empty,
    );
    let configured_memory_storage = memory_config.as_ref().map(|mc| {
        if mc.mode.is_legacy()
            && mc.flat_memory_root
            && let Some(ref root) = mc.root_dir_override
        {
            return crate::session::memory::MemoryStorage::new_flat(
                tool_context.cwd.as_path(),
                root,
            );
        }
        crate::session::memory::MemoryStorage::new_for_mode(
            tool_context.cwd.as_path(),
            mc.root_dir_override.as_deref(),
            mc.mode,
        )
    });
    let mut memory_storage_for_session = None;
    if let Some(config) = memory_config.as_ref() {
        xai_grok_memory::set_configured_manifest_budget(if config.v2.compact_index_enabled {
            xai_grok_memory::V2ManifestBudget::compact()
        } else {
            xai_grok_memory::V2ManifestBudget::default()
        });
    }
    match select_memory_storage(configured_memory_storage.as_ref(), memory_config.as_ref()) {
        MemoryStorageSelection::Enabled => {
            memory_storage_for_session = configured_memory_storage.clone();
        }
        MemoryStorageSelection::DisabledByConfig => {}
        MemoryStorageSelection::UnavailableForEphemeralWorkspace => {
            tracing::info!(
                target: xai_grok_telemetry::memory_log::TARGET,
                cwd = %tool_context.cwd.as_path().display(),
                "MEMORY_INIT: memory-v2 is disabled for ephemeral (temp-dir) workspaces"
            );
        }
    }
    let memory_initial_injection_config = memory_config
        .as_ref()
        .map_or_else(Default::default, |mc| mc.initial_injection.clone());
    let mut memory_backend_params_for_session: Option<crate::session::memory::MemoryBackendParams> =
        None;
    let mut memory_search_counter: Option<std::sync::Arc<std::sync::atomic::AtomicU64>> = None;
    let memory_v2_legacy_carryover = memory_config
        .as_ref()
        .is_some_and(|mc| mc.root_dir_override.is_none() && mc.v2.can_run_maintenance());
    let mut memory_v2_access = None;
    if let Some(storage) = memory_storage_for_session.clone() {
        if storage.mode().is_v2() {
            match memory_control::initialize_v2_memory(&storage, memory_v2_legacy_carryover)
                .instrument(memory_init_span.clone())
                .await
            {
                Ok(access) => memory_v2_access = Some(access),
                Err(failure) => {
                    tracing::warn!(
                        target: xai_grok_telemetry::memory_log::TARGET,
                        stage = failure.stage,
                        error = %failure.error,
                        "MEMORY_INIT: memory-v2 {} failed; memory is disabled for this session. \
                         Restart to retry, or start with `--no-memory` / `GROK_MEMORY=0` to skip memory.",
                        failure.stage,
                    );
                    memory_storage_for_session = None;
                }
            }
        } else if let Err(error) =
            crate::session::memory_state::initialize_memory_storage(storage.clone())
                .instrument(memory_init_span.clone())
                .await
        {
            tracing::warn!(
                target: xai_grok_telemetry::memory_log::TARGET,
                error = %error,
                mode = ?storage.mode(),
                "MEMORY_INIT: storage initialization failed"
            );
        }
    }
    let memory_backend_for_spec: Option<
        std::sync::Arc<dyn xai_grok_tools::types::memory_backend::MemoryBackend>,
    > = if let Some(ref storage) = memory_storage_for_session
        .as_ref()
        .filter(|storage| storage.mode().is_legacy())
    {
        if let Err(e) = storage.ensure_initialized() {
            tracing::warn!(
                target: xai_grok_telemetry::memory_log::TARGET,
                error = %e,
                "MEMORY_INIT: ensure_initialized failed, continuing without template files"
            );
        }
        {
            let gc_storage = (*storage).clone();
            let gc_max_age = memory_config.as_ref().map_or(30, |mc| mc.gc.max_age_days);
            tokio::task::spawn_blocking(move || match gc_storage.gc(gc_max_age) {
                Ok(removed) if removed > 0 => {
                    tracing::info!(
                        target: xai_grok_telemetry::memory_log::TARGET,
                        removed,
                        "MEMORY_GC: cleaned orphaned workspace directories"
                    );
                }
                Err(e) => {
                    tracing::debug!(
                        target: xai_grok_telemetry::memory_log::TARGET,
                        error = %e,
                        "MEMORY_GC: failed"
                    );
                }
                _ => {}
            });
        }
        let watcher_config = memory_config
            .as_ref()
            .map(|mc| &mc.watcher)
            .cloned()
            .unwrap_or_default();
        let watcher = if watcher_config.enabled {
            crate::session::memory::watcher::MemoryFileWatcher::start(storage.global_dir())
                .map(std::sync::Arc::new)
        } else {
            None
        };
        let embedding_api_key_provider = (embedding_route_is_first_party
            && (embed_api_key.is_none() || embedding_uses_live_xai_auth))
            .then(|| api_key_provider.clone())
            .flatten();
        let embedding_auth_manager = embedding_uses_live_xai_auth
            .then(|| auth_manager.as_ref())
            .flatten();
        let embedding_credentials = crate::auth::credential_provider::embedding_session_credentials(
            &embed_base_url,
            embedding_auth_manager,
            embedding_api_key_provider,
            embedding_alpha_test_key.clone(),
        );
        let params = crate::session::memory::MemoryBackendParams {
            session_id: session_info.id.to_string(),
            embed_config: memory_embedding_config.clone(),
            embed_base_url: embed_base_url.clone(),
            embed_api_key: embed_api_key.clone(),
            search_config: memory_config
                .as_ref()
                .map_or_else(Default::default, |mc| mc.search.clone()),
            watcher,
            stale_claim_secs: watcher_config.stale_claim_secs,
            search_source: "tool",
            // Only the exact trusted HTTPS xAI route may consult the shared
            // xAI auth cell. Custom/BYOK endpoints retain only their resolved
            // route-owned static credential.
            embedding_credentials,
        };
        let backend = crate::session::memory::MemoryBackendImpl::from_session_params(
            (*storage).clone(),
            &params,
        );
        memory_search_counter = Some(backend.search_counter.clone());
        let watcher_started = params.watcher.is_some();
        let backend: std::sync::Arc<dyn xai_grok_tools::types::memory_backend::MemoryBackend> =
            std::sync::Arc::new(backend);
        memory_backend_params_for_session = Some(params);
        if watcher_config.enabled && !watcher_started {
            tracing::warn!(
                target: xai_grok_telemetry::memory_log::TARGET,
                "MEMORY_INIT: watcher was configured but failed to start \
                 (directory may not exist or OS watcher unavailable)"
            );
        }
        tracing::info!(
            target: xai_grok_telemetry::memory_log::TARGET,
            workspace = %storage.workspace_dir().display(),
            global = %storage.global_dir().display(),
            watcher_config_enabled = watcher_config.enabled,
            watcher_started,
            "MEMORY_INIT: storage + backend created"
        );
        let mc = memory_config.as_ref();
        let total_chunks = storage.total_chunk_count();
        let total_files = storage.list_memory_files().map_or(0, |f| f.len());
        memory_init_span.record("memory_chunks", total_chunks as i64);
        memory_init_span.record("memory_files", total_files as i64);
        xai_grok_telemetry::session_ctx::log_event(
            xai_grok_telemetry::memory_telemetry::MemorySessionInit {
                session_id: session_info.id.to_string(),
                memory_enabled: true,
                watcher_config_enabled: watcher_config.enabled,
                watcher_started,
                temporal_decay_enabled: mc.is_none_or(|c| c.search.temporal_decay.enabled),
                mmr_enabled: mc.is_some_and(|c| c.search.mmr.enabled),
                mmr_lambda: mc.map_or(0.7, |c| c.search.mmr.lambda),
                half_life_days: mc.map_or(30.0, |c| c.search.temporal_decay.half_life_days),
                embedding_dimensions: mc.map_or(1024, |c| c.embedding.dimensions),
                total_chunks,
                total_files,
                has_global_memory_md: storage.global_memory_file().exists(),
                has_workspace_memory_md: storage.workspace_memory_file().exists(),
            },
        );
        Some(backend)
    } else if memory_storage_for_session
        .as_ref()
        .is_some_and(|storage| storage.mode().is_v2())
    {
        if let Some(storage) = memory_storage_for_session.clone() {
            match crate::session::memory_state::initialize_memory_storage(storage).await {
                Ok(()) => {
                    if let Some(storage) = memory_storage_for_session.as_ref() {
                        tracing::info!(
                            target: xai_grok_telemetry::memory_log::TARGET,
                            workspace = %storage.workspace_dir().display(),
                            global = %storage.global_dir().display(),
                            "MEMORY_INIT: memory-v2 storage created"
                        );
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        target: xai_grok_telemetry::memory_log::TARGET,
                        error = %error,
                        "MEMORY_INIT: memory-v2 initialization failed; memory is disabled for this session"
                    );
                    memory_storage_for_session = None;
                    memory_v2_access = None;
                }
            }
        }
        None
    } else {
        tracing::debug!(
            target: xai_grok_telemetry::memory_log::TARGET,
            "MEMORY_INIT: memory disabled, no storage created"
        );
        None
    };
    drop(memory_init_span);
    drop(memory_init_timer);
    let context_window_tokens = context_window_override
        .map(|c| c.get())
        .unwrap_or(sampling_config.context_window);
    let model_tool_mode =
        crate::agent::models::resolve_model_tool_mode(&models_manager.models(), &session_model_id);
    let resolved_tool_mode = crate::agent::config::effective_tool_mode(
        sampling_config.provider,
        &sampling_config.api_backend,
        model_tool_mode,
        tool_mode_preference,
    )
    .map_err(|error| xai_grok_agent::AgentBuildError::InvalidConfig(error.to_string()))?;
    let resolved_tool_policy =
        crate::session::tool_surface::ResolvedToolPolicy::select_for_fork_route(
            resolved_tool_mode,
            resolved_tool_policy_override,
            sampling_config.provider,
            &sampling_config.api_backend,
        )
        .map_err(xai_grok_agent::AgentBuildError::InvalidConfig)?;
    let managed_gateway_tool_client = auth_manager.as_ref().map(|am| {
        xai_grok_tools::types::resources::ManagedGatewayToolClient(Arc::new(
            ShellManagedGatewayToolClient {
                proxy_base_url: managed_mcp_proxy_base_url.clone(),
                auth_manager: am.clone(),
            },
        ))
    });
    let (mcp_state, admitted_mcp_servers) = {
        let mut state = McpState::new_with_meta(mcp_servers.clone(), mcp_meta_config_map);
        let admitted_mcp_servers = state.admitted_servers();
        if let Some(ref pool) = parent_mcp_pool {
            state.import_shared_clients(pool);
            tracing::info!(
                session_id = %session_info.id.0,
                shared_clients = state.shared_clients.len(),
                "Imported shared MCP clients from parent pool"
            );
        }
        if !acp_mcp_servers.is_empty() {
            let invoker = std::sync::Arc::new(crate::session::acp_mcp::GatewayAcpInvoker::new(
                gateway.clone(),
            ));
            let acp_server_count = acp_mcp_servers.len();
            state.set_acp_servers(acp_mcp_servers, invoker);
            tracing::info!(
                session_id = %session_info.id.0,
                acp_mcp_servers = acp_server_count,
                "Registered in-process SDK MCP servers (x.ai/mcp/sdk_call)"
            );
        }
        (Arc::new(TokioMutex::new(state)), admitted_mcp_servers)
    };
    let scheduler_background_loops = crate::util::config::resolve_scheduler_background_loops(
        remote_settings
            .as_ref()
            .and_then(|r| r.scheduler_background_loops),
    );
    let forked_selection = None;
    let task_model_selection = LatchedTaskModelSelection::default();
    let rebuild_spec = std::sync::Arc::new(crate::session::agent_rebuild::AgentRebuildSpec {
        context_management: if models_manager.experimental_context_enabled() {
            Some(xai_grok_tools::implementations::codex::context_management::ContextManagementStore::open(
                crate::session::persistence::session_dir(&session_info).join("context-management")
            ).map_err(|e|xai_grok_agent::AgentBuildError::ToolError(format!("Could not open context history: {e}")))?)
        } else {
            None
        },
        working_directory: tool_context.cwd.as_path().to_path_buf(),
        session_bus_client,
        terminal_backend: terminal_backend.clone(),
        sandbox_launch: sandbox_launch.clone(),
        fs_backend: fs_backend.clone(),
        tools_notification_handle: tools_notification_handle.clone(),
        bridge_state_path: bridge_state_path.clone(),
        session_env: tool_context.session_env.clone(),
        models_manager: models_manager.clone(),
        task_model_policy: TaskModelPolicyInputs {
            inheritance: subagent_model_inheritance,
            remote_fetch_enabled: crate::util::config::resolve_remote_fetch_enabled(),
            forked_selection,
        },
        task_model_selection: task_model_selection.clone(),
        compaction_policy,
        reminder_policy,
        tool_mode_preference,
        code_mode_runtime: crate::session::code_mode::CodeModeRuntimeSlot::new(),
        memory_enabled: memory_config.as_ref().is_some_and(|mc| mc.enabled),
        memory_global_path: memory_storage_for_session
            .as_ref()
            .map(|s| s.global_memory_file().to_string_lossy().into_owned()),
        memory_workspace_path: memory_storage_for_session
            .as_ref()
            .map(|s| s.workspace_memory_file().to_string_lossy().into_owned()),
        memory_backend: memory_backend_for_spec,
        memory_v2_access: crate::session::agent_rebuild::MemoryV2AccessSlot::new(memory_v2_access),
        memory_v2_exposed: memory_config
            .as_ref()
            .is_some_and(|mc| mc.enabled && mc.mode.is_v2() && mc.v2.can_expose_memory()),
        web_search: Arc::new(arc_swap::ArcSwap::from_pointee(web_search_state.clone())),
        active_sampling_config: parking_lot::RwLock::new(sampling_config.clone()),
        chat_state_handle: chat_state_handle.clone(),
        x_search_enabled: crate::util::config::load_x_search_config_sync().enabled,
        web_search_domains,
        backend_search: backend_tools_enabled,
        web_fetch_config: web_fetch_config.clone(),
        image_gen_config: image_gen_config.clone(),
        video_gen_config: video_gen_config.clone(),
        media_gen_batch_limits: crate::config::ToolsConfig::resolve_media_gen_batch_limits(
            remote_settings.as_ref(),
        ),
        app_builder_deployer_config: app_builder_deployer_config.clone(),
        write_file_enabled,
        subagents_enabled,
        subagent_toggle: subagent_toggle.clone(),
        background_workflows_enabled,
        ask_user_question_enabled,
        persona_summaries: persona_summaries.clone(),
        prompt_audience,
        role_instructions: role_instructions.clone(),
        persona_instructions: persona_instructions.clone(),
        skills_config: skills_config.clone(),
        compat,
        context_window_tokens,
        prompt_working_directory: prompt_display_cwd.clone(),
        lsp: tool_context.lsp.clone(),
        plugin_registry: plugin_registry.clone(),
        api_key_provider: api_key_provider.clone(),
        attribution_callback: attribution_callback_for_spec,
        tool_params_json: tool_params_json.clone(),
        subagent_event_tx: tool_context.subagent_event_tx.clone(),
        monitor_event_buffer: tool_context.monitor_event_buffer.clone(),
        user_question_tx: user_question_tx.clone(),
        subagent_depth: tool_context.subagent_depth,
        subagents_max_depth,
        multi_agent_policy_enabled: startup_hints.multi_agent_policy_enabled.unwrap_or(true),
        session_id_str: session_info.id.0.to_string(),
        team_scope_id: startup_hints
            .parent_session_id
            .clone()
            .unwrap_or_else(|| session_info.id.0.to_string()),
        blocking_wait_depth: tool_context.blocking_wait_depth.clone(),
        orchestration_steer: tool_context.orchestration_steer.clone(),
        swarm_registry: tool_context.swarm_registry.clone(),
        respect_gitignore,
        path_not_found_hints,
        scheduler_background_loops,
        mcp_state: mcp_state.clone(),
        managed_gateway_tool_client: managed_gateway_tool_client.clone(),
        subagent_coordinator_sender: tool_context.subagent_coordinator_sender.clone(),
        active_agent_messages_enabled: remote_settings
            .as_ref()
            .and_then(|settings| settings.active_agent_messages_enabled)
            .unwrap_or(false),
        is_non_interactive: startup_hints.non_interactive,
        system_prompt_label,
        owner_session_id: Some(session_info.id.0.to_string()),
        parent_scheduler_handle: if startup_hints.is_subagent {
            parent_scheduler_handle
        } else {
            None
        },
    });
    let (agent_build_timer, agent_build_step_span) = spawn_await_step!("agent_build");
    let mut agent = rebuild_spec
        .build_agent_with_initial_overrides(
            agent_definition,
            persisted_announcement_state
                .as_ref()
                .filter(|s| !s.announced_skill_names.is_empty())
                .map(|s| s.announced_skill_names.clone()),
            preloaded_skills,
        )
        .instrument(agent_build_step_span)
        .await
        .map_err(|e| {
            tracing::error!(
                session_id = %session_info.id.0,
                error = %e,
                "Agent building failed, please check your config"
            );
            e
        })?;
    drop(agent_build_timer);
    agent.set_tool_mode(resolved_tool_policy.resolved.mode);
    let (tool_setup_timer, tool_setup_step_span) = spawn_await_step!("tool_setup");
    let (resolved_task_output, resolved_read) = async {
        agent
            .tool_bridge()
            .update_resource(task_completion_reservations.clone())
            .await;
        agent
            .tool_bridge()
            .update_resource(task_wake_suppressed)
            .await;
        let resolved_task_output =
            xai_grok_tools::reminders::task_completion::resolve_task_output_tool_name(
                agent.tool_bridge(),
            )
            .await;
        let resolved_read =
            xai_grok_tools::reminders::task_completion::resolve_read_tool_name(agent.tool_bridge())
                .await;
        (resolved_task_output, resolved_read)
    }
    .instrument(tool_setup_step_span)
    .await;
    drop(tool_setup_timer);
    let _ = task_output_tool_name.set(resolved_task_output.clone());
    let _ = read_tool_name.set(resolved_read);
    tool_context.task_output_tool_name = resolved_task_output.unwrap_or_else(|| {
        xai_grok_tools::reminders::task_completion::DEFAULT_TASK_OUTPUT_TOOL.to_string()
    });
    let scheduler_handle_for_handle = {
        let toolset = agent.tool_bridge().toolset();
        let res = toolset.resources.lock().await;
        res.get::<xai_grok_tools::implementations::grok_build::scheduler::types::SchedulerHandle>()
            .cloned()
    };
    if let Err(e) = workspace_ops.bind_local_session(
        &session_info.id.0,
        tool_context.cwd.as_path().to_path_buf(),
        tool_context.hunk_tracker_handle.clone(),
        agent.tool_bridge().toolset(),
        None,
    ) {
        tracing::warn!(error = %e, "failed to bind local session toolset");
    }
    let prefix_build = spawn_step!("prefix_build");
    let system_prompt = agent.system_prompt().to_string();
    let mut prompt_context = agent.prompt_context().clone();
    prompt_context.normalize_for_persistence();
    save_prompt_context(&session_info, &prompt_context);
    let is_subagent_spawn = startup_hints.is_subagent;
    let session_non_interactive = startup_hints.non_interactive;
    install_system_prompt(
        &mut conversation,
        &mut startup_hints.inherited_prefix_len,
        is_subagent_spawn,
        startup_hints.preserve_inherited_system,
        &system_prompt,
    );
    if !is_subagent_spawn && reconcile_resumed_memory_section(&mut conversation, &system_prompt) {
        tracing::info!(
            target: xai_grok_telemetry::memory_log::TARGET,
            memory_enabled = memory_storage_for_session.is_some(),
            "MEMORY_INIT: resumed system prompt's memory section did not match this session's \
             memory state; replaced with the fresh prompt"
        );
    }
    if !startup_hints.preserve_inherited_system
        && !conversation_has_project_instructions(&conversation)
        && let Some(agents_md_reminder) = agent.agents_md_user_reminder()
    {
        let insert_at = conversation.len().min(1);
        conversation.insert(
            insert_at,
            ConversationItem::project_instructions(agents_md_reminder),
        );
        if let Some(ref mut len) = startup_hints.inherited_prefix_len {
            *len += 1;
        }
    }
    if let Some(section) = agent.agents_md_section()
        && should_set_classifier_project_instructions(
            owns_permission_manager,
            Some(section.as_str()),
        )
    {
        let body = agents_md_classifier_body(&section);
        if !body.is_empty() {
            permissions.set_project_instructions(Some(body));
        }
    }
    if let Some(ConversationItem::System(sys)) = conversation.first() {
        save_system_prompt(&session_info, &sys.content);
    } else {
        save_system_prompt(&session_info, &system_prompt);
    }
    let initial_prefix_carries_fallback_date = resumed_prefix_carries_fallback_date(
        agent
            .definition()
            .user_message_template
            .surfaces_local_date(),
        &conversation,
    );
    let recovered_user_info_hash = recover_user_info_fingerprint(&conversation);
    let recovered_rules_hash = recover_rules_fingerprint(&conversation);
    drop(prefix_build);
    {
        let _persist_step =
            spawn_step!("history_persist", history_items = conversation.len() as i64);
        persist_chat_history_jsonl_sync(&session_info, &conversation);
    }
    chat_state_handle.replace_conversation(conversation);
    let feedback_client = feedback_proxy_url.map(|base_url| {
        let mut client =
            crate::agent::feedback_client::FeedbackClient::new(base_url, feedback_user_token)
                .with_alpha_test_key(feedback_alpha_test_key)
                .with_deployment_key(deployment_key);
        if let Some(am) = auth_manager.as_ref() {
            client = client.with_auth_manager(am.clone());
        }
        client
    });
    let has_feedback_client =
        feedback_client.is_some() && persistence.provider_boundary.allows_xai_export();
    tracing::info!(
        session_id = %session_info.id.0,
        has_feedback_client = has_feedback_client,
        "Creating feedback manager"
    );
    let feedback_client_type = match client_type {
        ClientType::GrokTUI => prod_mc_cli_chat_proxy_types::feedback_types::ClientType::Tui,
        ClientType::GrokWeb => prod_mc_cli_chat_proxy_types::feedback_types::ClientType::Web,
        ClientType::Nebula => prod_mc_cli_chat_proxy_types::feedback_types::ClientType::Nebula,
        ClientType::Extension => {
            prod_mc_cli_chat_proxy_types::feedback_types::ClientType::Extension
        }
        ClientType::Generic => prod_mc_cli_chat_proxy_types::feedback_types::ClientType::Agent,
        ClientType::Desktop => prod_mc_cli_chat_proxy_types::feedback_types::ClientType::Desktop,
        ClientType::GrokPager => prod_mc_cli_chat_proxy_types::feedback_types::ClientType::Tui,
    };
    let user_cfg = feedback_flags.user;
    let feedback_config = FeedbackManagerConfig {
        feedback_enabled: feedback_flags.enabled,
        telemetry_enabled,
        client_type: feedback_client_type,
        loc_tracking_enabled,
        user: user_cfg.clone(),
        ..Default::default()
    };
    if feedback_flags.enabled
        && let Some(user_cfg) = user_cfg
    {
        tokio::spawn(async move {
            let _ = crate::util::user_identity::cached_identity(Some(&user_cfg)).await;
        });
    }
    let feedback_manager = Arc::new(FeedbackManager::new_with_provider_boundary(
        session_info.id.0.to_string(),
        feedback_client,
        feedback_config,
        persistence.provider_boundary.clone(),
    ));
    let signals_handle = feedback_manager.signals_handle();
    if let Some(persisted) = persisted_signals {
        signals_handle.restore_signals(persisted);
    } else {
        signals_handle.seed_counts(
            initial_user_count,
            initial_assistant_count,
            initial_tool_call_count,
            initial_tools_used,
            initial_models_used,
        );
    }
    signals_handle.set_primary_model(&primary_model_id);
    signals_handle.set_tracing_config(inference_idle_timeout_secs);
    let sync_loop_cancel = if has_feedback_client {
        Some(tokio_util::sync::CancellationToken::new())
    } else {
        None
    };
    let force_compact = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let resolved_workspace_root = xai_grok_workspace::session::git::find_git_root_from_path(
        std::path::Path::new(&session_info.cwd),
    )
    .ok()
    .map(|p| p.to_string_lossy().to_string())
    .unwrap_or_else(|| session_info.cwd.clone());
    let current_prompt_id = std::sync::Arc::new(std::sync::Mutex::new(None));
    let pending_interactions: crate::session::pending_interaction::PendingInteractions =
        std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    let permissions_for_handle = permissions.clone();
    let (event_tx, event_rx) = mpsc::unbounded_channel::<SessionEvent>();
    let mut sampler_config_initial = sampling_config.clone();
    sampler_config_initial.idle_timeout_secs = Some(inference_idle_timeout_secs);
    let task_output_budgeted = tool_context.task_output_token_budget.is_some();
    let retry_only_before_output =
        task_output_budgeted || tool_context.sampler_retry_only_before_output;
    if retry_only_before_output {
        sampler_config_initial.doom_loop_recovery = None;
    }
    let subagent_rate_limit_max_attempts = models_manager
        .model_subagent_rate_limit_max_attempts(&sampling_config.model)
        .or_else(|| {
            remote_settings
                .as_ref()
                .and_then(|settings| settings.subagent_rate_limit_max_attempts)
        })
        .unwrap_or(RateLimitWaitConfig::DEFAULT_MAX_ATTEMPTS);
    let sampler_retry_policy = xai_grok_sampler::RetryPolicy {
        max_retries: max_retries.unwrap_or(5),
        rate_limit_retry_threshold: subagent_sampler_rate_limit_threshold(
            startup_hints.is_subagent,
            subagent_rate_limit_max_attempts,
        ),
        retry_only_before_output,
    };
    let (sampler_event_tx, sampler_event_rx) =
        tokio::sync::mpsc::unbounded_channel::<xai_grok_sampler::SamplingEvent>();
    let sampler_handle = xai_grok_sampler::SamplerActor::spawn(
        sampler_config_initial,
        sampler_retry_policy,
        sampler_event_tx,
    );
    let attribution_callback_for_handle = attribution_callback.clone();
    let agent_name_for_handle = initial_agent_type
        .as_deref()
        .unwrap_or(crate::agent::config::DEFAULT_AGENT_TYPE)
        .to_owned();
    let allowed_subagent_types_for_handle = agent.definition().allowed_subagent_types.clone();
    let mut hook_discovery_errors: Vec<xai_grok_hooks::error::HookError> = Vec::new();
    let hooks_discovery = spawn_step!("hooks_discovery");
    let built_hook_registry: Option<Arc<xai_grok_hooks::discovery::HookRegistry>> =
        if let Some(override_reg) = hook_registry_override {
            Some(override_reg)
        } else {
            let cwd_path = std::path::Path::new(&session_info.cwd);
            let project_trusted = crate::agent::folder_trust::resolve_and_record(
                cwd_path,
                remote_settings.as_ref(),
                false,
            );
            let git_root = xai_grok_workspace::session::git::find_git_root_from_path(cwd_path).ok();
            let (registry, errors) = crate::util::hooks::discover_hooks(
                git_root.as_deref(),
                &rebuild_spec.compat,
                project_trusted,
            );
            for e in &errors {
                tracing::warn!(error = ?e, "hook loading error");
            }
            hook_discovery_errors = errors;
            if registry.is_empty() {
                None
            } else {
                tracing::info!(hook_count = registry.len(), "loaded hooks");
                Some(Arc::new(registry))
            }
        };
    // Root sessions read active plugin hook files anew. Children inherit the
    // parent's snapshot so a spawn cannot silently change its hook policy.
    let plugin_hook_source = if is_subagent_spawn {
        xai_grok_agent::plugins::hooks_adapter::PluginHookSource::Parent
    } else {
        xai_grok_agent::plugins::hooks_adapter::PluginHookSource::Registry(
            plugin_registry.as_deref(),
        )
    };
    let built_hook_registry = xai_grok_agent::plugins::hooks_adapter::with_plugin_hooks(
        built_hook_registry,
        plugin_hook_source,
    );
    drop(hooks_discovery);
    let hook_registry_for_handle = built_hook_registry.clone();
    let workspace_ops_for_handle = workspace_ops.clone();
    let sandbox_mode_lease_registration = workspace_ops_for_handle
        .register_sandbox_mode_lease_fence(permissions_for_handle.clone())
        .map(Arc::new);
    #[allow(clippy::arc_with_non_send_sync)]
    let mut _hook_load_errors: Vec<String> = hook_discovery_errors
        .iter()
        .map(|e| e.to_string())
        .collect();
    let upload_queue = Arc::new(std::sync::OnceLock::new());
    let (goal_update_tx, goal_update_rx) = tokio::sync::mpsc::unbounded_channel::<
        xai_grok_tools::implementations::grok_build::update_goal::UpdateGoalEnvelope,
    >();
    let workflow_restore = spawn_step!("workflow_restore");
    crate::session::workflow::registry::warm_builtin_cache();
    let workflow_session_dir = crate::session::persistence::session_dir(&session_info);
    let (workflow_store, workflow_snapshots) =
        crate::session::workflow::store::WorkflowRunStore::from_restored(
            Some(workflow_session_dir.clone()),
            persistence.tx.clone(),
            persisted_workflow_runs,
        );
    let workflow_tracker = Arc::new(parking_lot::Mutex::new(
        crate::session::workflow::tracker::WorkflowTracker::from_snapshot(workflow_snapshots),
    ));
    let active_work = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let workflow_notify = crate::session::workflow::notify::WorkflowNotifySender::new(
        session_info.id.clone(),
        gateway.clone(),
        persistence.tx.clone(),
        workflow_store.clone(),
    );
    for state in workflow_tracker.lock().snapshot() {
        workflow_notify.emit(&state, state.elapsed_ms_floor, 0);
    }
    drop(workflow_restore);
    let workflow_manager = Arc::new(tokio::sync::Mutex::new(
        crate::session::workflow::manager::WorkflowManager::new(
            session_info.id.0.to_string(),
            Some(workflow_session_dir),
            std::path::PathBuf::from(session_info.cwd.as_str()),
            workflow_tracker.clone(),
            active_work.clone(),
            workflow_store,
            workflow_notify,
            tool_context.subagent_event_tx.clone().unwrap_or_else(|| {
                tracing::warn!(
                    "workflow manager: no subagent coordinator; agent() spawns will fail"
                );
                tokio::sync::mpsc::unbounded_channel().0
            }),
            Arc::new(|name: &str, fields: &serde_json::Value, replayed: bool| {
                if !replayed {
                    tracing::info!(event = name, %fields, "workflow telemetry");
                }
            }),
            cmd_tx.clone(),
            std::collections::HashMap::new(),
            workflow_max_concurrent_agents,
            task_model_selection,
        ),
    ));
    let (workflow_launch_tx, mut workflow_launch_rx) = tokio::sync::mpsc::unbounded_channel::<
        xai_grok_tools::implementations::grok_build::workflow::WorkflowLaunchEnvelope,
    >();
    {
        let manager = workflow_manager.clone();
        let launch_cwd = std::path::PathBuf::from(session_info.cwd.as_str());
        let launch_session_dir = crate::session::persistence::session_dir(&session_info);
        let workflow_chat_state = chat_state_handle.clone();
        tokio::spawn(async move {
            use crate::session::workflow::registry;
            use xai_grok_tools::implementations::grok_build::workflow::WorkflowLaunchAck;
            while let Some((req, ack)) = workflow_launch_rx.recv().await {
                if !background_workflows_enabled {
                    let _ = ack.send(WorkflowLaunchAck::Rejected {
                        code: "workflows_disabled",
                        detail: "Background workflows are disabled for this session \
                                 ([workflows] enabled = false / GROK_WORKFLOWS=0 / remote flag)."
                            .into(),
                    });
                    continue;
                }
                let input = req.input;
                let delivery = req.delivery;
                if let Err(detail) = input.validate() {
                    let _ = ack.send(WorkflowLaunchAck::Rejected {
                        code: "workflow_invalid_input",
                        detail,
                    });
                    continue;
                }
                if input.resume_from_run_id.is_some()
                    && (input.name.is_some()
                        || input.script.is_some()
                        || input.script_path.is_some())
                {
                    let _ = ack
                        .send(WorkflowLaunchAck::Rejected {
                            code: "workflow_invalid_source",
                            detail: "resume uses the original immutable script and args; launch edited source as a new run"
                                .into(),
                        });
                    continue;
                }
                let registry_snapshot = registry::WorkflowRegistry::scan(Some(&launch_cwd));
                let resolved = if let Some(name) = input.name.as_deref() {
                    registry_snapshot.resolve_by_name(name)
                } else if let Some(script) = input.script.clone() {
                    registry::resolve_inline(script)
                } else if let Some(path) = input.script_path.as_deref() {
                    registry::resolve_by_path(
                        std::path::Path::new(path),
                        &launch_cwd,
                        Some(&launch_session_dir),
                    )
                } else if input.resume_from_run_id.is_some() {
                    match manager
                        .lock()
                        .await
                        .script_copy_for(input.resume_from_run_id.as_deref().unwrap())
                    {
                        Some(script) => registry::resolve_inline(script),
                        None => {
                            let _ = ack.send(WorkflowLaunchAck::Rejected {
                                code: "workflow_resume_unknown_run",
                                detail: "no persisted script for that run id".into(),
                            });
                            continue;
                        }
                    }
                } else {
                    let _ = ack.send(WorkflowLaunchAck::Rejected {
                        code: "workflow_invalid_source",
                        detail: "provide one of name / script / script_path".into(),
                    });
                    continue;
                };
                let resolved = match resolved {
                    Ok(r) => r,
                    Err(e) => {
                        let code = "workflow_resolve_failed";
                        let _ = ack.send(WorkflowLaunchAck::Rejected {
                            code,
                            detail: e.to_string(),
                        });
                        continue;
                    }
                };
                if input.validate_only {
                    let script = resolved.script.clone();
                    let probe_args = input.args.clone();
                    let agent_budget = input
                        .agent_budget
                        .unwrap_or(xai_workflow::DEFAULT_AGENT_BUDGET);
                    tokio::spawn(async move {
                        let verdict = tokio::task::spawn_blocking(move || {
                            xai_workflow::validate_script_with_agent_budget(
                                &script,
                                probe_args,
                                agent_budget,
                            )
                        })
                        .await;
                        let msg = match verdict {
                            Ok(Ok(report)) => WorkflowLaunchAck::Validated {
                                name: report.name,
                                phases: report.phases,
                                summary: report.outcome_summary,
                            },
                            Ok(Err(e)) => WorkflowLaunchAck::Rejected {
                                code: "workflow_validation_failed",
                                detail: e.to_string(),
                            },
                            Err(e) => WorkflowLaunchAck::Rejected {
                                code: "workflow_validation_failed",
                                detail: format!("validator panicked: {e}"),
                            },
                        };
                        let _ = ack.send(msg);
                    });
                    continue;
                }
                let definition_name = resolved.meta.name.clone();
                let args = match (&input.args, &input.resume_from_run_id) {
                    (Some(a), _) => a.clone(),
                    (None, Some(rid)) => manager.lock().await.args_copy_for(rid),
                    (None, None) => serde_json::Value::Null,
                };
                let objective = args
                    .get("objective")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| resolved.meta.description.clone());
                let spec = crate::session::workflow::manager::LaunchSpec {
                    objective,
                    args,
                    agent_budget: input.agent_budget,
                    resume_run_id: input.resume_from_run_id.clone(),
                    resume_note: input.resume_note.clone(),
                    effort: workflow_chat_state
                        .get_sampling_config()
                        .await
                        .and_then(|config| config.reasoning_effort),
                };
                let launch_outcome = {
                    let mut mgr = manager.lock().await;
                    let result = mgr.launch_with_delivery(resolved, spec, delivery);
                    let script_path = result
                        .as_ref()
                        .ok()
                        .and_then(|(run_id, _)| mgr.script_copy_path(run_id))
                        .map(|p| p.display().to_string());
                    (result, script_path)
                };
                match launch_outcome {
                    (Ok((run_id, outcome_rx)), script_path) => {
                        let display_name = manager
                            .lock()
                            .await
                            .tracker()
                            .lock()
                            .get(&run_id)
                            .map(|run| run.name.clone())
                            .unwrap_or(definition_name);
                        let _ = ack.send(WorkflowLaunchAck::Started {
                            task_id: run_id.clone(),
                            run_id: run_id.clone(),
                            name: display_name,
                            script_path,
                        });
                        tokio::spawn(async move {
                            if let Ok(outcome) = outcome_rx.await {
                                tracing::info!(run_id, ?outcome, "background workflow finished");
                            }
                        });
                    }
                    (Err(e), _) => {
                        let _ = ack.send(WorkflowLaunchAck::Rejected {
                            code: "workflow_launch_failed",
                            detail: e.to_string(),
                        });
                    }
                }
            }
        });
    }
    let obs_bridge = {
        let sid = xai_tool_protocol::SessionId::new(&*session_info.id.0)
            .unwrap_or_else(|_| xai_tool_protocol::SessionId::new("unknown").expect("valid"));
        xai_computer_hub_sdk::ObservabilityBridge::new(None, sid)
    };
    let config_load = spawn_step!("config_load");
    let mut effective_config = crate::config::load_effective_config()
        .ok()
        .and_then(|raw| crate::agent::config::Config::new_from_toml_cfg(&raw).ok())
        .unwrap_or_default();
    effective_config.remote_settings = remote_settings.clone();
    let _ = crate::config::apply_requirements(&mut effective_config);
    let goal_classifier_max_runs = effective_config.resolve_goal_classifier_max_runs().value;
    let goal_strategist_every = effective_config
        .resolve_goal_strategist_every(goal_classifier_max_runs)
        .value;
    let goal_reverify_after = effective_config.resolve_goal_reverify_after().value;
    let goal_use_current_model_only = effective_config.resolve_goal_use_current_model_only().value;
    let goal_role_models = {
        let planner = effective_config
            .resolve_goal_planner_model(goal_use_current_model_only)
            .value;
        let strategist = effective_config
            .resolve_goal_strategist_model(goal_use_current_model_only)
            .value;
        let skeptic_pool = effective_config
            .resolve_goal_skeptic_models(goal_use_current_model_only)
            .value
            .into_iter()
            .filter_map(|c| match c {
                crate::agent::config::GoalRoleModelChoice::Explicit(p) => Some(p),
                crate::agent::config::GoalRoleModelChoice::InheritCurrent => None,
            })
            .collect();
        GoalRoleModelConfig {
            planner,
            strategist,
            skeptic_pool,
        }
    };
    let doom_loop_recovery = effective_config.resolve_doom_loop_recovery();
    let title_refresh_enabled = effective_config.is_title_refresh_enabled();
    let initial_title_refresh_idx =
        crate::session::helpers::session_summary::initial_title_refresh_idx(
            title_refresh_watermark,
            title_refresh_enabled,
            title_refresh_turns_at_spawn,
        );
    if title_refresh_watermark.is_none() && initial_title_refresh_idx == 0 {
        crate::session::helpers::session_summary::save_title_refresh_watermark(
            &title_session_dir,
            0,
        );
    }
    let previous_turn_model = startup_hints.previous_turn_model.take();
    if startup_hints
        .cache_affinity_id
        .as_deref()
        .is_none_or(str::is_empty)
    {
        startup_hints.cache_affinity_id = Some(session_info.id.to_string());
    }
    let resolved_tool_overrides: std::sync::Arc<
        arc_swap::ArcSwapOption<xai_grok_sampling_types::ToolOverrides>,
    > = std::sync::Arc::new(arc_swap::ArcSwapOption::empty());
    let vcs_kind = {
        let root = std::path::Path::new(&session_info.cwd);
        match xai_grok_workspace::session::git::discover_git_root(root) {
            xai_grok_workspace::session::git::GitDiscoveryResult::Found(git_root) => {
                xai_grok_workspace::session::git::detect_vcs_kind(&git_root)
            }
            _ => xai_grok_workspace::session::git::VcsKind::None,
        }
    };
    use crate::session::repo_status_prefix::{
        RepoStatusInputs, RepoStatusPlan, RepoStatusPrefetch, discover_vcs_root,
    };
    drop(config_load);
    let git_scan = spawn_step!("git_scan");
    let suppress_status_body =
        !crate::util::config::resolve_repo_status_in_system_prompt(remote_settings.as_ref())
            || startup_hints.skip_git_status;
    let starts_fresh = initial_conversation_len == 0;
    let prefix_cwd = std::path::PathBuf::from(
        prompt_display_cwd
            .clone()
            .unwrap_or_else(|| session_info.cwd.clone()),
    );
    let repo_status_plan = if matches!(vcs_kind, xai_grok_workspace::session::git::VcsKind::None) {
        RepoStatusPlan::NoRepo
    } else {
        if suppress_status_body {
            RepoStatusPlan::RootOnly {
                root: discover_vcs_root(&prefix_cwd),
                vcs_kind,
            }
        } else {
            let inputs = RepoStatusInputs::new(prefix_cwd.clone(), vcs_kind);
            let prefetch = starts_fresh
                .then(|| RepoStatusPrefetch::spawn(inputs.clone()))
                .flatten();
            RepoStatusPlan::Gather {
                inputs,
                prefetch: std::cell::RefCell::new(prefetch),
            }
        }
    };
    let vcs_root = discover_vcs_root(&prefix_cwd);
    drop(git_scan);
    let actor_build = spawn_step!("actor_build");
    let session = Arc::new_cyclic(|weak: &std::sync::Weak<SessionActor>| SessionActor {
        session_info: session_info.clone(),
        auth_method_id,
        model_auth_memo: std::cell::RefCell::new(None),
        attribution_callback,
        auth_manager,
        is_chat_kind,
        state,
        notifications: NotificationSender {
            gateway: gateway.clone(),
            gateway_enabled: gateway_enabled.clone(),
            persistence_tx: persistence.tx.clone(),
            disk_full: persistence.subscribe_disk_full(),
        },
        permissions,
        tool_context,
        deny_read_globs,
        mcp_state: mcp_state.clone(),
        mcp_strategy: std::cell::Cell::new(mcp_strategy),
        initial_client_mcp_servers: std::cell::RefCell::new(initial_client_mcp_servers.clone()),
        chat_state_handle,
        unattributed_background_usage: std::sync::atomic::AtomicBool::new(false),
        current_prompt_id: current_prompt_id.clone(),
        pending_interactions: pending_interactions.clone(),
        telemetry_enabled,
        supports_backend_search: std::cell::Cell::new(sampling_config.supports_backend_search),
        tool_overrides: std::cell::RefCell::new(None),
        resolved_tool_overrides: resolved_tool_overrides.clone(),
        compactions_remaining: std::cell::Cell::new(sampling_config.compactions_remaining),
        compaction_at_tokens: std::cell::Cell::new(sampling_config.compaction_at_tokens),
        doom_loop_recovery,
        doom_loop_turn_tally: Default::default(),
        file_state_tracker,
        rewind_pending_prompt: std::sync::Mutex::new(None),
        delivery_tools: std::cell::RefCell::new(startup_hints.delivery_tools.clone()),
        attach_non_interactive: std::rc::Rc::new(std::cell::Cell::new(
            startup_hints.non_interactive,
        )),
        transient_retry_enabled: !startup_hints.is_subagent
            && crate::util::config::resolve_turn_transient_retry(
                remote_settings
                    .as_ref()
                    .and_then(|settings| settings.turn_transient_retry),
            ),
        transient_retries_prompt_total: std::cell::Cell::new(0),
        transient_episode_start: std::cell::Cell::new(None),
        rate_limit_waits: rate_limit_waits::RateLimitWaitConfig::with_max_attempts(
            subagent_rate_limit_max_attempts,
        ),
        startup_hints,
        disable_project_discovery_watcher: false,
        forked_tool_override,
        compaction: super::compaction_config::CompactionConfig {
            threshold_percent: std::cell::Cell::new(auto_compact_threshold_percent),
            force_compact: force_compact.clone(),
            context_window_override,
            context_window_selection: context_window_selection.clone(),
            count: std::sync::atomic::AtomicU64::new(0),
            auto_compact_suppressed: std::sync::atomic::AtomicU8::new(0),
            previous_model: std::cell::Cell::new(previous_turn_model),
            compaction_mode,
            verbatim_input: compaction_verbatim_input,
            tool_choice: compaction_tool_choice,
            prefire: crate::session::compaction_config::PrefireState::default(),
            prefix_released: std::sync::atomic::AtomicBool::new(false),
            cancel: Default::default(),
        },
        long_reasoning_reminder,
        long_reasoning_turn_state: Default::default(),
        memory: {
            let is_v2 = memory_config.as_ref().is_some_and(|mc| mc.mode.is_v2());
            super::memory_state::SessionMemory {
                experience_run_id: uuid::Uuid::now_v7().to_string(),
                experience_prior_tool_result_ids,
                embedding_provider: sampling_config.provider,
                active_provider: std::cell::Cell::new(sampling_config.provider),
                flush_config: if is_v2 {
                    crate::config::MemoryFlushConfig {
                        enabled: false,
                        ..Default::default()
                    }
                } else {
                    memory_config.as_ref().map_or_else(
                        || crate::config::MemoryFlushConfig {
                            enabled: false,
                            ..Default::default()
                        },
                        |mc| mc.flush.clone(),
                    )
                },
                process_disabled: memory_config
                    .as_ref()
                    .is_some_and(|config| config.force_disabled),
                config_opt_out: memory_config
                    .as_ref()
                    .is_some_and(|config| !config.enabled && !config.force_disabled),
                v2_legacy_carryover: memory_v2_legacy_carryover,
                prompt_sync_pending: std::sync::atomic::AtomicBool::new(false),
                is_flushing: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                last_flush_compaction: std::sync::atomic::AtomicU64::new(0),
                configured_storage: memory_storage_for_session.clone(),
                storage: std::cell::RefCell::new(memory_storage_for_session),
                save_on_end: !is_v2
                    && memory_config
                        .as_ref()
                        .is_none_or(|mc| mc.session.save_on_end),
                backend_params: memory_backend_params_for_session,
                initial_injection_config: if is_v2 {
                    crate::config::MemoryInitialInjectionConfig {
                        enabled: false,
                        ..Default::default()
                    }
                } else {
                    memory_initial_injection_config
                },
                context_injected: std::sync::atomic::AtomicBool::new(false),
                capture_worker: std::cell::RefCell::new(None),
                dream_workers: super::memory_state::V2DreamWorkers::default(),
                last_capture_failure: std::cell::RefCell::new(None),
                init_reindex_handle: std::cell::RefCell::new(None),
                token_totals: Default::default(),
                flush_count: std::sync::atomic::AtomicU64::new(0),
                last_flush_content: std::cell::RefCell::new(None),
                flush_success_count: std::sync::atomic::AtomicU64::new(0),
                flush_error_count: std::sync::atomic::AtomicU64::new(0),
                search_counter: std::cell::RefCell::new(memory_search_counter),
                injection_count: std::sync::atomic::AtomicU64::new(0),
                compaction_recovery_count: std::sync::atomic::AtomicU64::new(0),
                chunks_added: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
                dream_config: if is_v2 {
                    Default::default()
                } else {
                    memory_config
                        .as_ref()
                        .map_or_else(Default::default, |mc| mc.dream)
                },
                dream_count: std::sync::atomic::AtomicU64::new(0),
                dream_success_count: std::sync::atomic::AtomicU64::new(0),
                dream_error_count: std::sync::atomic::AtomicU64::new(0),
                configured_mode: memory_config.as_ref().map(|mc| mc.mode),
                v2_config: memory_config.as_ref().map(|mc| mc.v2).unwrap_or_default(),
            }
        },
        session_start: std::time::Instant::now(),
        status_wake: Default::default(),
        status_line_enabled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        inference_idle_timeout: Duration::from_secs(inference_idle_timeout_secs),
        max_turns,
        max_retries: xai_grok_sampler::resolve_max_retries(max_retries),
        pending_interjections: InterjectionBuffer::new(),
        pending_native_agent_messages: Default::default(),
        code_mode_hook_followups: std::cell::RefCell::new(Vec::new()),
        hook_stop_latch: Default::default(),
        pending_skill_reminders: Mutex::new(Vec::new()),
        idle_flush_timeout: memory_config
            .as_ref()
            .and_then(|mc| mc.flush.idle_timeout_secs)
            .map(std::time::Duration::from_secs),
        dream_check_timeout: memory_config
            .as_ref()
            .filter(|mc| mc.dream.enabled)
            .and_then(|mc| mc.dream.check_interval_secs)
            .filter(|&s| s > 0)
            .map(std::time::Duration::from_secs),
        last_idle_flush_conversation_len: std::sync::atomic::AtomicUsize::new(
            initial_conversation_len,
        ),
        event_tx,
        buffering_settings,
        client_identifier: session_client_identifier.clone(),
        origin_client: origin_client.clone(),
        feedback_manager: feedback_manager.clone(),
        upload_queue: upload_queue.clone(),
        sync_loop_cancel: sync_loop_cancel.clone(),
        agent: std::cell::RefCell::new(agent),
        last_reported_branch: Arc::new(Mutex::new(None)),
        git_head_enabled: fs_watch_caps.git_head,
        models_manager,
        cache_tracker: std::cell::RefCell::new(crate::session::cache_tracker::CacheTracker::new()),
        display_cwd: {
            let lock = std::sync::OnceLock::new();
            if let Some(ref cwd) = prompt_display_cwd {
                let _ = lock.set(cwd.clone());
            }
            lock
        },
        active_agent_type: parking_lot::Mutex::new(initial_agent_type),
        queue_exit_reminder_on_approved_exit,
        active_skill: parking_lot::Mutex::new(None),
        current_prompt_mode: current_prompt_mode.clone(),
        turn_start_prompt_mode: parking_lot::Mutex::new(restored_prompt_mode),
        turn_prompt_mode: turn_prompt_mode.clone(),
        plan_mode: plan_mode.clone(),
        goal_enabled,
        background_workflows_enabled,
        goal_harness_enabled: std::sync::atomic::AtomicBool::new(if background_workflows_enabled {
            goal_enabled
        } else {
            false
        }),
        goal_harness_availability_reconciled: std::sync::atomic::AtomicBool::new(false),
        goal_tracker,
        goal_turn_task_ids: parking_lot::Mutex::new(std::collections::HashSet::new()),
        goal_continuation_streak: std::sync::atomic::AtomicU32::new(0),
        goal_blocked_streak: std::sync::atomic::AtomicU32::new(0),
        goal_update_rx: std::cell::RefCell::new(Some(goal_update_rx)),
        goal_update_tx,
        workflow_manager: workflow_manager.clone(),
        workflow_launch_tx: workflow_launch_tx.clone(),
        goal_classifier_enabled: effective_config
            .resolve_goal_classifier_enabled(goal_enabled)
            .value,
        goal_planner_enabled: effective_config
            .resolve_goal_planner_enabled(goal_enabled)
            .value,
        goal_summary_enabled: effective_config
            .resolve_goal_summary_enabled(goal_enabled)
            .value,
        goal_verifier_skeptic_count: effective_config.resolve_goal_verifier_count().value,
        goal_role_models,
        goal_use_current_model_only,
        goal_classifier_max_runs,
        goal_strategist_every,
        goal_reverify_after,
        goal_plan_reconciled: std::sync::atomic::AtomicBool::new(false),
        pending_classifier_completions: parking_lot::Mutex::new(VecDeque::new()),
        goal_classifier_in_flight: std::sync::atomic::AtomicBool::new(false),
        managed_mcp_handle,
        tool_metadata_snapshot: Arc::new(std::sync::Mutex::new(Default::default())),
        mcp_announcements: Mutex::new(
            persisted_announcement_state
                .clone()
                .map(crate::session::announcement_state::McpAnnounced::from_persisted)
                .unwrap_or_default(),
        ),
        mcp_reminder_mode: McpReminderMode::from_env(),
        mcp_reminder_dirty: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        mcp_connecting_reminder_injected: std::cell::Cell::new(false),
        mcp_handshakes_done: Arc::new(tokio::sync::Notify::new()),
        user_input_generation: std::sync::atomic::AtomicU64::new(0),
        laziness_debug_log: laziness_debug_log.map(|p| std::sync::Arc::from(p.as_path())),
        deferred_prefix: TaskSlot::new(),
        repo_status_prefetch: crate::session::repo_status_prefix::RepoStatusPrefetchState::new(
            repo_status_plan,
        ),
        vcs_root,
        extension_registry: session_extension_registry(weak.clone()),
        last_announced_local_date: std::cell::Cell::new(chrono::Local::now().date_naive()),
        last_announced_user_info_hash: std::cell::Cell::new(recovered_user_info_hash),
        last_announced_rules_hash: std::cell::Cell::new(recovered_rules_hash),
        prefix_carries_fallback_date: std::cell::Cell::new(initial_prefix_carries_fallback_date),
        last_search_prompt_index: std::sync::atomic::AtomicI64::new(-1),
        last_api_request_at: std::sync::atomic::AtomicI64::new(0),
        hook_registry: std::cell::RefCell::new(built_hook_registry),
        hook_disabled: std::cell::RefCell::new(std::sync::Arc::new(
            crate::util::hooks::disabled_hooks_snapshot(),
        )),
        active_work: active_work.clone(),
        turn_report: Default::default(),
        turn_abort: Default::default(),
        turn_end_tx: Default::default(),
        client_hooks: std::cell::RefCell::new(client_hooks),
        hook_resolved_workspace_root: resolved_workspace_root,
        vcs_kind,
        hook_load_errors: std::cell::RefCell::new(_hook_load_errors),
        plugin_registry: std::cell::RefCell::new(plugin_registry.clone()),
        plugin_registry_handle,
        events: crate::session::events::EventTracker::new(
            &crate::session::persistence::session_dir(&session_info),
        ),
        observability_bridge: obs_bridge,
        current_turn_number: std::cell::Cell::new(0),
        last_recap_main_turn: std::cell::Cell::new(initial_last_recap_main_turn),
        recap_in_flight: std::cell::Cell::new(false),
        recap_epoch: std::cell::Cell::new(0),
        turn_summary_task: std::cell::RefCell::new(None),
        turn_summary_generation: std::cell::Cell::new(0),
        turn_summary_enabled: effective_config.is_turn_summary_enabled(),
        title_refresh_enabled,
        title_refresh_task: std::cell::RefCell::new(None),
        title_refresh_generation: std::cell::Cell::new(0),
        next_title_refresh_idx: std::cell::Cell::new(initial_title_refresh_idx),
        session_turn_active: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        streaming_turn_capture: parking_lot::Mutex::new(StreamingTurnCapture::default()),
        turn_stream_drained: parking_lot::Mutex::new(HashMap::new()),
        sampling_gate,
        pending_image_strip: parking_lot::Mutex::new(HashMap::new()),
        image_strip_rewrite_barrier: ImageStripRewriteBarrier::default(),
        sampler_handle,
        rebuild_spec: rebuild_spec.clone(),
        image_description_model,
        image_describe_cache: Arc::new(crate::session::image_describe::ImageDescribeCache::new()),
        subagent_token_records: parking_lot::Mutex::new(HashMap::new()),
        workspace_ops: workspace_ops.clone(),
        trace_config_template: std::cell::RefCell::new(None),
        additional_working_dirs: std::cell::RefCell::new(Vec::new()),
    });
    // Restore `/add-dir` working directories persisted for this session:
    // re-grant the file Read/Edit scope (no model disclosure — the persisted
    // conversation already carries the history).
    if !persisted_working_dirs.is_empty() {
        session.restore_working_dirs(persisted_working_dirs);
    }
    if let Err(error) = session
        .rebuild_spec
        .code_mode_runtime
        .start_dispatch_loop(Arc::downgrade(&session))
        .await
    {
        tracing::error!(%error, "failed to start Code Mode nested-tool dispatcher");
    }
    let active_sampling_config = session
        .chat_state_handle
        .get_sampling_config()
        .await
        .ok_or_else(|| {
            xai_grok_agent::AgentBuildError::InvalidConfig(
                "spawned session has no sampling configuration".to_string(),
            )
        })?;
    if let Some(message) = initial_model_persistence_message(
        persist_initial_model,
        session_model_id.clone(),
        active_sampling_config.provider,
        active_sampling_config.reasoning_effort,
        session.agent.borrow().definition().name.clone(),
        resolved_tool_policy,
    ) {
        let _ = session.notifications.persistence_tx.send(message);
    }
    drop(actor_build);
    let (actor_setup_timer, actor_setup_span) = spawn_await_step!("actor_setup");
    async {
        if owns_permission_manager {
            session.wire_permission_prompt_notification();
        }
        if goal_was_restored {
            let current_tokens = session.chat_state_handle.get_total_tokens().await as i64;
            let (tokens_used, finished_marginal) = session.goal_tokens(current_tokens);
            session.goal_notify_sender().emit_goal_updated(
                &mut session.goal_tracker.lock(),
                tokens_used,
                finished_marginal,
            );
        }
        session.emit_resolved_tool_overrides();
        {
            let drainer_session = session.clone();
            let mut sampler_event_rx = sampler_event_rx;
            tokio::task::spawn_local(async move {
                while let Some(event) = sampler_event_rx.recv().await {
                    drainer_session.handle_sampling_event(event).await;
                }
                tracing::debug!("sampler event drainer exiting (channel closed)");
            });
        }
        if !background_workflows_enabled {
            let drainer_session = session.clone();
            let Some(mut goal_update_rx) = session.goal_update_rx.borrow_mut().take() else {
                unreachable!("goal_update_rx must be Some at session spawn");
            };
            tokio::task::spawn_local(async move {
                while let Some(envelope) = goal_update_rx.recv().await {
                    let current_tokens =
                        drainer_session.chat_state_handle.get_total_tokens().await as i64;
                    drainer_session
                        .drain_goal_updates_with_extra(
                            current_tokens,
                            DrainPurpose::MidTurn,
                            vec![envelope],
                        )
                        .await;
                }
                tracing::debug!("goal update drainer exiting (channel closed)");
            });
        }
        {
            let snapshot = session.tool_metadata_snapshot.clone();
            let tool_index = crate::session::tool_index::Bm25ToolSearchIndex::new(snapshot);
            session
                .agent
                .borrow()
                .tool_bridge()
                .update_resource(xai_grok_tools::types::tool_index::ToolIndex(
                    std::sync::Arc::new(tool_index),
                ))
                .await;
        }
        if let Some(client) = managed_gateway_tool_client.clone() {
            session
                .agent
                .borrow()
                .tool_bridge()
                .update_resource(client)
                .await;
        }
        {
            let plan_path = session.plan_mode.lock().plan_file_path().to_path_buf();
            session
                .agent
                .borrow()
                .tool_bridge()
                .update_resource(xai_grok_tools::types::resources::PlanFilePath(plan_path))
                .await;
        }
        session.inject_deny_read_globs().await;
        if session.permissions.is_auto_mode() {
            session.wire_permission_auto_llm_classifier().await;
        }
        session
            .agent
            .borrow()
            .tool_bridge()
            .update_resource(
                xai_grok_tools::implementations::grok_build::workflow::WorkflowLaunchHandle(
                    session.workflow_launch_tx.clone(),
                ),
            )
            .await;
        if !background_workflows_enabled {
            session
                .agent
                .borrow()
                .tool_bridge()
                .update_resource(
                    xai_grok_tools::implementations::grok_build::update_goal::GoalUpdateHandle(
                        session.goal_update_tx.clone(),
                    ),
                )
                .await;
        }
        if let Some(ref display_cwd) = prompt_display_cwd {
            session
                .agent
                .borrow()
                .tool_bridge()
                .set_display_cwd(std::path::PathBuf::from(display_cwd))
                .await;
        }
    }
    .instrument(actor_setup_span)
    .await;
    drop(actor_setup_timer);
    if let Some(storage) = session
        .memory
        .storage()
        .filter(|storage| storage.mode().is_legacy())
    {
        crate::session::memory::init_sqlite_vec();
        let index_config = memory_config
            .as_ref()
            .map_or_else(Default::default, |mc| mc.index.clone());
        let embed_dims = memory_config
            .as_ref()
            .map_or(1024, |config| config.embedding.dimensions);
        let embedding_params = session.memory.backend_params.clone();
        let session_id_for_reindex = session_info.id.to_string();
        let chunks_added_counter = session.memory.chunks_added.clone();
        tokio::task::spawn_local(async move {
            let db_path = storage.workspace_dir().join("index.sqlite");
            if let Ok(mut index) = crate::session::memory::MemoryIndex::open_or_create(
                &db_path,
                storage.clone(),
                index_config,
                embed_dims,
            ) && let Ok(files) = storage.list_memory_files()
            {
                let reindex_start = std::time::Instant::now();
                let (mut total_added, mut total_updated, mut total_removed) = (0, 0, 0);
                for file in &files {
                    let source = storage.classify_source(file);
                    if let Ok(stats) = index.reindex_file(file, source) {
                        total_added += stats.added;
                        total_updated += stats.updated;
                        total_removed += stats.removed;
                    }
                }
                tracing::info!(
                    target: xai_grok_telemetry::memory_log::TARGET,
                    files = files.len(),
                    "MEMORY_REINDEX: background reindex complete"
                );
                let embedded_count = if let Some(params) = embedding_params
                    && let Some(provider) = params.make_embedding_provider().await
                {
                    crate::session::memory::embed_missing_chunks(&index, &provider).await
                } else {
                    0
                };
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::memory_telemetry::MemoryReindex {
                        session_id: session_id_for_reindex.clone(),
                        source: "init".to_owned(),
                        added: total_added,
                        updated: total_updated,
                        removed: total_removed,
                        embedded: embedded_count,
                        duration_ms: reindex_start.elapsed().as_millis() as u64,
                        trigger: "init".to_owned(),
                    },
                );
                chunks_added_counter
                    .fetch_add(total_added as u64, std::sync::atomic::Ordering::Relaxed);
            }
        });
    }
    if let Some(cancel) = sync_loop_cancel {
        tracing::info!(
            session_id = %session_info.id.0,
            "Spawning feedback sync loop"
        );
        let fm = feedback_manager.clone();
        tokio::spawn(async move {
            fm.run_sync_loop(cancel).await;
        });
    } else {
        tracing::debug!(
            session_id = %session_info.id.0,
            "No feedback client available, skipping sync loop"
        );
    }
    {
        use agent_client_protocol::Client as _;
        use xai_grok_tools::implementations::grok_build::ask_user_question::{
            AskUserQuestionExtRequest, AskUserQuestionExtResponse, UserQuestionError,
            UserQuestionResponse,
        };
        let gateway = session.notifications.gateway.clone();
        let session_id = session.session_info.id.clone();
        let current_prompt_mode = session.current_prompt_mode.clone();
        let pending_interactions = session.pending_interactions.clone();
        let session_for_hooks = session.clone();
        let mut user_question_rx = user_question_rx;
        tokio::task::spawn_local(async move {
            while let Some(mut request) = user_question_rx.recv().await {
                use xai_grok_tools::implementations::grok_build::ask_user_question::AskUserQuestionMode;
                let mode = match *current_prompt_mode.lock() {
                    PromptMode::Plan => AskUserQuestionMode::Plan,
                    _ => AskUserQuestionMode::Default,
                };
                let ext_req = AskUserQuestionExtRequest {
                    session_id: session_id.0.to_string(),
                    tool_call_id: request.tool_call_id.clone(),
                    questions: request.questions.clone(),
                    mode,
                };
                debug_assert!(
                    !ext_req.session_id.is_empty(),
                    "ask_user_question reverse-request must carry a non-empty sessionId (design §5.4)"
                );
                let ext_request = agent_client_protocol::ExtRequest::new(
                    "x.ai/ask_user_question",
                    serde_json::value::to_raw_value(&ext_req)
                        .expect("AskUserQuestionExtRequest serialization should not fail")
                        .into(),
                );
                session_for_hooks
                    .dispatch_notification_hook(
                        "elicitation_dialog",
                        Some("User question requested".into()),
                        None,
                        Some("info".into()),
                    )
                    .await;
                let questions_for_response = request.questions.clone();
                let tool_call_id = request.tool_call_id.clone();
                let result = {
                    let _pending_guard =
                        crate::session::pending_interaction::PendingInteractionGuard::new(
                            pending_interactions.clone(),
                            gateway.clone(),
                            session_id.clone(),
                            tool_call_id.clone(),
                            crate::session::pending_interaction::PendingKind::Question,
                        );
                    tokio::select! {
                        biased;
                        () = request.result_tx.closed() => {
                            tracing::info!(
                                %tool_call_id,
                                "ask_user_question tool receiver closed (timeout or cancel); abandoning ACP wait"
                            );
                            Ok(UserQuestionResponse::Cancelled)
                        }
                        acp_result = gateway.ext_method(ext_request) => {
                            match acp_result {
                                Ok(raw) => {
                                    match serde_json::from_str::<AskUserQuestionExtResponse>(
                                        raw.0.get(),
                                    ) {
                                        Ok(typed) => {
                                            Ok(typed.into_response(questions_for_response))
                                        }
                                        Err(e) => Err(UserQuestionError::MalformedResponse(
                                            e.to_string(),
                                        )),
                                    }
                                }
                                Err(e) => Err(UserQuestionError::TransportError(e.to_string())),
                            }
                        }
                    }
                };
                let _ = request.result_tx.send(result);
            }
        });
    }
    let (session_done_tx, session_done_rx) = tokio::sync::oneshot::channel::<()>();
    let telemetry_ctx = xai_grok_telemetry::session_ctx::TelemetryCtx::new(
        session.session_info.id.0.to_string(),
        session.tool_context.prompt_index.clone(),
    );
    if let Some(metrics) = harness_metrics {
        let hooks: Vec<super::telemetry::HookRegInfo> = session
            .hook_registry
            .borrow()
            .as_ref()
            .map(|reg| {
                reg.all_hooks()
                    .iter()
                    .map(|s| super::telemetry::HookRegInfo::from_spec(s))
                    .collect()
            })
            .unwrap_or_default();
        let telemetry_enabled = session.telemetry_enabled;
        tokio::spawn(async move {
            let ev = metrics.into_event(hooks).await;
            xai_grok_telemetry::session_ctx::log_event_dual(telemetry_enabled, ev);
        });
    }
    let status_line_enabled = session.status_line_enabled.clone();
    tokio::task::spawn_local(async move {
        xai_grok_telemetry::session_ctx::with_session_ctx(
            telemetry_ctx,
            run_session(
                session,
                cmd_rx,
                chat_state_event_rx,
                event_rx,
                fs_notify_config,
                codebase_indexes,
                index_root_for_session,
                fs_watch_caps,
            ),
        )
        .await;
        let _ = session_done_tx.send(());
    });
    Ok((
        SessionHandle {
            cmd_tx,
            persistence_tx: persistence.tx.clone(),
            current_prompt_id,
            pending_interactions,
            active_work: active_work.clone(),
            info: session_info,
            max_turns,
            resolved_tool_overrides,
            hunk_tracker_handle,
            chat_state_handle: chat_state_handle_for_handle,
            signals_handle,
            gateway_enabled,
            status_line_enabled,
            mcp_servers: admitted_mcp_servers,
            initial_client_mcp_servers,
            display_cwd: None,
            feedback_manager: feedback_manager.clone(),
            upload_queue: upload_queue.clone(),
            upload_failures_since_success: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            tool_context: tool_context_for_handle,
            model_id: session_model_id,
            context_window_selection,
            scheduler_background_loops,
            reasoning_effort: sampling_config.reasoning_effort,
            yolo_mode: session_yolo_mode,
            origin_client: origin_client.clone(),
            code_nav_enabled,
            ask_user_question_enabled,
            non_interactive: session_non_interactive,
            plan_mode: plan_mode.clone(),
            force_compact,
            permission_handle: permissions_for_handle,
            sandbox_mode_lease_registration,
            attribution_callback: attribution_callback_for_handle,
            agent_name: agent_name_for_handle,
            managed_mcp_proxy_base_url,
            session_default_agent_profile,
            allowed_subagent_types: allowed_subagent_types_for_handle,
            hook_registry: hook_registry_for_handle,
            workspace_ops: workspace_ops_for_handle,
            terminal_backend: Some(terminal_backend.clone()),
            tools_notification_handle: Some(tools_notification_handle.clone()),
            scheduler_handle: scheduler_handle_for_handle,
        },
        permission_events_rx,
        system_prompt,
        session_done_rx,
    ))
}
/// Handle for a session's dedicated thread. Stored separately from `SessionHandle`
/// (which derives `Clone`) because `JoinHandle` is not `Clone`.
pub struct SessionThread {
    join_handle: std::thread::JoinHandle<()>,
}
impl SessionThread {
    /// Check if the session thread has exited (panicked or finished).
    pub fn is_finished(&self) -> bool {
        self.join_handle.is_finished()
    }
    /// Construct from a raw `JoinHandle`. Used in tests.
    #[cfg(test)]
    pub fn from_handle(handle: std::thread::JoinHandle<()>) -> Self {
        Self {
            join_handle: handle,
        }
    }
}
/// Return type from the session thread's initialization, sent via oneshot.
struct SessionInitResult {
    handle: SessionHandle,
    permission_events_rx: mpsc::UnboundedReceiver<PermissionEvent>,
    system_prompt: String,
}
/// Spawn a session actor on a dedicated thread with its own tokio runtime and `LocalSet`.
///
/// The entire `spawn_session_actor` body runs on the session thread — the `!Send`
/// `SessionActor` is constructed there and never crosses a thread boundary. The
/// `Send` construction parameters are moved into the thread, and the `Send` results
/// (`SessionHandle`, `permission_events_rx`, `system_prompt`) are sent back to the
/// caller via a oneshot channel.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn spawn_session_on_thread(
    session_info: SessionInfo,
    session_bus_client: crate::session_bus::SessionBusClient,
    gateway: GatewaySender,
    sampling_config: SamplingConfig,
    credentials: xai_chat_state::Credentials,
    auth_method_id: crate::agent::auth_method::SharedAuthMethodId,
    auth_manager: Option<Arc<AuthManager>>,
    attribution_callback: Option<xai_grok_sampler::SharedAttributionCallback>,
    tool_context: ToolContext,
    mcp_servers: Vec<acp::McpServer>,
    initial_client_mcp_servers: Vec<acp::McpServer>,
    mcp_meta_config_map: McpMetaConfigMap,
    parent_mcp_pool: Option<crate::session::mcp_servers::SharedMcpPool>,
    acp_mcp_servers: Vec<crate::session::mcp_servers::AcpServerEntry>,
    support_permission: bool,
    telemetry_enabled: bool,
    auto_update: Option<bool>,
    persistence: PersistenceHandle,
    conversation: Vec<ConversationItem>,
    rewind_points_path: Option<std::path::PathBuf>,
    fs_notify_config: Option<ClientFsConfig>,
    initial_total_tokens: u64,
    startup_hints: StartupHints,
    client_type: ClientType,
    auto_compact_threshold_percent: u8,
    system_prompt_label: String,
    compaction_mode: xai_chat_state::CompactionMode,
    compaction_verbatim_input: bool,
    long_reasoning_reminder: crate::session::long_reasoning_reminder::LongReasoningReminder,
    compaction_tool_choice: crate::util::config::CompactionToolChoice,
    two_pass_enabled: bool,
    remote_compaction_v2: bool,
    buffering_settings: Option<BufferingSettings>,
    origin_client: Option<crate::http::OriginClientInfo>,
    codebase_indexes: std::sync::Arc<parking_lot::Mutex<CodebaseIndexManager>>,
    code_nav_enabled: bool,
    fs_watch_caps: fs_watch::FsWatchCapabilities,
    feedback_proxy_url: Option<String>,
    feedback_user_token: Option<String>,
    feedback_alpha_test_key: Option<String>,
    deployment_key: Option<String>,
    client_terminal_capable: bool,
    client_fs_capable: bool,
    gateway_enabled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    agent_definition: AgentDefinition,
    tool_mode_preference: Option<crate::agent::config::ToolModePreference>,
    resolved_tool_policy_override: Option<crate::session::tool_surface::ResolvedToolPolicy>,
    persist_initial_model: bool,
    session_default_agent_profile: Option<String>,
    skills_config: SkillsConfig,
    preloaded_skills: Option<Vec<xai_grok_tools::implementations::skills::types::SkillInfo>>,
    compat: CompatConfig,
    incremental_bash_output: bool,
    persisted_signals: Option<crate::session::signals::SessionSignals>,
    persisted_plan_mode: Option<crate::session::plan_mode::PlanModeSnapshot>,
    persisted_goal_mode: Option<crate::session::goal_tracker::GoalOrchestration>,
    persisted_workflow_runs: Vec<crate::session::workflow::store::RestoredWorkflowRun>,
    persisted_announcement_state: Option<crate::session::announcement_state::AnnouncementState>,
    memory_config: Option<crate::config::MemoryConfig>,
    loc_tracking_enabled: bool,
    feedback_flags: crate::session::feedback_manager::FeedbackFlags,
    managed_mcp_handle: crate::session::managed_mcp::ManagedMcpStateHandle,
    managed_mcp_proxy_base_url: String,
    session_model_id: acp::ModelId,
    session_yolo_mode: bool,
    session_auto_mode: bool,
    session_swarm_mode: bool,
    session_client_identifier: Option<String>,
    inference_idle_timeout_secs: u64,
    max_retries: Option<u32>,
    web_search_config: crate::agent::config::PreparedWebSearchConfig,
    web_fetch_config: xai_grok_tools::implementations::grok_build::web_fetch::WebFetchConfig,
    image_gen_config: xai_grok_tools::implementations::grok_build::image_gen::ImageGenConfig,
    video_gen_config: xai_grok_tools::implementations::grok_build::video_gen::VideoGenConfig,
    app_builder_deployer_config: xai_grok_tools::implementations::grok_build::deploy_app::AppBuilderDeployerConfig,
    write_file_enabled: bool,
    goal_enabled: bool,
    background_workflows_enabled: bool,
    subagents_enabled: bool,
    subagents_max_depth: u32,
    workflow_max_concurrent_agents: usize,
    ask_user_question_enabled: bool,
    client_hooks: crate::extensions::hooks::ClientHooks,
    prompt_display_cwd: Option<String>,
    subagent_toggle: std::collections::HashMap<String, bool>,
    persona_summaries: Vec<String>,
    prompt_audience: xai_grok_agent::prompt::context::PromptAudience,
    role_instructions: Option<String>,
    persona_instructions: Option<String>,
    disable_web_search: bool,
    backend_tools_enabled: bool,
    respect_gitignore: bool,
    path_not_found_hints: bool,
    tool_params_json: crate::session::agent_rebuild::ResolvedToolParamsJson,
    plugin_registry: Option<std::sync::Arc<xai_grok_agent::plugins::PluginRegistry>>,
    plugin_registry_handle: Option<xai_grok_agent::plugins::SharedPluginRegistryHandle>,
    models_manager: crate::agent::models::ModelsManager,
    parent_traceparent: Option<String>,
    inherited_permission_handle: Option<xai_grok_workspace::permission::PermissionHandle>,
    api_key_provider: Option<xai_grok_tools::types::SharedApiKeyProvider>,
    image_description_model: String,
    hook_registry_override: Option<std::sync::Arc<xai_grok_hooks::discovery::HookRegistry>>,
    workspace_ops: xai_grok_workspace::WorkspaceOps,
    cli_permission_rules: Vec<xai_grok_workspace::permission::types::PermissionRule>,
    todo_gate: bool,
    remote_settings: Option<crate::util::config::RemoteSettings>,
    laziness_debug_log: Option<std::path::PathBuf>,
    parent_terminal_backend: Option<
        std::sync::Arc<dyn xai_grok_tools::computer::types::TerminalBackend>,
    >,
    parent_scheduler_handle: Option<
        xai_grok_tools::implementations::grok_build::scheduler::types::SchedulerHandle,
    >,
    max_turns: Option<usize>,
    forked_tool_override: Option<Vec<ToolSpec>>,
    subagent_model_inheritance: crate::agent::config::Resolved<bool>,
    is_chat_kind: bool,
    sampling_gate: Option<Arc<tokio::sync::Semaphore>>,
) -> Result<
    (
        SessionHandle,
        mpsc::UnboundedReceiver<PermissionEvent>,
        String,
        SessionThread,
    ),
    acp::Error,
> {
    let (init_tx, init_rx) = tokio::sync::oneshot::channel::<
        Result<SessionInitResult, xai_grok_agent::AgentBuildError>,
    >();
    let sid = session_info.id.0.to_string();
    let thread_name = session_thread_name(&sid);
    const SESSION_THREAD_STACK_SIZE: usize = 8 * 1024 * 1024;
    let join_handle = std::thread::Builder::new()
        .name(thread_name)
        .stack_size(SESSION_THREAD_STACK_SIZE)
        .spawn(move || {
            let (initial_last_compaction, initial_prompt_texts) = {
                let session_dir = crate::session::persistence::session_dir(&session_info);
                let updates_path = session_dir.join("updates.jsonl");
                let initial_last_compaction = {
                    let _timer = xai_grok_telemetry::startup_step_timer_grouped!(
                        "spawn_actor",
                        "find_compaction_checkpoint"
                    );
                    crate::session::helpers::replay::find_latest_compaction_checkpoint(
                        &updates_path,
                    )
                    .ok()
                    .flatten()
                    .map(|cp| cp.prompt_index_at_compaction)
                };
                let initial_prompt_texts = {
                    let _timer = xai_grok_telemetry::startup_step_timer_grouped!(
                        "spawn_actor",
                        "load_user_prompts"
                    );
                    SessionActor::load_user_prompts_from_updates(&updates_path).unwrap_or_default()
                };
                (initial_last_compaction, initial_prompt_texts)
            };
            let rt = match build_session_runtime() {
                Ok(rt) => rt,
                Err(e) => {
                    tracing::error!(
                        error = %e,
                        "failed to build session runtime (resource exhaustion?)"
                    );
                    let _ = init_tx.send(Err(xai_grok_agent::AgentBuildError::RuntimeBuild(e)));
                    return;
                }
            };
            let local = tokio::task::LocalSet::new();
            local.block_on(&rt, async move {
                let _trace_span = parent_traceparent.as_ref().map(|tp| {
                    let meta = serde_json::json!({ "traceparent": tp })
                        .as_object()
                        .cloned()
                        .unwrap_or_default();
                    let span = xai_file_utils::trace_context::span_from_meta_traceparent(&meta);
                    span.entered()
                });
                let (handle, permission_events_rx, system_prompt, session_done_rx) =
                    match spawn_session_actor(
                        session_info,
                        session_bus_client,
                        gateway,
                        sampling_config,
                        credentials,
                        auth_method_id,
                        auth_manager,
                        attribution_callback,
                        tool_context,
                        mcp_servers,
                        initial_client_mcp_servers,
                        mcp_meta_config_map,
                        parent_mcp_pool,
                        acp_mcp_servers,
                        support_permission,
                        telemetry_enabled,
                        auto_update,
                        persistence,
                        conversation,
                        rewind_points_path,
                        initial_last_compaction,
                        initial_prompt_texts,
                        fs_notify_config,
                        initial_total_tokens,
                        startup_hints,
                        client_type,
                        auto_compact_threshold_percent,
                        system_prompt_label,
                        compaction_mode,
                        compaction_verbatim_input,
                        long_reasoning_reminder,
                        compaction_tool_choice,
                        two_pass_enabled,
                        remote_compaction_v2,
                        buffering_settings,
                        origin_client,
                        codebase_indexes,
                        code_nav_enabled,
                        fs_watch_caps,
                        feedback_proxy_url,
                        feedback_user_token,
                        feedback_alpha_test_key,
                        deployment_key,
                        client_terminal_capable,
                        client_fs_capable,
                        gateway_enabled,
                        agent_definition,
                        tool_mode_preference,
                        resolved_tool_policy_override,
                        persist_initial_model,
                        session_default_agent_profile,
                        skills_config,
                        preloaded_skills,
                        compat,
                        incremental_bash_output,
                        persisted_signals,
                        persisted_plan_mode,
                        persisted_goal_mode,
                        persisted_workflow_runs,
                        persisted_announcement_state,
                        memory_config,
                        loc_tracking_enabled,
                        feedback_flags,
                        managed_mcp_handle,
                        managed_mcp_proxy_base_url,
                        session_model_id,
                        session_yolo_mode,
                        session_auto_mode,
                        session_swarm_mode,
                        session_client_identifier,
                        inference_idle_timeout_secs,
                        max_retries,
                        web_search_config,
                        web_fetch_config,
                        image_gen_config,
                        video_gen_config,
                        app_builder_deployer_config,
                        write_file_enabled,
                        goal_enabled,
                        background_workflows_enabled,
                        subagents_enabled,
                        subagents_max_depth,
                        workflow_max_concurrent_agents,
                        ask_user_question_enabled,
                        client_hooks,
                        prompt_display_cwd,
                        subagent_toggle,
                        persona_summaries,
                        prompt_audience,
                        role_instructions,
                        persona_instructions,
                        disable_web_search,
                        backend_tools_enabled,
                        respect_gitignore,
                        path_not_found_hints,
                        tool_params_json,
                        plugin_registry,
                        plugin_registry_handle,
                        models_manager,
                        inherited_permission_handle,
                        api_key_provider,
                        image_description_model,
                        hook_registry_override,
                        workspace_ops,
                        cli_permission_rules,
                        todo_gate,
                        remote_settings,
                        laziness_debug_log,
                        parent_terminal_backend,
                        parent_scheduler_handle,
                        max_turns,
                        forked_tool_override,
                        subagent_model_inheritance,
                        is_chat_kind,
                        sampling_gate,
                    )
                    .await
                    {
                        Ok(result) => result,
                        Err(e) => {
                            let _ = init_tx.send(Err(e));
                            return;
                        }
                    };
                let _ = init_tx.send(Ok(SessionInitResult {
                    handle,
                    permission_events_rx,
                    system_prompt,
                }));
                let _ = session_done_rx.await;
            });
        });
    let join_handle = match join_handle {
        Ok(h) => h,
        Err(e) => {
            tracing::error!(
                error = %e,
                "failed to spawn session thread (thread/PID limit or memory pressure?)"
            );
            return Err(
                acp::Error::internal_error().data(format!("failed to spawn session thread: {e}"))
            );
        }
    };
    let init = init_rx
        .await
        .map_err(|_| {
            tracing::error!("Session thread panicked during initialization");
            acp::Error::internal_error().data("session thread panicked during initialization")
        })?
        .map_err(|e| {
            acp::Error::internal_error().data(format!("session initialization failed: {e}"))
        })?;
    Ok((
        init.handle,
        init.permission_events_rx,
        init.system_prompt,
        SessionThread { join_handle },
    ))
}
/// Production [`crate::session::mcp_restart::RestartActions`] impl.
///
/// Captured by the dispatcher task at session startup when
/// `mcp.auto_restart=true`. Holds an `Arc<SessionActor>` plus the
/// dispatcher's `SharedShutdownState` so:
///
/// - `is_stdio_server_configured` resolves against
///   [`SessionActor::is_stdio_server_configured`] (which reads
///   `McpState::configs`).
/// - `is_in_shutting_down` peeks at the dispatcher's set.
/// - `respawn_stdio` delegates to
///   [`SessionActor::respawn_stdio`] (re-runs `start_mcp_server`,
///   handshake, liveness arm, owned_clients swap).
/// - `push_status` forwards directly via the session's gateway.
pub(crate) struct SessionRestartActions {
    session: Arc<SessionActor>,
    shutdown: crate::session::mcp_dispatcher::SharedShutdownState,
}
impl SessionRestartActions {
    pub(crate) fn new(
        session: Arc<SessionActor>,
        shutdown: crate::session::mcp_dispatcher::SharedShutdownState,
    ) -> Self {
        Self { session, shutdown }
    }
}
#[async_trait::async_trait(?Send)]
impl crate::session::mcp_restart::RestartActions for SessionRestartActions {
    async fn is_stdio_server_configured(&self, server: &str) -> bool {
        self.session.is_stdio_server_configured(server).await
    }
    fn is_in_shutting_down(&self, server: &str) -> bool {
        self.shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_shutting_down(server)
    }
    async fn respawn_stdio(&self, server: &str) -> Result<(), String> {
        self.session.respawn_stdio(server).await
    }
    async fn is_http_server_configured(&self, server: &str) -> bool {
        self.session.is_http_server_configured(server).await
    }
    async fn reset_http_client(&self, server: &str) -> Result<(), String> {
        self.session.reset_http_client(server).await
    }
    fn unregister_server_tools(&self, server: &str) {
        self.session.unregister_server_tools(server);
    }
    fn push_status(&self, payload: &crate::session::mcp_dispatcher::McpServerStatusPayload) {
        crate::session::mcp_restart::forward_status(&self.session.notifications.gateway, payload);
    }
    fn begin_restart(&self, server: &str) -> bool {
        self.shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .begin_restart(server.to_string())
    }
    fn end_restart(&self, server: &str) {
        self.shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .end_restart(server);
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemoryStorageSelection {
    Enabled,
    DisabledByConfig,
    UnavailableForEphemeralWorkspace,
}
fn select_memory_storage(
    storage: Option<&crate::session::memory::MemoryStorage>,
    memory_config: Option<&crate::config::MemoryConfig>,
) -> MemoryStorageSelection {
    let Some((storage, config)) = storage.zip(memory_config) else {
        return MemoryStorageSelection::DisabledByConfig;
    };
    if storage.mode().is_v2() && storage.is_ephemeral() {
        return MemoryStorageSelection::UnavailableForEphemeralWorkspace;
    }
    let enabled = config.enabled
        && (storage.mode().is_legacy()
            || (config.v2.rollout != crate::config::MemoryV2Rollout::Off
                && config.v2.file_writes_enabled));
    if !enabled {
        return MemoryStorageSelection::DisabledByConfig;
    }
    MemoryStorageSelection::Enabled
}
fn memory_v2_exposed(memory_config: Option<&crate::config::MemoryConfig>) -> bool {
    memory_config.is_some_and(|config| config.mode.is_v2() && config.v2.can_expose_memory())
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TerminalBackendKind {
    ReuseParent,
    AcpClient,
    LocalPersistent,
    LocalNonPersistent,
}
fn select_terminal_backend_kind(
    is_subagent: bool,
    has_parent_backend: bool,
    client_terminal_capable: bool,
    has_gateway: bool,
    cursor_harness: bool,
) -> TerminalBackendKind {
    if is_subagent && has_parent_backend {
        TerminalBackendKind::ReuseParent
    } else if client_terminal_capable && has_gateway {
        TerminalBackendKind::AcpClient
    } else if cursor_harness {
        TerminalBackendKind::LocalPersistent
    } else {
        TerminalBackendKind::LocalNonPersistent
    }
}
/// Recovers `prefix_carries_fallback_date` on resume, which skips the prefix rebuild. Fail-safe: any
/// user item with both `<user_info>` and the date marker counts as stamped, so it may over-keep the
/// reminder but never suppresses a dated session.
fn resumed_prefix_carries_fallback_date(
    template_surfaces_local_date: bool,
    conversation: &[ConversationItem],
) -> bool {
    if template_surfaces_local_date {
        return false;
    }
    conversation.iter().any(|item| {
        let ConversationItem::User(u) = item else {
            return false;
        };
        let contains = |needle: &str| {
            u.content.iter().any(|part| {
                matches!(
                    part,
                    xai_grok_sampling_types::conversation::ContentPart::Text { text }
                        if text.contains(needle)
                )
            })
        };
        contains("<user_info>") && contains(crate::session::user_message::USER_INFO_DATE_MARKER)
    })
}
#[cfg(test)]
mod resumed_prefix_fallback_tests {
    use super::resumed_prefix_carries_fallback_date;
    use crate::session::user_message::USER_INFO_DATE_MARKER;
    use xai_grok_sampling_types::conversation::ConversationItem;
    #[test]
    fn resumed_prefix_fallback_detection_is_fail_safe() {
        let with_date = vec![ConversationItem::user(format!(
            "<user_info>\n{USER_INFO_DATE_MARKER} 2024-01-01\n</user_info>"
        ))];
        let without_date = vec![ConversationItem::user(
            "<user_info>\nWorkspace: /x\n</user_info>",
        )];
        let spoofed_leading_user_info = vec![
            ConversationItem::user("<user_info>\nWorkspace: /x\n</user_info>"),
            ConversationItem::user(format!(
                "<user_info>\n{USER_INFO_DATE_MARKER} 2024-01-01\n</user_info>"
            )),
        ];
        let leading_noise = vec![
            ConversationItem::user("project instructions: do the thing"),
            ConversationItem::user(format!(
                "<user_info>\n{USER_INFO_DATE_MARKER} 2024-01-01\n</user_info>"
            )),
        ];
        assert!(resumed_prefix_carries_fallback_date(false, &with_date));
        assert!(!resumed_prefix_carries_fallback_date(false, &without_date));
        assert!(resumed_prefix_carries_fallback_date(
            false,
            &spoofed_leading_user_info
        ));
        assert!(resumed_prefix_carries_fallback_date(false, &leading_noise));
        assert!(!resumed_prefix_carries_fallback_date(true, &with_date));
    }
}
#[cfg(test)]
mod memory_storage_select_tests {
    use super::{MemoryStorageSelection, memory_v2_exposed, select_memory_storage};
    use crate::config::{MemoryConfig, MemoryMode, MemoryV2Rollout};
    use crate::session::memory::MemoryStorage;
    use std::path::Path;
    fn config(mode: MemoryMode) -> MemoryConfig {
        MemoryConfig {
            enabled: true,
            mode,
            ..MemoryConfig::default()
        }
    }
    #[test]
    fn memory_v2_prompt_exposure_follows_rollout_stage() {
        let with_rollout = |rollout| {
            let mut config = config(MemoryMode::V2);
            config.v2.rollout = rollout;
            config
        };
        assert!(!memory_v2_exposed(None));
        assert!(!memory_v2_exposed(Some(&config(MemoryMode::Legacy))));
        assert!(!memory_v2_exposed(Some(&with_rollout(
            MemoryV2Rollout::Shadow
        ))));
        assert!(memory_v2_exposed(Some(&with_rollout(
            MemoryV2Rollout::Active
        ))));
    }
    #[test]
    fn v2_storage_is_unavailable_only_for_ephemeral_workspaces() {
        let temp_cwd = std::env::temp_dir().join("qa-scratch");
        let v2_temp = MemoryStorage::new_for_mode(&temp_cwd, None, MemoryMode::V2);
        assert!(v2_temp.is_ephemeral());
        assert_eq!(
            select_memory_storage(Some(&v2_temp), Some(&config(MemoryMode::V2))),
            MemoryStorageSelection::UnavailableForEphemeralWorkspace
        );
        let mut disabled_v2 = config(MemoryMode::V2);
        disabled_v2.enabled = false;
        assert_eq!(
            select_memory_storage(Some(&v2_temp), Some(&disabled_v2)),
            MemoryStorageSelection::UnavailableForEphemeralWorkspace
        );
        let legacy_temp = MemoryStorage::new_for_mode(&temp_cwd, None, MemoryMode::Legacy);
        assert_eq!(
            select_memory_storage(Some(&legacy_temp), Some(&config(MemoryMode::Legacy))),
            MemoryStorageSelection::Enabled
        );
        let v2_project =
            MemoryStorage::new_for_mode(Path::new("/home/user/project"), None, MemoryMode::V2);
        assert_eq!(
            select_memory_storage(Some(&v2_project), Some(&config(MemoryMode::V2))),
            MemoryStorageSelection::Enabled
        );
    }
}
#[cfg(test)]
mod terminal_backend_select_tests {
    use super::{TerminalBackendKind, select_terminal_backend_kind};
    #[test]
    fn subagent_with_parent_reuses_parent() {
        assert_eq!(
            select_terminal_backend_kind(true, true, true, true, true),
            TerminalBackendKind::ReuseParent
        );
    }
    #[test]
    fn subagent_without_parent_falls_through() {
        assert_eq!(
            select_terminal_backend_kind(true, false, true, true, true),
            TerminalBackendKind::AcpClient
        );
        assert_eq!(
            select_terminal_backend_kind(true, false, false, true, true),
            TerminalBackendKind::LocalPersistent
        );
    }
    #[test]
    fn non_subagent_never_reuses_parent() {
        assert_eq!(
            select_terminal_backend_kind(false, true, false, false, true),
            TerminalBackendKind::LocalPersistent
        );
    }
    #[test]
    fn client_terminal_uses_acp_only_with_gateway() {
        assert_eq!(
            select_terminal_backend_kind(false, false, true, true, true),
            TerminalBackendKind::AcpClient
        );
        assert_eq!(
            select_terminal_backend_kind(false, false, true, false, true),
            TerminalBackendKind::LocalPersistent
        );
    }
    #[test]
    fn local_session_cursor_harness_selects_persistent_backend() {
        assert_eq!(
            select_terminal_backend_kind(false, false, false, false, true),
            TerminalBackendKind::LocalPersistent
        );
        assert_eq!(
            select_terminal_backend_kind(false, false, false, false, false),
            TerminalBackendKind::LocalNonPersistent
        );
    }

    #[test]
    fn session_thread_name_handles_multibyte_utf8_at_byte_8_without_panicking() {
        use super::session_thread_name;
        assert_eq!(session_thread_name("01960a1b-2c3d"), "ses-01960a1b");
        assert_eq!(session_thread_name("short"), "ses-short");
        // 'é' is 2 bytes at indices 7..9, splitting byte 8.
        assert_eq!(session_thread_name("aaaaaaaé"), "ses-aaaaaaa");
        // 4-byte emoji at indices 6..10, splitting byte 8.
        assert_eq!(session_thread_name("aaaaaa🚀z"), "ses-aaaaaa");
        // All multi-byte characters.
        assert_eq!(session_thread_name("🚀🚀🚀"), "ses-🚀🚀");
    }
}

/// Build an OS thread name from a session id prefix using UTF-8 char-boundary-safe
/// slicing (at most 8 bytes after `"ses-"`, keeping total <= 12 bytes).
fn session_thread_name(sid: &str) -> String {
    let mut end = sid.len().min(8);
    while !sid.is_char_boundary(end) {
        end -= 1;
    }
    format!("ses-{}", &sid[..end])
}
