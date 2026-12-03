//! Shell child runtime adapter and presentation.
//!
//! Lifecycle state and command scheduling live in the shared
//! `xai-grok-tools` coordinator actor. This module keeps shell-specific
//! child-session construction, ACP presentation, persistence, and trace work.
//!
//! ## Design
//!
//! - `run_shell_child()` runs one shell child behind `ChildRunner`.
//! - Pending/active/completed, waiters, deadlines, and cancellation are actor-owned.
//! - Child sessions share the parent's hunk tracker, filesystem, terminal, and env
//!   so that edits, bash commands, and file reads go through the same backends.
use crate::agent::config::{resolve_credentials, sampling_config_for_model};
use crate::extensions::notification::{SessionNotification, SessionUpdate};
use crate::session::{
    self, SessionCommand, SessionHandle, SessionThread,
    commands::{PromptCompletionKind, PromptTurnResult as SubagentPromptTurnResult},
    fs_watch::FsWatchCapabilities,
    info::Info as SessionInfo,
};
use crate::terminal::AsyncTerminalRunner;
use crate::tools::ToolContext;
use crate::upload::trace::{
    GCS_SCHEMA_VERSION, PromptMetadata, TurnResultMetadata, local_sandbox_telemetry,
    upload_metadata, upload_session_state, upload_subagent_metadata, upload_turn_result,
};
use crate::upload::turn::{PromptTraceContext, complete_prompt_trace};
use agent_client_protocol as acp;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xai_acp_lib::AcpAgentGatewaySender as GatewaySender;
use xai_grok_agent::config::{McpInheritance, ModelOverride, PermissionMode};
use xai_grok_sampling_types::ReasoningEffort;
use xai_grok_sampling_types::conversation::ConversationItem;
use xai_grok_session_events::types::CancellationCategory;
use xai_grok_subagent_resolution::ResumeSourceData;
use xai_grok_tools::implementations::grok_build;
use xai_grok_tools::implementations::grok_build::monitor::types::MonitorEventBuffer;
use xai_grok_tools::implementations::grok_build::task::coordinator::{
    ChildCompletion, ChildControl, ChildRunOutput, LocalBoxFuture, StartedChild, SubagentProgress,
};
use xai_grok_tools::implementations::grok_build::task::types::*;
use xai_grok_tools::types::tool::ToolKind;
use xai_grok_workspace::file_system::AsyncFileSystem;
use xai_hunk_tracker::HunkTrackerHandle;
mod antigravity_acp_runner;
mod attempt_runner;
mod child_runtime;
mod handle_request;
mod prompt_turn_receipt;
mod prompt_turn_result;
pub(crate) use handle_request::run_shell_child;
pub(crate) use prompt_turn_receipt::PromptTurnReceipt;
/// How the child session's initial context was bootstrapped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InitialContextSource {
    /// Fresh session — no inherited history.
    New,
    /// Parent history as `<background_context>` (harness-only chat-prefix fork).
    Forked,
    /// Resumed from a previously completed peer subagent. The child inherits
    /// the source's raw transcript, tool state, and model. System prompt and
    /// prompt context are freshly rendered from the current agent definition.
    Resumed,
}
/// Captured parent-side tier inputs for resolving
/// `auto_compact_threshold_percent` once the subagent's actual model id is
/// known. Stored on [`SubagentSpawnContext`] so the resolver can run at
/// spawn time and the per-model lookup honors the SUBAGENT's model rather
/// than the parent's.
#[derive(Debug, Clone, Default)]
pub(crate) struct AutoCompactThresholdTiers {
    /// `cfg.session.auto_compact_threshold_percent` (user global TOML).
    pub user_session: Option<u8>,
    /// Subset of `cfg.config_models` whose `auto_compact_threshold_percent`
    /// is set, keyed by the model entry's id (the table key in
    /// `[model.<id>]`). Looked up by the subagent's resolved model id at
    /// spawn time so user per-model overrides for the subagent's model are
    /// honored (not just the parent's).
    pub user_per_model: std::collections::HashMap<String, u8>,
    /// `cfg.remote_settings.auto_compact_threshold_percent` (GB global).
    pub remote_global: Option<u8>,
}
impl AutoCompactThresholdTiers {
    /// Slice the parent's `Config` into the four tier inputs we'll resolve
    /// against later. Only fields relevant to the auto-compact threshold
    /// are captured; the parent's `Config` is not held by reference.
    pub(crate) fn capture(cfg: &crate::agent::config::Config) -> Self {
        let user_per_model = cfg
            .config_models
            .iter()
            .filter_map(|(k, v)| v.auto_compact_threshold_percent.map(|t| (k.clone(), t)))
            .collect();
        Self {
            user_session: cfg.session.auto_compact_threshold_percent,
            user_per_model,
            remote_global: cfg
                .remote_settings
                .as_ref()
                .and_then(|r| r.auto_compact_threshold_percent),
        }
    }
}
/// Everything the coordinator needs from MvpAgent to spawn a child session.
/// Avoids passing `&MvpAgent` (which would require the coordinator to know
/// about the full agent struct). Built by `MvpAgent::build_subagent_spawn_context()`.
pub(crate) struct SubagentSpawnContext {
    /// Parent's LSP runtime — inherited via ToolContext, same as fs/terminal.
    pub lsp: Option<std::sync::Arc<dyn xai_grok_tools::implementations::lsp::LspBackend>>,
    /// Root session's process scope, inherited so the subagent's own child
    /// processes are reaped when the parent session closes. It is the root's
    /// (not an intermediate parent's) because xai-grok-tools task/coordinator.rs
    /// `handle_command`'s Spawn arm re-parents nested Spawn requests to the root
    /// parent, so every subagent resolves back to the root session.
    pub process_scope: Option<xai_tty_utils::ProcessScope>,
    /// Parent's client-registered hooks, inherited so the subagent's tool calls hit the
    /// same PreToolUse gate and its events fire the same observe hooks over the parent's
    /// connection. Empty when the parent has none. Filled by the coordinator after the
    /// context is built (an async snapshot from the parent session actor).
    pub client_hooks: crate::extensions::hooks::ClientHooks,
    pub sampling_config: xai_grok_sampler::SamplerConfig,
    pub managed_mcp_proxy_base_url: String,
    /// The staging auth header value propagated from the parent. Used
    /// when materialising subagent `SamplerConfig`s for auth-flow tracking
    /// and for `inject_url_derived_headers` in the construction helpers.
    pub alpha_test_key: Option<String>,
    pub auth_method_id: acp::AuthMethodId,
    pub model_id: acp::ModelId,
    pub auth: Option<crate::auth::GrokAuth>,
    pub parent_cwd: PathBuf,
    pub parent_session_id: String,
    pub active_message_telemetry: crate::session::telemetry::ActiveAgentMessageTelemetrySource,
    /// The parent's cutoff at spawn, applied to the child's first turn. `None` if unset.
    pub inherited_tool_overrides: Option<xai_grok_sampling_types::ToolOverrides>,
    pub yolo_mode: bool,
    pub subagent_event_tx: mpsc::UnboundedSender<SubagentEvent>,
    pub subagent_coordinator_sender: Option<grok_build::task::backend::SubagentCoordinatorSender>,
    pub sampling_gate: Option<Arc<tokio::sync::Semaphore>>,
    pub parent_depth: u32,
    pub subagents_max_depth: u32,
    pub workflow_max_concurrent_agents: usize,
    /// Inference idle timeout (secs), resolved from the parent's model config at spawn-context creation time.
    pub inference_idle_timeout_secs: u64,
    /// Tier inputs for resolving `auto_compact_threshold_percent` at
    /// spawn time — once the subagent's actual model id is known.
    /// Lazy because the subagent may be assigned a different model from
    /// the parent (via `[subagents.models]` or `AgentDefinition.model`);
    /// we want the resolver's per-model
    /// tiers to be looked up against the SUBAGENT's model, not the
    /// parent's. Call [`Self::resolve_auto_compact_threshold_percent`]
    /// once the subagent's `effective_sampling_config.model` is known.
    pub auto_compact_threshold_tiers: AutoCompactThresholdTiers,
    /// Parent's hunk tracker handle — cheap Clone, backed by an mpsc channel
    /// to the parent's HunkTrackerActor. Subagent edits are attributed to
    /// the same hunk tracker so the parent sees all file changes.
    pub hunk_tracker_handle: HunkTrackerHandle,
    /// Parent's hunk-tracking gate, inherited so a disabled parent's subagent
    /// also skips the per-event forward instead of paying it into a noop handle.
    pub hunk_tracking_enabled: bool,
    /// Parent's filesystem implementation (LocalFs or AcpSessionFs).
    /// Shared so the child reads/writes the same working tree.
    pub fs: Arc<dyn AsyncFileSystem>,
    /// Parent's terminal runner — shared so bash commands run in the
    /// same terminal environment (env vars, cwd, color settings).
    pub terminal: Arc<dyn AsyncTerminalRunner>,
    /// Parent's terminal backend — shared so background tasks, monitors, and
    /// scheduled tasks survive subagent exit. When `Some`, the subagent session
    /// reuses this backend instead of creating a new `LocalTerminalBackend`.
    pub parent_terminal_backend: Option<Arc<dyn xai_grok_tools::computer::types::TerminalBackend>>,
    /// Parent's notification handle for reparenting on subagent exit.
    /// When a subagent exits, its surviving tasks (monitors, bg commands)
    /// need their notification handles swapped to this so events route
    /// to the parent's notification bridge.
    pub parent_notification_handle:
        Option<xai_grok_tools::notification::types::ToolNotificationHandle>,
    /// Parent's scheduler handle. When `Some`, the subagent reuses the
    /// parent's scheduler actor so scheduled tasks survive subagent exit.
    pub parent_scheduler_handle:
        Option<xai_grok_tools::implementations::grok_build::scheduler::types::SchedulerHandle>,
    /// Parent's session environment variables (.envrc + color settings).
    /// Shared so the child inherits the same env without re-loading.
    pub session_env: Arc<HashMap<String, String>>,
    /// Parent's memory config — shared so the child can access the same
    /// cross-session memory store.
    pub memory_config: Option<crate::config::MemoryConfig>,
    /// Resolved backend config for web_search.
    pub web_search_config: crate::agent::config::PreparedWebSearchConfig,
    /// Resolved config for web fetch.
    pub web_fetch_config: xai_grok_tools::implementations::grok_build::web_fetch::WebFetchConfig,
    /// Image generation config (parent-inherited).
    pub image_gen_config: xai_grok_tools::implementations::grok_build::image_gen::ImageGenConfig,
    /// Resolved config for video generation.
    pub video_gen_config: xai_grok_tools::implementations::grok_build::video_gen::VideoGenConfig,
    /// Resolved config for the deploy service.
    pub app_builder_deployer_config:
        xai_grok_tools::implementations::grok_build::deploy_app::AppBuilderDeployerConfig,
    /// Whether the write_file tool is enabled.
    pub write_file_enabled: bool,
    /// Whether goal mode (`/goal`) is enabled.
    pub goal_enabled: bool,
    pub background_workflows_enabled: bool,
    /// Whether the `ask_user_question` tool is exposed to this subagent,
    /// inherited from the parent session (see `build_subagent_spawn_context`).
    pub ask_user_question_enabled: bool,
    /// Whether the parent session is non-interactive (headless `-p` / SDK),
    /// copied onto the child's `StartupHints` so its ask_user_question also
    /// returns no-operator text instead of pretending a user declined.
    pub parent_non_interactive: bool,
    /// Parent session command channel. Carries lifecycle notifications the
    /// parent persists (`SubagentSpawned` / `SubagentFinished`) and — when
    /// goal mode is on — transient `SubagentProgress` ticks the parent
    /// consumes for token accounting without persisting.
    pub parent_cmd_tx: Option<mpsc::UnboundedSender<SessionCommand>>,
    /// Parent session info — used to locate parent session directory.
    pub parent_session_info: Option<SessionInfo>,
    /// Subagent roles config for role-based config layering.
    pub subagent_roles:
        std::collections::HashMap<String, xai_grok_subagent_resolution::config::SubagentRole>,
    /// Subagent personas config for persona/SOUL layering.
    pub subagent_personas:
        std::collections::HashMap<String, xai_grok_subagent_resolution::config::SubagentPersona>,
    /// Parent session's ChatStateHandle — used to read the actual live
    /// sampling config and credentials from the parent session actor (async).
    /// Cheap Clone (mpsc sender). `None` when parent SessionHandle not found.
    pub parent_chat_state: Option<xai_chat_state::ChatStateHandle>,
    /// Parent session's resolved turn limit, for subagent inheritance.
    pub parent_max_turns: Option<usize>,
    /// All available models for resolving model IDs from overrides.
    pub available_models: indexmap::IndexMap<String, crate::agent::config::ModelEntry>,
    /// Per-subagent model ID overrides from config.toml `[subagents.models]`.
    pub subagent_model_overrides: std::collections::HashMap<String, String>,
    /// Per-subagent enable/disable toggles from config.toml `[subagents.toggle]`.
    /// Omitted agents default to enabled (`true`).
    pub subagent_toggle: std::collections::HashMap<String, bool>,
    /// Whether web search is force-disabled via `--disable-web-search`.
    /// Inherited from the parent session.
    pub disable_web_search: bool,
    /// Whether the runtime turn-end TodoGate is force-enabled via
    /// `--todo-gate`. Inherited from the parent session.
    pub todo_gate: bool,
    /// Remote settings snapshot from the parent session. Used to resolve
    /// `ReminderPolicy.todo_gate` (CLI > remote > default) for the subagent.
    pub remote_settings: Option<crate::util::config::RemoteSettings>,
    /// Inherited `--laziness-debug-log <path>` from the parent session.
    /// Subagent classifier fires append to the same log file. `None`
    /// when the parent did not enable debug mode.
    pub laziness_debug_log: Option<std::path::PathBuf>,
    pub backend_tools_enabled: bool,
    /// Whether tools should respect `.gitignore` patterns.
    /// Inherited from the parent session.
    pub respect_gitignore: bool,
    /// Whether to enrich path-not-found errors with hints.
    /// Inherited from the parent session.
    pub path_not_found_hints: bool,
    /// Plugin registry for plugin-aware agent lookup.
    pub plugin_registry: Option<std::sync::Arc<xai_grok_agent::plugins::PluginRegistry>>,
    /// Shared models manager for etag-triggered refresh.
    pub models_manager: crate::agent::models::ModelsManager,
    /// Pre-resolved file tool overrides (hashline vs standard) from the parent.
    /// `None` means use the standard (default) file tools.
    pub file_tool_overrides: Option<Vec<xai_grok_tools::registry::types::ToolConfig>>,
    /// Parent session's agent config snapshot.
    pub agent_config: Option<crate::agent::config::Config>,
    /// GCS bucket URL for trace uploads.
    /// For proxy upload mode this is a placeholder — the actual bucket
    /// is determined by the proxy from user ACLs.
    pub gcs_bucket_url: Option<String>,
    /// GCS upload method (direct or proxy).
    pub gcs_upload_method: Option<crate::session::repo_changes::UploadMethod>,
    /// Sticky export boundary shared with the parent session tree.
    pub provider_boundary: crate::session::persistence::ProviderBoundary,
    /// Direct channel used to persist provider use without changing the
    /// parent's active model.
    pub parent_persistence_tx:
        Option<tokio::sync::mpsc::UnboundedSender<crate::session::persistence::PersistenceMsg>>,
    pub hook_registry: Option<std::sync::Arc<xai_grok_hooks::discovery::HookRegistry>>,
    pub permission_handle: Option<xai_grok_workspace::permission::PermissionHandle>,
    pub worktree_type: crate::util::config::WorktreeType,
    pub api_key_provider: Option<xai_grok_tools::types::SharedApiKeyProvider>,
    pub image_description_model: String,
    /// Dual-mode workspace operations handle.
    pub workspace_ops: xai_grok_workspace::WorkspaceOps,
    pub auth_manager: std::sync::Arc<crate::auth::AuthManager>,
    /// The parent SessionActor's live
    /// `Auth401AttributionCallback`, captured at spawn time.
    /// Subagents inherit this so the child's `OaiCompatClient` 401
    /// sites emit attribution under the parent's session id, joined
    /// with the parent's live `AuthManager`.
    ///
    /// Note: this is the load-bearing source of the inherited
    /// callback. Reading from `ctx.sampling_config.attribution_callback`
    /// would not work because the baseline `MvpAgent.sampling_config`
    /// goes through `agent/config.rs::sampling_config_for_model`
    /// which always sets that field to `None`.
    pub attribution_callback: Option<xai_grok_sampler::SharedAttributionCallback>,
    /// Parent session's agent name (e.g. "grok-build").
    pub parent_agent_name: Option<String>,
    /// `agent_type` of the parent's current model — the harness-flavor fallback
    /// when `parent_agent_name` is not a recognized harness, e.g. a custom
    /// client profile keeps its own name but runs a strict-harness model.
    /// `None` when the model is not in the catalog.
    pub parent_model_agent_type: Option<String>,
    pub allowed_subagent_types: Option<Vec<String>>,
    /// Parent's MCP server configs for resolving named references in agent mcpServers.
    ///
    /// NOTE: This is a snapshot from `SessionHandle` (populated at spawn_session_actor
    /// time). Servers added later via `UpdateMcpServers` (managed MCPs, plugin reload)
    /// will not appear here. Named references only resolve against the initial config.
    pub parent_mcp_configs: Vec<agent_client_protocol::McpServer>,
    /// Parent's managed MCP state handle (Arc-shared, no re-fetch).
    pub managed_mcp_state: crate::session::managed_mcp::ManagedMcpStateHandle,
    /// Snapshot of the parent session's MCP client pool at spawn time.
    pub parent_mcp_pool: Option<crate::session::mcp_servers::SharedMcpPool>,
    /// Snapshot of the parent session's resolved ordinary-tool inputs.
    /// `Some` only for an explicitly requested fork whose parent actor answered;
    /// the child rebuilds the exact provider/mode surface for cache reuse.
    pub parent_tool_snapshot: Option<crate::session::tool_surface::ToolSurfaceSnapshot>,
    /// Fork: registry handle for provider-scoped runtime-change cancellation.
    pub provider_registry: Option<SubagentProviderRegistry>,
    /// Pre-discovered skills from the parent session, captured at spawn time.
    pub parent_skills: Option<Vec<xai_grok_tools::implementations::skills::types::SkillInfo>>,
    /// Parent's skills config for the child's SkillManager.
    pub parent_skills_config: xai_grok_agent::prompt::skills::SkillsConfig,
    /// Parent's resolved vendor-compat config, inherited by the child so its
    /// skills / rules / AGENTS.md discovery honors the same vendor toggles.
    pub parent_compat: xai_grok_tools::types::compat::CompatConfig,
    /// Shared completion reservations held by auto-wake prompts.
    pub task_completion_reservations:
        Option<xai_grok_tools::reminders::task_completion::TaskCompletionReservations>,
    /// Channel for requesting trace uploads for synthetic auto-wake turns.
    pub synthetic_trace_tx:
        Option<tokio::sync::mpsc::UnboundedSender<crate::upload::turn::SyntheticTurnTraceRequest>>,
    /// Resolved name of the `BackgroundTaskAction` tool in the parent's toolset.
    pub task_output_tool_name: String,
    /// Whether auto-wake is enabled. When `false`, subagent completions
    /// are not injected as synthetic prompts.
    pub auto_wake_enabled: bool,
    /// Parent's live goal-loop gate (shared `Arc`). When set, the subagent
    /// auto-wake synthetic prompt is suppressed so an async completion wake
    /// doesn't derail the parent mid-`/goal`; surfaces 2/3 still drain it.
    pub goal_loop_active: Arc<std::sync::atomic::AtomicBool>,
}
impl SubagentSpawnContext {
    /// Resolve `auto_compact_threshold_percent` for the subagent's actual
    /// model id (the one selected by `resolve_subagent_sampling_config`,
    /// not the parent's). Walks the same precedence as the main session's
    /// resolver: env > user [model.<id>] > user [session] > GB per-model
    /// > GB global > 85.
    ///
    /// The GB per-model tier is read from `available_models` (the same
    /// catalog used to pick the subagent's `SamplerConfig`); user TOML and
    /// GB global tiers are sourced from the parent's snapshot captured at
    /// spawn-context build time.
    pub(crate) fn resolve_auto_compact_threshold_percent(&self, subagent_model_id: &str) -> u8 {
        let gb_per_model =
            crate::agent::config::find_model_by_id(&self.available_models, subagent_model_id)
                .and_then(|e| e.info.auto_compact_threshold_percent);
        crate::util::config::resolve_auto_compact_threshold_percent_from_tiers(
            self.auto_compact_threshold_tiers
                .user_per_model
                .get(subagent_model_id)
                .copied(),
            self.auto_compact_threshold_tiers.user_session,
            gb_per_model,
            self.auto_compact_threshold_tiers.remote_global,
        )
    }
    /// Bind a spawned subagent by the parent session's `--tools`/
    /// `--disallowed-tools`/`--permission-mode` restrictions.
    fn apply_session_cli_overrides(&self, def: &mut xai_grok_agent::config::AgentDefinition) {
        if let Some(ref cfg) = self.agent_config {
            cfg.cli_agent_overrides.apply_to_subagent_definition(def);
        }
    }
    /// Subagent verbatim-input flag, mirroring `Config::resolve_compaction_verbatim_input` (env > config > remote settings > default `true`).
    pub(crate) fn resolve_compaction_verbatim_input(&self) -> bool {
        crate::agent::config::BoolFlag::env("GROK_COMPACTION_VERBATIM_INPUT")
            .config(
                self.agent_config
                    .as_ref()
                    .and_then(|c| c.features.compaction_verbatim_input),
            )
            .feature_flag(
                self.remote_settings
                    .as_ref()
                    .and_then(|r| r.compaction_verbatim_input),
            )
            .default(true)
            .resolve()
            .value
    }
    pub(crate) fn resolve_long_reasoning_reminder(
        &self,
    ) -> crate::session::long_reasoning_reminder::LongReasoningReminder {
        let local = self
            .agent_config
            .as_ref()
            .map(|c| &c.long_reasoning_reminder);
        crate::session::long_reasoning_reminder::LongReasoningReminder::resolve(
            local.unwrap_or(&crate::util::config::LongReasoningReminderSettings::default()),
            self.remote_settings
                .as_ref()
                .and_then(|s| s.long_reasoning_reminder.as_ref()),
        )
    }
    /// Upstream `feature(Feature::SubagentModelInheritance)` in fork idiom:
    /// the parent's tiers resolve against the subagent's own remote settings
    /// snapshot. Precedence: env > config `[features]` > remote > default
    /// (false). The [`Resolved`] (not just the bit) flows into the child
    /// spawn so the child's task-tool presentation latches the same value.
    pub(crate) fn resolve_subagent_model_inheritance(
        &self,
    ) -> crate::agent::config::Resolved<bool> {
        crate::agent::config::BoolFlag::env("GROK_SUBAGENT_MODEL_INHERITANCE")
            .config(
                self.agent_config
                    .as_ref()
                    .and_then(|c| c.features.subagent_model_inheritance),
            )
            .feature_flag(
                self.remote_settings
                    .as_ref()
                    .and_then(|r| r.subagent_model_inheritance_enabled),
            )
            .default(false)
            .resolve()
    }
    pub(crate) fn resolve_compaction_tool_choice(
        &self,
    ) -> crate::util::config::CompactionToolChoice {
        crate::util::config::resolve_compaction_tool_choice_from(
            crate::agent::config::env_string(crate::util::config::ENV_COMPACTION_TOOL_CHOICE)
                .as_deref(),
            self.agent_config
                .as_ref()
                .and_then(|c| c.features.compaction_tool_choice.as_deref()),
            self.remote_settings
                .as_ref()
                .and_then(|r| r.compaction_tool_choice.as_deref()),
        )
    }
    /// Whether a completed subagent's worktree is snapshotted into a durable ref
    /// and its directory deleted. Resolution mirrors the other subagent gates
    /// (env > config > remote settings > default). Default `false` so it ships dark;
    /// `managed_config.toml` `[features] subagent_worktree_snapshot` is the
    /// per-deployment rollout lever.
    pub(crate) fn resolve_subagent_worktree_snapshot_enabled(&self) -> bool {
        crate::agent::config::BoolFlag::env("GROK_SUBAGENT_WORKTREE_SNAPSHOT")
            .config(
                self.agent_config
                    .as_ref()
                    .and_then(|c| c.features.subagent_worktree_snapshot),
            )
            .feature_flag(
                self.remote_settings
                    .as_ref()
                    .and_then(|r| r.subagent_worktree_snapshot_enabled),
            )
            .default(false)
            .resolve()
            .value
    }
    /// Per-tool params for the child's spawn. The ask_user_question timeout is
    /// session-level config, so it is resolved from the same tiers as the
    /// parent (requirements/env/user/managed from disk; remote from the
    /// parent's snapshot) and follows the session into subagents. Bash stays
    /// on tool defaults, as before that knob existed.
    pub(crate) fn resolve_tool_params_json(
        &self,
    ) -> crate::session::agent_rebuild::ResolvedToolParamsJson {
        let params = crate::util::config::resolve_ask_user_question_params_from_disk(
            self.remote_settings.as_ref(),
        );
        crate::session::agent_rebuild::ResolvedToolParamsJson {
            bash: None,
            ask_user_question: match serde_json::to_value(params) {
                Ok(serde_json::Value::Object(map)) => Some(map),
                _ => None,
            },
        }
    }
}
/// Shell runtime handle retained while a child is active.
pub(crate) enum ShellChildRuntime {
    Native(NativeChildRuntime),
    Antigravity(CancellationToken),
}

pub(crate) struct NativeChildRuntime {
    pub child_handle: SessionHandle,
    pub _child_thread: Option<SessionThread>,
    pub provider: xai_grok_sampling_types::ModelProvider,
    pub api_backend: xai_grok_sampling_types::ApiBackend,
    pub native_agent_protocol: bool,
    pub receipt_sink: mpsc::Sender<PromptTurnReceipt>,
    pub active_message_telemetry: crate::session::telemetry::ActiveAgentMessageTelemetrySource,
}
impl ChildControl for NativeChildRuntime {
    type ProgressFuture = LocalBoxFuture<SubagentProgress>;
    fn send_active_message(
        &self,
        delivery: ActiveAgentMessageDelivery,
    ) -> grok_build::task::coordinator::SendBoxFuture<
        grok_build::task::coordinator::ActiveMessageAdmission,
    > {
        let command_tx = self.child_handle.cmd_tx.clone();
        let receipt_sink = self.receipt_sink.clone();
        let telemetry = self.active_message_telemetry.capture();
        Box::pin(async move {
            let (respond_to, result) = oneshot::channel();
            if command_tx
                .send(SessionCommand::ParentAgentMessage {
                    delivery,
                    receipt_sink,
                    telemetry,
                    respond_to,
                })
                .is_err()
            {
                return grok_build::task::coordinator::ActiveMessageAdmission::ChannelClosed;
            }
            result
                .await
                .unwrap_or(grok_build::task::coordinator::ActiveMessageAdmission::ChannelClosed)
        })
    }
    fn progress(&self) -> Self::ProgressFuture {
        let signals = self.child_handle.signals_handle.clone();
        Box::pin(async move {
            let snapshot = signals.snapshot().await.unwrap_or_default();
            SubagentProgress {
                turn_count: snapshot.turn_count,
                tool_call_count: snapshot.tool_call_count,
                tokens_used: snapshot.context_tokens_used,
                context_window_tokens: snapshot.context_window_tokens,
                context_usage_pct: snapshot.context_window_usage,
                tools_used: snapshot.tools_used,
                error_count: snapshot.error_count,
            }
        })
    }
    fn cancel(&self) {
        let _ =
            self.child_handle
                .cmd_tx
                .send(SessionCommand::Cancel(crate::session::CancelOptions {
                    cancel_subagents: true,
                    kill_background_tasks: true,
                    trigger: Some(crate::session::CancelTrigger::Shutdown),
                    ..Default::default()
                }));
        let _ = self.child_handle.cmd_tx.send(SessionCommand::Shutdown(
            crate::session::ShutdownKind::Graceful,
        ));
    }
    fn deliver_followup(
        &self,
        message: &xai_grok_tools::implementations::grok_build::task::types::AgentMailboxMessage,
    ) -> bool {
        if message.native.is_some()
            && (!self.accepts_native_message(message)
                || self
                    .child_handle
                    .current_prompt_id
                    .lock()
                    .ok()
                    .and_then(|prompt| prompt.clone())
                    .is_none())
        {
            return false;
        }
        self.deliver_initial_message(message)
    }
    fn accepts_native_message(
        &self,
        message: &xai_grok_tools::implementations::grok_build::task::types::AgentMailboxMessage,
    ) -> bool {
        !message
            .native
            .as_ref()
            .is_some_and(|native| native.encrypted)
            || (self.provider == xai_grok_sampling_types::ModelProvider::Codex
                && self.api_backend == xai_grok_sampling_types::ApiBackend::Responses
                && self.native_agent_protocol)
    }
    fn deliver_initial_message(
        &self,
        message: &xai_grok_tools::implementations::grok_build::task::types::AgentMailboxMessage,
    ) -> bool {
        if !self.accepts_native_message(message) {
            return false;
        }
        self.child_handle
            .cmd_tx
            .send(SessionCommand::AgentMessage {
                message: message.clone(),
            })
            .is_ok()
    }
    fn interrupt(&self) -> bool {
        self.child_handle
            .cmd_tx
            .send(SessionCommand::Cancel(crate::session::CancelOptions {
                cancel_subagents: false,
                kill_background_tasks: false,
                ..Default::default()
            }))
            .is_ok()
    }
}

impl ChildControl for ShellChildRuntime {
    type ProgressFuture = LocalBoxFuture<SubagentProgress>;

    fn send_active_message(
        &self,
        delivery: ActiveAgentMessageDelivery,
    ) -> grok_build::task::coordinator::SendBoxFuture<
        grok_build::task::coordinator::ActiveMessageAdmission,
    > {
        match self {
            Self::Native(native) => native.send_active_message(delivery),
            Self::Antigravity(_) => Box::pin(std::future::ready(
                grok_build::task::coordinator::ActiveMessageAdmission::Unsupported,
            )),
        }
    }

    fn progress(&self) -> Self::ProgressFuture {
        match self {
            Self::Native(native) => native.progress(),
            Self::Antigravity(_) => Box::pin(std::future::ready(SubagentProgress::default())),
        }
    }

    fn cancel(&self) {
        match self {
            Self::Native(native) => native.cancel(),
            Self::Antigravity(cancel) => cancel.cancel(),
        }
    }

    fn interrupt(&self) -> bool {
        match self {
            Self::Native(native) => native.interrupt(),
            Self::Antigravity(cancel) => {
                cancel.cancel();
                true
            }
        }
    }

    fn accepts_native_message(&self, message: &AgentMailboxMessage) -> bool {
        match self {
            Self::Native(native) => native.accepts_native_message(message),
            Self::Antigravity(_) => false,
        }
    }

    fn deliver_initial_message(&self, message: &AgentMailboxMessage) -> bool {
        match self {
            Self::Native(native) => native.deliver_initial_message(message),
            Self::Antigravity(_) => false,
        }
    }

    fn deliver_followup(&self, message: &AgentMailboxMessage) -> bool {
        match self {
            Self::Native(native) => native.deliver_followup(message),
            Self::Antigravity(_) => false,
        }
    }
}
#[derive(Default)]
pub(crate) struct ShellCompletionData {
    auto_wake_enabled: bool,
    task_completion_reservations:
        Option<xai_grok_tools::reminders::task_completion::TaskCompletionReservations>,
    parent_cmd_tx: Option<mpsc::UnboundedSender<SessionCommand>>,
    task_output_tool_name: String,
    synthetic_trace_tx:
        Option<mpsc::UnboundedSender<crate::upload::turn::SyntheticTurnTraceRequest>>,
    goal_loop_active: Arc<std::sync::atomic::AtomicBool>,
    telemetry_tokens: u64,
    spawned_notification_emitted: bool,
    background_delivery_error: Option<String>,
    persisted_output_dir: Option<PathBuf>,
}
impl ShellCompletionData {
    fn from_context(ctx: &SubagentSpawnContext) -> Self {
        Self {
            auto_wake_enabled: ctx.auto_wake_enabled,
            task_completion_reservations: ctx.task_completion_reservations.clone(),
            parent_cmd_tx: ctx.parent_cmd_tx.clone(),
            task_output_tool_name: ctx.task_output_tool_name.clone(),
            synthetic_trace_tx: ctx.synthetic_trace_tx.clone(),
            goal_loop_active: Arc::clone(&ctx.goal_loop_active),
            telemetry_tokens: 0,
            spawned_notification_emitted: false,
            background_delivery_error: None,
            persisted_output_dir: None,
        }
    }
    pub(crate) fn persisted_output_dir(&self) -> Option<&Path> {
        self.persisted_output_dir.as_deref()
    }
    fn set_persisted_output_dir(&mut self, path: Option<PathBuf>) {
        self.persisted_output_dir = path;
    }
}
/// Fork: live registry of in-flight children keyed by subagent id, tagged
/// with the child's resolved sampler provider. Used to fail closed on
/// Kimi/Fireworks runtime credential changes: children capture credentials in
/// their sampler at spawn, so provider-bound children (and children still
/// initializing, whose provider is not yet safely resolved) must stop before
/// the live credential mutates. Entries insert at `run_shell_child` entry and
/// drop with the run.
pub(crate) type SubagentProviderRegistry = std::rc::Rc<
    std::cell::RefCell<
        std::collections::HashMap<
            String,
            (
                Option<xai_grok_sampling_types::ModelProvider>,
                CancellationToken,
            ),
        >,
    >,
>;
pub(crate) struct ProviderRegistryGuard {
    registry: Option<SubagentProviderRegistry>,
    id: String,
}
impl ProviderRegistryGuard {
    pub(crate) fn register(
        registry: Option<SubagentProviderRegistry>,
        id: &str,
        cancel_token: &CancellationToken,
    ) -> Self {
        if let Some(ref reg) = registry {
            reg.borrow_mut()
                .insert(id.to_owned(), (None, cancel_token.clone()));
        }
        Self {
            registry,
            id: id.to_owned(),
        }
    }
    pub(crate) fn set_provider(&self, provider: xai_grok_sampling_types::ModelProvider) {
        if let Some(ref reg) = self.registry
            && let Some(entry) = reg.borrow_mut().get_mut(&self.id)
        {
            entry.0 = Some(provider);
        }
    }
}
impl Drop for ProviderRegistryGuard {
    fn drop(&mut self) {
        if let Some(ref reg) = self.registry {
            reg.borrow_mut().remove(&self.id);
        }
    }
}
/// Cancel children bound to `provider`, plus every child whose provider has
/// not resolved yet. Returns the number of cancelled children.
pub(crate) fn cancel_for_provider_runtime_change(
    registry: &SubagentProviderRegistry,
    provider: xai_grok_sampling_types::ModelProvider,
) -> usize {
    let mut cancelled = 0;
    for (entry_provider, token) in registry.borrow().values() {
        if entry_provider.is_none() || *entry_provider == Some(provider) {
            token.cancel();
            cancelled += 1;
        }
    }
    cancelled
}
pub(crate) struct SubagentPresentation {
    is_turn_active: Arc<std::sync::atomic::AtomicBool>,
    pub(crate) synthetic_trace_tx:
        Option<mpsc::UnboundedSender<crate::upload::turn::SyntheticTurnTraceRequest>>,
}
impl SubagentPresentation {
    pub(crate) fn new() -> Self {
        Self {
            is_turn_active: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            synthetic_trace_tx: None,
        }
    }
    pub(crate) fn turn_active_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        Arc::clone(&self.is_turn_active)
    }
}
pub(crate) fn present_child_completion(
    completion: ChildCompletion<ShellCompletionData>,
    gateway: &GatewaySender,
) {
    let ChildCompletion {
        request,
        admission_generation,
        result,
        completion_data,
        disposition,
    } = completion;
    let parent_channel_open = completion_data
        .parent_cmd_tx
        .as_ref()
        .is_some_and(|tx| !tx.is_closed());
    let should_wake = should_auto_wake_subagent(
        disposition.backgrounded,
        result.cancelled,
        completion_data.auto_wake_enabled,
        disposition.waiter_delivered,
        disposition.explicitly_killed,
        completion_data
            .goal_loop_active
            .load(std::sync::atomic::Ordering::Relaxed),
        parent_channel_open,
    ) && disposition.should_surface;
    let will_wake = should_wake
        && inject_subagent_completed_prompt(
            &request.id,
            &result,
            &request,
            &completion_data.task_completion_reservations,
            completion_data.parent_cmd_tx.as_ref(),
            &completion_data.task_output_tool_name,
            &completion_data.synthetic_trace_tx,
            gateway,
            admission_generation.as_deref(),
        );
    if completion_data.spawned_notification_emitted
        || request.run_in_background
        || admission_generation.is_some()
    {
        let _ = emit_subagent_notification_observed(
            gateway,
            &request.parent_session_id,
            SessionUpdate::SubagentFinished {
                subagent_id: request.id.clone(),
                child_session_id: result.child_session_id.clone(),
                status: result.status().to_owned(),
                error: result.error.clone(),
                tool_calls: result.tool_calls,
                turns: result.turns,
                duration_ms: result.duration_ms,
                tokens_used: completion_data.telemetry_tokens,
                output: result.success.then(|| result.output.to_string()),
                will_wake,
            },
            completion_data.parent_cmd_tx.as_ref(),
            admission_generation.as_deref(),
            completion_data.background_delivery_error.as_deref(),
        );
    }
}
/// Resolve the sampling config and model ID for a subagent.
///
/// Subagents inherit the parent session's model by default. Only an
/// EXPLICIT per-agent pin can override that inheritance; there is no global
/// default model and no parent-model gate. Precedence (highest to lowest):
///
///   1. `config.toml [subagents.models].{agent_name}` override, if it
///      resolves to a known model. Applies unconditionally.
///
///   2. `AgentDefinition.model = Override(id)`, if it resolves to a known
///      model. Applies unconditionally.
///
///   3. Inherit the parent session's actual live sampling config (from
///      `ChatStateHandle`).
///
/// Both explicit pins apply regardless of which model the parent is on. If a
/// pin references an unknown model it is ignored (with a `tracing::warn!`)
/// and resolution falls through to the next priority.
///
/// NOTE: the persona/role/runtime override (`effective_runtime.model`) is
/// applied by the caller (`run_shell_child`) BEFORE this function
/// runs, so it is not handled here.
///
/// NOTE: `agent_type` and `use_concise` on the resolved model are
/// intentionally ignored. Subagent prompt/toolset is always determined by
/// the `AgentDefinition`, not the model. See design spec
/// "Behavioral Rules section 3".
async fn resolve_subagent_sampling_config(
    agent_name: &str,
    agent_model: &xai_grok_agent::config::ModelOverride,
    ctx: &SubagentSpawnContext,
) -> (xai_grok_sampler::SamplerConfig, acp::ModelId) {
    let (parent_config, parent_mid) = read_parent_sampling_config(ctx).await;
    let try_pin = |model_id: &str, source: &'static str, unknown_msg: &'static str| {
        match resolve_model_override_to_config(model_id, ctx) {
            Some((config, canonical_id)) => {
                log_subagent_model_resolution(
                    agent_name,
                    source,
                    &config,
                    &canonical_id,
                    &parent_config,
                );
                Some((config, canonical_id))
            }
            None => {
                tracing::warn!(agent = agent_name, model_id, "{unknown_msg}");
                None
            }
        }
    };
    if let Some(model_id) = ctx.subagent_model_overrides.get(agent_name)
        && let Some(resolved) = try_pin(
            model_id,
            "config_override",
            "Subagent model override references unknown model, falling through to inherit",
        )
    {
        return resolved;
    }
    if let ModelOverride::Override(model_id) = agent_model
        && let Some(resolved) = try_pin(
            model_id,
            "agent_definition",
            "Agent definition model references unknown model, falling through to inherit",
        )
    {
        return resolved;
    }
    log_subagent_model_resolution(
        agent_name,
        "inherit_parent",
        &parent_config,
        &parent_mid,
        &parent_config,
    );
    (parent_config, parent_mid)
}
/// Resolve a subagent's effective sampling config + model id, honoring the
/// model-resolution precedence (Key Decision #16).
///
/// An explicit `runtime_override_model` — the goal role model or a persona
/// override carried on `effective_runtime.model` — is resolved HERE, BEFORE
/// [`resolve_subagent_sampling_config`] (where the user `[subagents.models]`
/// pin and `AgentDefinition.model` apply). So a goal/persona override WINS
/// over a user per-agent pin. An override that does not resolve to a known
/// model warns and falls through to the pin path; `None` (inherit) hands
/// precedence back to the pin path entirely (pin > agent-def > inherit).
///
/// Extracted from `run_shell_child` so the precedence is unit-testable
/// without spawning a child session.
async fn resolve_effective_model_config(
    runtime_override_model: Option<&str>,
    subagent_type: &str,
    definition_model: &xai_grok_agent::config::ModelOverride,
    ctx: &SubagentSpawnContext,
) -> (xai_grok_sampler::SamplerConfig, acp::ModelId) {
    if let Some(model_id) = runtime_override_model {
        if let Some(resolved) = resolve_model_override_to_config(model_id, ctx) {
            return resolved;
        }
        tracing::warn!(
            model_id,
            "Runtime model override references unknown model, falling through"
        );
    }
    resolve_subagent_sampling_config(subagent_type, definition_model, ctx).await
}
/// Non-secret credential metadata suitable for unified logs.
///
/// Never include token or key material here, even in truncated form: unified
/// logs can outlive the credential and are routinely copied into diagnostics.
fn sampling_auth_log_metadata(config: &xai_grok_sampler::SamplerConfig) -> serde_json::Value {
    serde_json::json!({
        "provider": format!("{:?}", config.provider),
        "auth_scheme": format!("{:?}", config.auth_scheme),
        "has_api_key": config.api_key.is_some(),
        "has_bearer_resolver": config.bearer_resolver.is_some(),
    })
}
/// Emit a unified log entry recording which model and credentials a subagent
/// resolved to, and how they compare to the parent's.
fn log_subagent_model_resolution(
    agent_name: &str,
    priority: &str,
    resolved: &xai_grok_sampler::SamplerConfig,
    resolved_id: &acp::ModelId,
    parent: &xai_grok_sampler::SamplerConfig,
) {
    let keys_match = resolved.api_key == parent.api_key;
    xai_grok_telemetry::unified_log::debug(
        "subagent model resolved",
        None,
        Some(serde_json::json!(
            { "agent" : agent_name, "priority" : priority, "child_model" :
            resolved_id.0.as_ref(), "child_base_url" : & resolved.base_url,
            "child_auth" : sampling_auth_log_metadata(resolved), "parent_model" : &
            parent.model, "parent_base_url" : & parent.base_url, "parent_auth" :
            sampling_auth_log_metadata(parent), "keys_match" : keys_match, }
        )),
    );
}
/// Read the parent session's actual current sampling config.
///
/// Prefers the live state from `ChatStateHandle` (authoritative). Falls back
/// to the baseline on `SubagentSpawnContext` if the actor is unavailable.
/// The returned [`acp::ModelId`] is the parent session catalog id (`ctx.model_id`),
/// not the process-global default or chat-state routing slug.
async fn read_parent_sampling_config(
    ctx: &SubagentSpawnContext,
) -> (xai_grok_sampler::SamplerConfig, acp::ModelId) {
    struct AuthManagerBearerResolver(std::sync::Arc<crate::auth::AuthManager>);
    impl std::fmt::Debug for AuthManagerBearerResolver {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("AuthManagerBearerResolver").finish()
        }
    }
    impl xai_grok_sampler::BearerResolver for AuthManagerBearerResolver {
        fn current_bearer(&self) -> Option<String> {
            self.0.current_or_expired().map(|auth| auth.key)
        }

        fn fail_closed_on_missing(&self) -> bool {
            false
        }
    }

    if let Some(ref chat_state) = ctx.parent_chat_state {
        if let Some(cfg) = chat_state.get_sampling_config().await {
            let creds = chat_state.get_credentials().await;
            let provider = cfg.provider;
            let models = ctx.models_manager.models();
            let auth_scheme = crate::agent::config::resolve_route_auth_scheme(
                &cfg,
                Some(&ctx.sampling_config),
                &models,
                crate::agent::config::try_resolve_model_credentials(&cfg.model, None)
                    .map(|r| r.auth_scheme),
            );
            let uses_session_token = creds.auth_type == xai_chat_state::AuthType::SessionToken;
            let mut extra_headers = cfg.extra_headers;
            crate::agent::config::inject_url_derived_headers(
                &mut extra_headers,
                creds.alpha_test_key.as_deref(),
                &cfg.base_url,
            );
            let bearer_resolver: Option<xai_grok_sampler::SharedBearerResolver> =
                match (provider.profile().session_auth, uses_session_token) {
                    (xai_grok_sampling_types::BuiltInSessionAuthKind::ApiKeyOnly, true) => None,
                    (xai_grok_sampling_types::BuiltInSessionAuthKind::CodexOAuth, true) => {
                        Some(std::sync::Arc::new(
                            crate::codex_auth::CodexBearerResolver::from_headers(&extra_headers),
                        ))
                    }
                    (xai_grok_sampling_types::BuiltInSessionAuthKind::XaiSession, true) => Some(
                        std::sync::Arc::new(AuthManagerBearerResolver(ctx.auth_manager.clone())),
                    ),
                    (_, false) => None,
                };
            let profile = provider.profile();
            let inherited = xai_grok_sampler::SamplerConfig {
                api_key: creds.api_key,
                base_url: cfg.base_url,
                model: cfg.model.clone(),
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
                service_tier: None,
                reasoning_summary: ctx
                    .models_manager
                    .model_reasoning_summary(ctx.model_id.0.as_ref()),
                force_http1: false,
                max_retries: None,
                stream_tool_calls: crate::agent::config::resolve_stream_tool_calls_inject(
                    ctx.models_manager
                        .model_stream_tool_calls_override(&cfg.model)
                        .or(cfg.stream_tool_calls),
                    provider,
                    cfg.api_backend,
                ),
                idle_timeout_secs: None,
                client_identifier: profile
                    .request_metadata
                    .sends_x_grok_headers()
                    .then(|| ctx.sampling_config.client_identifier.clone())
                    .flatten(),
                deployment_id: profile
                    .request_metadata
                    .sends_x_grok_headers()
                    .then(|| ctx.sampling_config.deployment_id.clone())
                    .flatten(),
                user_id: profile
                    .request_metadata
                    .sends_x_grok_headers()
                    .then(|| ctx.sampling_config.user_id.clone())
                    .flatten(),
                origin_client: ctx.sampling_config.origin_client.clone(),
                attribution_callback: profile
                    .session_auth
                    .is_xai()
                    .then(|| ctx.attribution_callback.clone())
                    .flatten(),
                bearer_resolver,
                supports_backend_search: ctx
                    .models_manager
                    .model_supports_backend_search(ctx.model_id.0.as_ref()),
                supports_standalone_web_search: ctx.sampling_config.supports_standalone_web_search,
                codex_model: ctx
                    .models_manager
                    .codex_model_metadata(ctx.model_id.0.as_ref()),
                codex_multi_agent_v2: ctx
                    .models_manager
                    .model_supports_codex_multi_agent_v2(ctx.model_id.0.as_ref()),
                use_responses_lite: ctx
                    .models_manager
                    .model_uses_responses_lite(ctx.model_id.0.as_ref()),
                experimental_supported_tools: ctx
                    .models_manager
                    .model_experimental_supported_tools(ctx.model_id.0.as_ref()),
                codex_permissions: ctx
                    .sampling_config
                    .codex_permissions
                    .clone()
                    .filter(|_| provider == xai_grok_sampling_types::ModelProvider::Codex),
                compactions_remaining: ctx
                    .models_manager
                    .model_compactions_remaining(ctx.model_id.0.as_ref()),
                compaction_at_tokens: ctx
                    .models_manager
                    .model_compaction_at_tokens(ctx.model_id.0.as_ref()),
                doom_loop_recovery: ctx.sampling_config.doom_loop_recovery,
                header_injector: ctx.sampling_config.header_injector.clone(),
            };
            let model_id = ctx.model_id.clone();
            let global_model_id = ctx.models_manager.current_model_id();
            xai_grok_telemetry::unified_log::debug(
                "subagent read parent config (live)",
                None,
                Some(serde_json::json!(
                    { "parent_model" : & inherited.model, "parent_base_url" : &
                    inherited.base_url, "parent_auth" : sampling_auth_log_metadata(&
                    inherited), "session_model_id" : model_id.0.as_ref(),
                    "global_model_id" : global_model_id.0.as_ref(), "source" :
                    "chat_state", }
                )),
            );
            return (inherited, model_id);
        }
        tracing::warn!(
            "Parent chat state actor returned None for sampling config, \
             falling back to spawn context baseline"
        );
    }
    xai_grok_telemetry::unified_log::warn(
        "subagent read parent config (fallback)",
        None,
        Some(serde_json::json!(
            { "parent_model" : & ctx.sampling_config.model, "parent_base_url" : & ctx
            .sampling_config.base_url, "parent_auth" : sampling_auth_log_metadata(& ctx
            .sampling_config), "source" : "spawn_context_baseline",
            "has_chat_state" : ctx.parent_chat_state.is_some(), }
        )),
    );
    let mut fallback = ctx.sampling_config.clone();
    fallback.supports_backend_search = ctx
        .models_manager
        .model_supports_backend_search(ctx.model_id.0.as_ref());
    fallback.reasoning_summary = ctx
        .models_manager
        .model_reasoning_summary(ctx.model_id.0.as_ref());
    fallback.compactions_remaining = ctx
        .models_manager
        .model_compactions_remaining(ctx.model_id.0.as_ref());
    fallback.compaction_at_tokens = ctx
        .models_manager
        .model_compaction_at_tokens(ctx.model_id.0.as_ref());
    (fallback, ctx.model_id.clone())
}
/// `AuthType` for a subagent: BYOK ⇒ `ApiKey` (don't overwrite the BYOK
/// key); session-based ACP method ⇒ `SessionToken` (keep refresh wired);
/// otherwise `ApiKey`.
fn subagent_auth_type(
    model: Option<&crate::agent::config::ModelEntry>,
    auth_method_id: &acp::AuthMethodId,
) -> xai_chat_state::AuthType {
    if model.is_some_and(|m| m.has_own_credentials()) {
        xai_chat_state::AuthType::ApiKey
    } else if crate::agent::auth_method::is_session_based_method(auth_method_id) {
        xai_chat_state::AuthType::SessionToken
    } else {
        xai_chat_state::AuthType::ApiKey
    }
}
/// Resolve a model override string (config key or model ID) to a
/// `(SamplerConfig, ModelId)` pair.
fn resolve_model_override_to_config(
    model_id: &str,
    ctx: &SubagentSpawnContext,
) -> Option<(xai_grok_sampler::SamplerConfig, acp::ModelId)> {
    let entry = crate::agent::config::find_model_by_id(&ctx.available_models, model_id).cloned()?;
    let canonical_model_id = if ctx.available_models.contains_key(model_id) {
        acp::ModelId::new(model_id)
    } else {
        acp::ModelId::new(entry.info().model.clone())
    };
    let session_key = ctx.auth.as_ref().map(|a| a.key.as_str());
    let has_session_key = session_key.is_some();
    let mut credentials = resolve_credentials(&entry, session_key);
    if entry.info().provider.profile().session_auth.is_xai() {
        credentials.auth_type = subagent_auth_type(Some(&entry), &ctx.auth_method_id);
    }
    let resolved_auth_type = credentials.auth_type;
    let config = sampling_config_for_model(
        &entry,
        credentials,
        ctx.alpha_test_key.clone(),
        ctx.sampling_config.client_version.clone(),
        ctx.sampling_config.deployment_id.clone(),
        ctx.sampling_config.user_id.clone(),
    );
    xai_grok_telemetry::unified_log::debug(
        "subagent resolve_model_override_to_config",
        None,
        Some(serde_json::json!(
            { "model_id" : model_id, "canonical_model" : canonical_model_id.0
            .as_ref(), "resolved_model_raw" : & config.model, "base_url" : & config
            .base_url, "resolved_auth" : sampling_auth_log_metadata(& config),
            "has_own_credentials" : entry.has_own_credentials(), "has_session_key" :
            has_session_key, "auth_type" : format!("{:?}", resolved_auth_type),
            "auth_method_id" : ctx.auth_method_id.0.as_ref(), }
        )),
    );
    Some((config, canonical_model_id))
}

/// Capture a stable catalog route for a resolved child model. Prefer the
/// catalog key returned by resolution; only fall back to a unique exact
/// provider/model/endpoint match when the live parent route lacks that key.
fn resolved_model_route(
    config: &xai_grok_sampler::SamplerConfig,
    model_id: &acp::ModelId,
    ctx: &SubagentSpawnContext,
) -> Option<xai_grok_subagent_resolution::SubagentModelRoute> {
    let candidate = ctx
        .available_models
        .get(model_id.0.as_ref())
        .and_then(|entry| {
            (entry.info().provider == config.provider).then(|| model_id.0.to_string())
        });
    let configured_model_id = candidate.or_else(|| {
        let mut matches = ctx.available_models.iter().filter(|(_, entry)| {
            let info = entry.info();
            info.provider == config.provider
                && info.model == config.model
                && info.base_url == config.base_url
        });
        let (id, _) = matches.next()?;
        matches.next().is_none().then(|| id.clone())
    })?;
    Some(xai_grok_subagent_resolution::SubagentModelRoute {
        configured_model_id,
        provider: config.provider,
    })
}

/// Resolve a stored resume route without falling back across provider
/// profiles. Legacy slug-only metadata remains supported only when it maps to
/// a single catalog entry.
fn resolve_resume_model_route(
    source: &xai_grok_subagent_resolution::ResumeSourceData,
    ctx: &SubagentSpawnContext,
) -> Option<(xai_grok_sampler::SamplerConfig, acp::ModelId)> {
    if let Some(route) = &source.model_route {
        let entry = ctx.available_models.get(&route.configured_model_id)?;
        if entry.info().provider != route.provider {
            return None;
        }
        return resolve_model_override_to_config(&route.configured_model_id, ctx)
            .filter(|(config, _)| config.provider == route.provider);
    }

    let legacy_model_id = source.model_id.as_deref()?;
    if ctx.available_models.contains_key(legacy_model_id) {
        return resolve_model_override_to_config(legacy_model_id, ctx);
    }
    let mut matches = ctx
        .available_models
        .iter()
        .filter(|(_, entry)| entry.info().model == legacy_model_id);
    let (configured_model_id, _) = matches.next()?;
    matches
        .next()
        .is_none()
        .then(|| resolve_model_override_to_config(configured_model_id, ctx))
        .flatten()
}

fn reconcile_refreshed_reasoning_effort(
    model_id: &str,
    preserved: Option<ReasoningEffort>,
    launch_default: Option<ReasoningEffort>,
    refreshed_default: Option<ReasoningEffort>,
    accepts: impl Fn(ReasoningEffort) -> bool,
) -> Result<Option<ReasoningEffort>, String> {
    let refreshed_default = refreshed_default.filter(|effort| accepts(*effort));
    let Some(preserved) = preserved else {
        return Ok(refreshed_default);
    };
    if accepts(preserved) {
        return Ok(Some(preserved));
    }
    if launch_default == Some(preserved) {
        return Ok(refreshed_default);
    }
    Err(format!(
        "Model '{model_id}' does not accept reasoning_effort '{preserved}'"
    ))
}

/// Re-resolve an API-key provider child's service and credential immediately
/// before its sampling client is built. Covers Kimi (endpoint + key) and
/// Fireworks AI (key).
///
/// `SubagentSpawnContext.available_models` is intentionally a launch snapshot.
/// The endpoint/key settings flow can mutate the resident model manager while
/// earlier spawn setup awaits filesystem work, so using only that snapshot
/// could resurrect a credential that was just replaced or cleared. Providers
/// with built-in session auth retain their existing snapshot semantics.
fn refresh_kimi_sampling_config_for_spawn(
    config: &mut xai_grok_sampler::SamplerConfig,
    model_id: &acp::ModelId,
    ctx: &SubagentSpawnContext,
) -> Result<(), String> {
    use crate::agent::config::{resolve_credentials, sampling_config_for_model};
    use xai_grok_sampling_types::ModelProvider;

    let provider = config.provider;
    if !matches!(
        provider,
        ModelProvider::Kimi
            | ModelProvider::Fireworks
            | ModelProvider::DeepSeek
            | ModelProvider::Wafer
            | ModelProvider::Zai
            | ModelProvider::Runinfra
            | ModelProvider::Gemini
            | ModelProvider::OpenRouter
    ) {
        return Ok(());
    }
    let provider_name = provider.name();

    let live_models = ctx.models_manager.models();
    let entry = crate::agent::config::find_model_by_id(&live_models, model_id.0.as_ref())
        .cloned()
        .ok_or_else(|| {
            format!(
                "{provider_name} service changed while subagent was starting; model '{}' is no longer available",
                model_id.0
            )
        })?;
    if entry.info().provider != provider {
        return Err(format!(
            "{provider_name} service changed while subagent was starting"
        ));
    }

    let mut credentials = resolve_credentials(&entry, None);
    credentials.auth_type = xai_chat_state::AuthType::ApiKey;
    let mut refreshed = sampling_config_for_model(
        &entry,
        credentials,
        ctx.alpha_test_key.clone(),
        ctx.sampling_config.client_version.clone(),
        ctx.sampling_config.deployment_id.clone(),
        ctx.sampling_config.user_id.clone(),
    );
    if refreshed
        .api_key
        .as_deref()
        .is_none_or(|key| key.trim().is_empty())
    {
        return Err(match provider {
            ModelProvider::Kimi => format!(
                "{} API key is required before starting this Kimi subagent",
                crate::kimi_models::effective_endpoint(ctx.models_manager.kimi_endpoint())
            ),
            _ => format!("A {provider_name} API key is required before starting this subagent"),
        });
    }
    let launch_default =
        crate::agent::config::find_model_by_id(&ctx.available_models, model_id.0.as_ref())
            .and_then(|entry| entry.info().reasoning_effort);
    refreshed.reasoning_effort = reconcile_refreshed_reasoning_effort(
        model_id.0.as_ref(),
        config.reasoning_effort,
        launch_default,
        refreshed.reasoning_effort,
        |effort| {
            ctx.models_manager
                .model_accepts_reasoning_effort(model_id.0.as_ref(), effort)
        },
    )?;
    *config = refreshed;
    Ok(())
}
/// Leading items to preserve across compaction on resume: the System head only, so the
/// resumed body (the child's own work) stays compactable. Returns 0 when there's no
/// leading System; the spawn path then inserts one and bumps the prefix to 1.
pub(crate) fn resume_inherited_prefix_len(
    conversation: &[xai_grok_sampling_types::conversation::ConversationItem],
) -> usize {
    conversation
        .iter()
        .take_while(|i| matches!(i, ConversationItem::System(_)))
        .count()
}
/// How a subagent's initial conversation was bootstrapped.
struct InitialContext {
    source: InitialContextSource,
    copy_error: Option<String>,
    prefix_len: Option<usize>,
    conversation: Vec<xai_grok_sampling_types::conversation::ConversationItem>,
    /// True only for a verbatim mirror-fork (parent items copied byte-for-byte).
    /// Gates sending the parent tool snapshot so the child's full request prefix
    /// matches the parent. A summarized-fork fallback leaves this false.
    verbatim_fork: bool,
}
/// Resume bootstrap: preserve only the System head (see `resume_inherited_prefix_len`).
fn resume_initial_context(
    conversation: Vec<xai_grok_sampling_types::conversation::ConversationItem>,
) -> InitialContext {
    InitialContext {
        source: InitialContextSource::Resumed,
        copy_error: None,
        prefix_len: Some(resume_inherited_prefix_len(&conversation)),
        conversation,
        verbatim_fork: false,
    }
}
/// Apply `fork_filter_chat` then normalize; empty or System-only input (no
/// `<background_context>` produced) fails open to `New`.
fn forked_initial_context(
    mut items: Vec<xai_grok_sampling_types::conversation::ConversationItem>,
) -> InitialContext {
    crate::sampling::fork_filter_chat(&mut items);
    if items.is_empty() {
        return InitialContext {
            source: InitialContextSource::New,
            copy_error: Some("empty parent conversation".to_string()),
            prefix_len: None,
            conversation: vec![],
            verbatim_fork: false,
        };
    }
    let (conversation, prefix_len) =
        xai_grok_subagent_resolution::context::normalize_forked_context(items);
    if prefix_len < 2 {
        return InitialContext {
            source: InitialContextSource::New,
            copy_error: Some("no inheritable parent content".to_string()),
            prefix_len: None,
            conversation: vec![],
            verbatim_fork: false,
        };
    }
    InitialContext {
        source: InitialContextSource::Forked,
        copy_error: None,
        prefix_len: Some(prefix_len),
        conversation,
        verbatim_fork: false,
    }
}
/// A verbatim mirror requires a coherent tail: the conversation must end on a
/// plain assistant text response (a clean turn boundary). A dangling assistant
/// (unanswered tool calls), a trailing ToolResult (mid-turn), or a trailing
/// user/reasoning means the prefix would be incoherent, so the caller falls back
/// to the summarized path instead of partial-trimming.
/// Length of the longest prefix that ends at a clean fork boundary: no
/// dangling tool calls, and a terminal item a provider accepts before an
/// appended user prompt (assistant text, a paired tool output, or a user
/// message).
///
/// A model-initiated `task` spawn happens mid-turn, so the live parent history
/// typically ends with the dangling `task` call itself (often preceded by a
/// reasoning item). Trimming that incomplete tail keeps the remainder
/// byte-identical to what the parent already sent — and the provider already
/// cached — instead of abandoning the verbatim mirror entirely.
fn clean_fork_prefix_len(
    items: &[xai_grok_sampling_types::conversation::ConversationItem],
) -> usize {
    fn prefix_is_clean(prefix: &[ConversationItem]) -> bool {
        match prefix.last() {
            Some(
                ConversationItem::User(_)
                | ConversationItem::Assistant(_)
                | ConversationItem::ToolResult(_)
                | ConversationItem::CustomToolOutput(_),
            ) => {}
            // Reasoning / backend-call / system tails are mid-turn artifacts.
            _ => return false,
        }
        // Custom-tool (Code Mode `exec`) calls store an encoded envelope in
        // `ToolCall.id`; normalize everything to the provider call id so
        // custom calls pair with both `CustomToolOutput` rows and legacy
        // encoded `ToolResult` rows.
        fn plain_call_id(id: &str) -> &str {
            xai_grok_sampling_types::conversation::decode_custom_tool_call_id(id)
                .map(|(call_id, _)| call_id)
                .or_else(|| {
                    xai_grok_sampling_types::conversation::decode_codex_function_call_id(id)
                        .map(|(call_id, _)| call_id)
                })
                .unwrap_or(id)
        }
        let mut dangling: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for item in prefix {
            match item {
                ConversationItem::Assistant(a) => {
                    dangling.extend(a.tool_calls.iter().map(|c| c.call_id()));
                }
                ConversationItem::ToolResult(r) => {
                    dangling.remove(plain_call_id(&r.tool_call_id));
                }
                ConversationItem::CustomToolOutput(o) => {
                    dangling.remove(o.call_id.as_str());
                }
                _ => {}
            }
        }
        dangling.is_empty()
    }
    let mut len = items.len();
    while len > 0 {
        if prefix_is_clean(&items[..len]) {
            return len;
        }
        len -= 1;
    }
    0
}
/// Decide the live-fork context.
///
/// Verbatim mirror (the cache-preserving path): when the parent's clean prefix
/// fits the child window (same 80% guard as resume), keep those items
/// BYTE-FOR-BYTE. We deliberately do NOT run `fork_filter_chat` here — its
/// step 1 strips synthetic-reason user items (`<system-reminder>`s, drained
/// monitor events, doom-loop warnings) that the parent actually sent and cached;
/// stripping them would diverge the child prefix at the first removed item and
/// cap radix reuse there. Only the incomplete trailing turn is trimmed
/// (`clean_fork_prefix_len`): between-turn spawns (goal planner) already end
/// clean, and a mid-turn `task` spawn drops just the dangling spawn call.
///
/// Summarized fallback (oversize or no clean prefix): the reasoning-aware
/// `fork_filter_chat` drops synthetics + trims the incomplete tail, then
/// `normalize_forked_context` summarizes. (This is the ONLY path that filters;
/// the verbatim path never does.)
///
/// Input that is empty or only `System` item(s) — before OR after filtering —
/// inherited nothing, so it fails open to `New` rather than a hollow fork.
fn select_native_fork_turns(
    mut items: Vec<ConversationItem>,
    count: Option<usize>,
) -> Vec<ConversationItem> {
    let Some(count) = count else { return items };
    items.truncate(clean_fork_prefix_len(&items));
    let start = items.iter().enumerate().rev()
        .filter(|(_, item)| matches!(item, ConversationItem::User(user) if user.synthetic_reason.is_none()))
        .take(count).last().map(|(index, _)| index).unwrap_or(0);
    if start == 0 {
        return items;
    }
    let head = items
        .first()
        .filter(|item| matches!(item, ConversationItem::System(_)))
        .cloned();
    let mut selected = items.split_off(start);
    if let Some(head) = head {
        selected.insert(0, head);
    }
    selected
}

fn verbatim_or_normalize_fork(
    items: Vec<xai_grok_sampling_types::conversation::ConversationItem>,
    child_context_window: u64,
) -> InitialContext {
    if !items
        .iter()
        .any(|i| !matches!(i, ConversationItem::System(_)))
    {
        return InitialContext {
            source: InitialContextSource::New,
            copy_error: Some("forked parent conversation has no inheritable content".to_string()),
            prefix_len: None,
            conversation: vec![],
            verbatim_fork: false,
        };
    }
    const SAFE_FORK_PERCENT: u64 = 80;
    let threshold = child_context_window * SAFE_FORK_PERCENT / 100;
    let clean_len = clean_fork_prefix_len(&items);
    let clean_has_content = items[..clean_len]
        .iter()
        .any(|i| !matches!(i, ConversationItem::System(_)));
    if clean_has_content
        && xai_chat_state::estimate_conversation_tokens(&items[..clean_len]) <= threshold
    {
        let mut conversation = items;
        conversation.truncate(clean_len);
        return InitialContext {
            source: InitialContextSource::Forked,
            copy_error: None,
            prefix_len: Some(clean_len),
            conversation,
            verbatim_fork: true,
        };
    }
    let mut filtered = items;
    crate::sampling::fork_filter_chat(&mut filtered);
    if !filtered
        .iter()
        .any(|i| !matches!(i, ConversationItem::System(_)))
    {
        return InitialContext {
            source: InitialContextSource::New,
            copy_error: Some("no inheritable parent content after filtering".to_string()),
            prefix_len: None,
            conversation: vec![],
            verbatim_fork: false,
        };
    }
    let (conversation, prefix_len) =
        xai_grok_subagent_resolution::context::normalize_forked_context(filtered);
    InitialContext {
        source: InitialContextSource::Forked,
        copy_error: None,
        prefix_len: Some(prefix_len),
        conversation,
        verbatim_fork: false,
    }
}
/// `true` only when the fork actually summarized (ran `normalize_forked_context`).
/// A verbatim mirror-fork inherits items as-is and never normalizes, so it reports
/// `false` even though its source is `Forked`.
fn fork_context_normalized(source: &InitialContextSource, verbatim_fork: bool) -> bool {
    matches!(source, InitialContextSource::Forked) && !verbatim_fork
}
/// Stamp `subagent_fork` / `forked` on the child summary (live path; disk copy already stamps).
fn parent_prompt_cache_affinity(ctx: &SubagentSpawnContext) -> String {
    let parent_dir = ctx
        .parent_session_info
        .as_ref()
        .map(session::persistence::session_dir)
        .unwrap_or_else(|| {
            session::persistence::session_dir(&SessionInfo {
                id: acp::SessionId::new(ctx.parent_session_id.clone()),
                cwd: ctx.parent_cwd.to_string_lossy().into_owned(),
            })
        });
    session::persistence::cache_affinity_from_session_dir(&parent_dir)
        .unwrap_or_else(|| ctx.parent_session_id.clone())
}

fn stamp_live_fork_session_metadata(
    child_session_info: &SessionInfo,
    parent_session_id: &str,
    parent_prompt_id: Option<String>,
    model_id: &str,
    inherited_prefix_len: Option<usize>,
    fork_context_source: &str,
    cache_affinity_id: Option<String>,
) {
    let dir = match session::persistence::ensure_owner_only_session_dir(child_session_info) {
        Ok(dir) => dir,
        Err(e) => {
            tracing::warn!(error = %e, "live fork: could not create child session dir for metadata stamp");
            return;
        }
    };
    let summary_path = dir.join("summary.json");
    let model = acp::ModelId::new(model_id);
    let mut summary = std::fs::read(&summary_path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .or_else(|| session::persistence::Summary::new(child_session_info, model).ok());
    let Some(ref mut summary) = summary else {
        tracing::warn!("live fork: could not load or create child summary");
        return;
    };
    summary.session_kind = Some("subagent_fork".to_string());
    summary.fork_context_source = Some(fork_context_source.to_string());
    summary.parent_session_id = Some(parent_session_id.to_string());
    summary.fork_parent_prompt_id = parent_prompt_id;
    summary.inherited_prefix_len = inherited_prefix_len;
    summary.forked_at = Some(chrono::Utc::now());
    if let Some(cache_affinity_id) = cache_affinity_id {
        summary.cache_affinity_id = Some(cache_affinity_id);
    }
    if let Ok(bytes) = serde_json::to_vec_pretty(summary)
        && let Err(e) = std::fs::write(&summary_path, bytes)
    {
        tracing::warn!(error = %e, "live fork: failed to write forked session summary");
    }
}
enum BootstrapInitialContext {
    Ready(InitialContext),
    /// Explicit resume_from failed — abort spawn (fail closed).
    ResumeAbort(String),
}
/// How the child's initial context is seeded, resolved in `handle_request`
/// after the effective child model is known: explicit `context` param >
/// child-model `subagent_context_default` > fresh; a resolved fork then
/// splits on model identity (same model = verbatim, different = digest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForkDirective {
    /// Fresh spawn — no inherited history.
    None,
    /// Same-model fork: parent raw items copied verbatim (window/tail guards,
    /// summarized `<background_context>` fallback).
    Verbatim,
    /// Cross-model fork: parent history rendered into a plaintext
    /// `<forked_context>` digest. Raw items never cross the model boundary.
    Digest,
}
impl ForkDirective {
    /// Resolve the directive from the caller's context request, the child
    /// model's catalog default, and the resolved child/parent model ids.
    pub(crate) fn resolve(
        requested: SubagentContextRequest,
        child_model_default: Option<xai_tool_types::SubagentContextMode>,
        child_model_id: &str,
        parent_model_id: &str,
    ) -> Self {
        if requested.resolve(child_model_default) != xai_tool_types::SubagentContextMode::Fork {
            return Self::None;
        }
        if child_model_id == parent_model_id {
            Self::Verbatim
        } else {
            Self::Digest
        }
    }
}
async fn load_subagent_history(directory: &Path) -> std::io::Result<Vec<ConversationItem>> {
    let directory = directory.to_path_buf();
    tokio::task::spawn_blocking(move || {
        crate::session::storage::jsonl::JsonlStorageAdapter::with_root(
            crate::util::grok_home::grok_home(),
        )
        .load_chat_history_from_dir(&directory)
    })
    .await
    .map_err(std::io::Error::other)?
}

fn resume_token_limit(context_window: u64, auto_compact_threshold_percent: u8) -> u64 {
    context_window.saturating_mul(u64::from(auto_compact_threshold_percent.min(95))) / 100
}

/// Phase 3: resume (fail-closed on copy error) > fork (live then disk, fail-open) > New.
/// Unresolved non-empty resume is aborted by the caller before this runs.
async fn bootstrap_initial_context(
    request: &SubagentRequest,
    resume_source: Option<&ResumeSourceData>,
    ctx: &SubagentSpawnContext,
    child_session_info: &SessionInfo,
    child_session_dir: &std::path::Path,
    effective_model_id: &str,
    child_context_window: u64,
    fork: ForkDirective,
) -> BootstrapInitialContext {
    if fork != ForkDirective::None && request.resume_from.is_some() {
        tracing::info!(
            subagent_id = %request.id,
            resume_from = ?request.resume_from,
            resume_resolved = resume_source.is_some(),
            "resume_from and fork context both set; resolved resume wins (fail-closed on copy error, never forks)"
        );
    }
    if let Some(source) = resume_source {
        let source_session_info = SessionInfo {
            id: acp::SessionId::new(source.child_session_id.clone()),
            cwd: source.child_cwd.clone(),
        };
        let storage = crate::session::storage::jsonl::JsonlStorageAdapter::with_root(
            crate::util::grok_home::grok_home(),
        );
        let copy_options = crate::session::storage::CopySessionOptions {
            parent_session_id: Some(source.child_session_id.clone()),
            new_model_id: Some(effective_model_id.to_string()),
            session_kind: Some("subagent_resume".to_string()),
            fork_context_source: Some("resumed".to_string()),
            fork_parent_prompt_id: request.parent_prompt_id.clone(),
            copy_plan_state: false,
            copy_plan_mode_state: false,
            copy_signals: false,
            copy_usage: false,
            copy_tool_state: true,
            fork_filter: false,
            ..Default::default()
        };
        use crate::session::storage::StorageAdapter as _;
        return match storage
            .copy_session_data(&source_session_info, child_session_info, copy_options)
            .await
        {
            Ok(result) => {
                let conversation = match load_subagent_history(child_session_dir).await {
                    Ok(items) if !items.is_empty() => items,
                    Ok(_) => {
                        return BootstrapInitialContext::ResumeAbort(format!(
                            "Cannot resume from subagent '{}': \
                             copied transcript is empty",
                            source.subagent_id,
                        ));
                    }
                    Err(e) => {
                        return BootstrapInitialContext::ResumeAbort(format!(
                            "Cannot resume from subagent '{}': \
                             failed to load copied transcript: {e}",
                            source.subagent_id,
                        ));
                    }
                };
                let estimated_tokens = xai_chat_state::estimate_conversation_tokens(&conversation);
                let threshold = resume_token_limit(
                    child_context_window,
                    ctx.resolve_auto_compact_threshold_percent(effective_model_id),
                );
                if child_context_window == 0 || estimated_tokens > threshold {
                    return BootstrapInitialContext::ResumeAbort(format!(
                        "Cannot resume from subagent '{}': source transcript \
                         (~{estimated_tokens} tokens) exceeds the resume limit \
                         ({threshold} of {child_context_window} tokens). Compact the source \
                         first, or resume on a model with a larger context window.",
                        source.subagent_id,
                    ));
                }
                tracing::info!(
                    subagent_id = %request.id,
                    source_subagent = %source.subagent_id,
                    chat_messages = result.chat_messages_copied,
                    tool_state = result.tool_state_copied,
                    estimated_tokens,
                    "Resume-copied source child session data into new child"
                );
                BootstrapInitialContext::Ready(resume_initial_context(conversation))
            }
            Err(e) => BootstrapInitialContext::ResumeAbort(format!(
                "Cannot resume from subagent '{}': failed to copy source session data: {e}",
                source.subagent_id,
            )),
        };
    }
    if fork == ForkDirective::None {
        return BootstrapInitialContext::Ready(InitialContext {
            source: InitialContextSource::New,
            copy_error: None,
            prefix_len: None,
            conversation: vec![],
            verbatim_fork: false,
        });
    }
    if fork == ForkDirective::Digest {
        return digest_fork_initial_context(
            request,
            ctx,
            child_session_info,
            effective_model_id,
            child_context_window,
        )
        .await;
    }
    let native_turns = request
        .runtime_overrides
        .native_agent
        .as_ref()
        .and_then(|native| native.fork_turns);
    let mut live_items = match ctx.parent_chat_state.as_ref() {
        Some(chat_state) => {
            let items = chat_state.get_conversation().await;
            if items.is_empty() { None } else { Some(items) }
        }
        None => None,
    };
    if live_items.is_none()
        && native_turns.is_some()
        && let Some(parent_info) = &ctx.parent_session_info
    {
        live_items = load_subagent_history(&session::persistence::session_dir(parent_info))
            .await
            .ok();
    }
    if let Some(items) = live_items {
        let ctx_out = tokio::task::spawn_blocking(move || {
            let items = select_native_fork_turns(items, native_turns);
            verbatim_or_normalize_fork(items, child_context_window)
        })
        .await
        .unwrap_or_else(|error| InitialContext {
            source: InitialContextSource::New,
            copy_error: Some(format!("Failed to prepare parent context: {error}")),
            prefix_len: None,
            conversation: Vec::new(),
            verbatim_fork: false,
        });
        tracing::info!(
            subagent_id = %request.id,
            subagent_type = %request.subagent_type,
            loaded_items = ctx_out.conversation.len(),
            source = ?ctx_out.source,
            verbatim = ctx_out.verbatim_fork,
            "Forked context from live parent_chat_state"
        );
        if matches!(ctx_out.source, InitialContextSource::Forked) {
            let marker = if ctx_out.verbatim_fork {
                "forked_verbatim"
            } else {
                "forked_summarized"
            };
            stamp_live_fork_session_metadata(
                child_session_info,
                &ctx.parent_session_id,
                request.parent_prompt_id.clone(),
                effective_model_id,
                ctx_out.prefix_len,
                marker,
                ctx_out
                    .verbatim_fork
                    .then(|| parent_prompt_cache_affinity(ctx)),
            );
        }
        return BootstrapInitialContext::Ready(ctx_out);
    }
    if let Some(ref parent_info) = ctx.parent_session_info {
        let storage = crate::session::storage::jsonl::JsonlStorageAdapter::with_root(
            crate::util::grok_home::grok_home(),
        );
        let copy_options = crate::session::storage::CopySessionOptions {
            parent_session_id: Some(ctx.parent_session_id.clone()),
            new_model_id: Some(effective_model_id.to_string()),
            session_kind: Some("subagent_fork".to_string()),
            fork_context_source: Some("forked".to_string()),
            fork_parent_prompt_id: request.parent_prompt_id.clone(),
            copy_plan_state: false,
            copy_plan_mode_state: false,
            copy_signals: false,
            copy_usage: false,
            copy_tool_state: false,
            fork_filter: true,
            ..Default::default()
        };
        use crate::session::storage::StorageAdapter as _;
        return match storage
            .copy_session_data(parent_info, child_session_info, copy_options)
            .await
        {
            Ok(result) => {
                tracing::info!(
                    subagent_id = %request.id,
                    subagent_type = %request.subagent_type,
                    chat_messages = result.chat_messages_copied,
                    tool_state = result.tool_state_copied,
                    "Fork-copied parent session data into child (disk fallback)"
                );
                let items = load_subagent_history(child_session_dir)
                    .await
                    .unwrap_or_else(|e| {
                        tracing::warn!(
                            error = %e,
                            "Failed to load forked chat history, starting with empty context"
                        );
                        vec![]
                    });
                BootstrapInitialContext::Ready(forked_initial_context(items))
            }
            Err(e) => {
                let err_msg = format!("{e}");
                tracing::warn!(
                    subagent_id = %request.id,
                    subagent_type = %request.subagent_type,
                    error = %e,
                    "Failed to fork-copy parent session, falling back to fresh"
                );
                BootstrapInitialContext::Ready(InitialContext {
                    source: InitialContextSource::New,
                    copy_error: Some(err_msg),
                    prefix_len: None,
                    conversation: vec![],
                    verbatim_fork: false,
                })
            }
        };
    }
    tracing::warn!(
        subagent_id = %request.id,
        subagent_type = %request.subagent_type,
        "fork requested but no live parent conversation or parent_session_info; falling back to fresh"
    );
    BootstrapInitialContext::Ready(InitialContext {
        source: InitialContextSource::New,
        copy_error: Some("parent conversation unavailable".to_string()),
        prefix_len: None,
        conversation: vec![],
        verbatim_fork: false,
    })
}
/// Fraction of the child's context window budgeted for the cross-model fork
/// digest (in tokens; converted to characters at ~4 chars/token).
const DIGEST_BUDGET_PERCENT: u64 = 35;
/// Floor for the digest character budget so tiny context windows still get a
/// usable digest.
const DIGEST_MIN_BUDGET_CHARS: usize = 8_000;
/// Cap on the plaintext source fed to the LLM compaction pass.
const DIGEST_LLM_SOURCE_CAP_CHARS: usize = 240_000;
/// Cross-model fork: render the parent history into a plaintext
/// `<forked_context>` digest and seed the child with
/// `[System(placeholder), User(digest)]` (prefix 2, mirroring the
/// summarized-fork shape). Raw parent items never reach the child, so
/// provider isolation holds by construction. Fails open to a fresh spawn.
async fn digest_fork_initial_context(
    request: &SubagentRequest,
    ctx: &SubagentSpawnContext,
    child_session_info: &SessionInfo,
    effective_model_id: &str,
    child_context_window: u64,
) -> BootstrapInitialContext {
    let fresh = |copy_error: String| {
        BootstrapInitialContext::Ready(InitialContext {
            source: InitialContextSource::New,
            copy_error: Some(copy_error),
            prefix_len: None,
            conversation: vec![],
            verbatim_fork: false,
        })
    };
    // Live parent conversation, else read-only disk fallback (no copy: the
    // child never persists raw parent items on the digest path).
    let mut items = match ctx.parent_chat_state.as_ref() {
        Some(chat_state) => chat_state.get_conversation().await,
        None => vec![],
    };
    if items.is_empty()
        && let Some(ref parent_info) = ctx.parent_session_info
    {
        let parent_dir = session::persistence::session_dir(parent_info);
        items = load_subagent_history(&parent_dir)
            .await
            .unwrap_or_else(|e| {
                tracing::warn!(error = %e, "digest fork: failed to load parent history from disk");
                vec![]
            });
    }
    if !items
        .iter()
        .any(|i| !matches!(i, ConversationItem::System(_)))
    {
        return fresh("parent conversation unavailable".to_string());
    }
    let items = select_native_fork_turns(
        items,
        request
            .runtime_overrides
            .native_agent
            .as_ref()
            .and_then(|native| native.fork_turns),
    );
    let budget_chars = ((child_context_window * DIGEST_BUDGET_PERCENT / 100) as usize)
        .saturating_mul(4)
        .max(DIGEST_MIN_BUDGET_CHARS);
    let plan =
        xai_grok_subagent_resolution::digest::plan_forked_context_digest(&items, budget_chars);
    let earlier_summary = if !plan.fits && plan.earlier_items > 0 {
        let source = xai_grok_subagent_resolution::digest::digest_earlier_source_text(
            &items,
            plan.earlier_items,
            DIGEST_LLM_SOURCE_CAP_CHARS,
        );
        llm_digest_summary(ctx, &source).await
    } else {
        None
    };
    let digest = xai_grok_subagent_resolution::digest::render_forked_context_digest(
        &items,
        budget_chars,
        &plan,
        earlier_summary.as_deref(),
    );
    tracing::info!(
        subagent_id = %request.id,
        subagent_type = %request.subagent_type,
        parent_items = items.len(),
        digest_chars = digest.len(),
        budget_chars,
        llm_compacted = earlier_summary.is_some(),
        "Seeded cross-model forked child with context digest"
    );
    stamp_live_fork_session_metadata(
        child_session_info,
        &ctx.parent_session_id,
        request.parent_prompt_id.clone(),
        effective_model_id,
        Some(2),
        "forked_digest",
        None,
    );
    BootstrapInitialContext::Ready(InitialContext {
        source: InitialContextSource::Forked,
        copy_error: None,
        prefix_len: Some(2),
        conversation: vec![
            ConversationItem::system(String::new()),
            ConversationItem::user(&digest),
        ],
        verbatim_fork: false,
    })
}
/// One-shot LLM compaction of the digest's earlier portion, routed on the
/// parent's own model and credentials (`ctx.sampling_config`). Fails open:
/// any error or timeout returns `None` and the deterministic metadata
/// summary stands in.
async fn llm_digest_summary(ctx: &SubagentSpawnContext, source: &str) -> Option<String> {
    use crate::sampling::ConversationRequest;
    const DIGEST_LLM_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(90);
    let client = match crate::sampling::Client::new(ctx.sampling_config.clone()) {
        Ok(client) => client,
        Err(e) => {
            tracing::warn!(error = %e, "digest fork: failed to build compaction client");
            return None;
        }
    };
    let request = ConversationRequest::from_items(vec![
        ConversationItem::system(
            "You compress agent conversation history. Summarize the transcript below into a \
             dense briefing for another agent that continues the work: goals, key findings, \
             files/paths touched, decisions made, and current state. Preserve concrete \
             identifiers (paths, symbols, commands, error messages). Plain text only, no \
             preamble.",
        ),
        ConversationItem::user(source),
    ])
    .with_model(&ctx.sampling_config.model)
    .with_max_output_tokens(4_000);
    let response = match tokio::time::timeout(
        DIGEST_LLM_TIMEOUT,
        client.conversation_collect(request),
    )
    .await
    {
        Ok(Ok(response)) => response,
        Ok(Err(e)) => {
            tracing::warn!(error = %e, "digest fork: LLM compaction failed; using deterministic summary");
            return None;
        }
        Err(_) => {
            tracing::warn!("digest fork: LLM compaction timed out; using deterministic summary");
            return None;
        }
    };
    let text = response
        .assistant()
        .map(|a| a.content.trim().to_string())
        .unwrap_or_default();
    if text.is_empty() { None } else { Some(text) }
}
/// Resolve the effective working directory for a child session.
///
/// Precedence: worktree path > `override_cwd` (non-empty) > parent cwd. The
/// caller selects `override_cwd`: a resumed child inherits the source's
/// effective cwd, a fresh spawn honors its `request.cwd`.
fn resolve_child_cwd(
    worktree_path: Option<&Path>,
    override_cwd: Option<&str>,
    parent_cwd: &Path,
) -> PathBuf {
    worktree_path
        .map(Path::to_path_buf)
        .or_else(|| override_cwd.filter(|s| !s.is_empty()).map(PathBuf::from))
        .unwrap_or_else(|| parent_cwd.to_path_buf())
}
/// The cwd a resumed child inherits from its source subagent, or `None` when
/// there is nothing to inherit (the caller then falls back to the parent cwd).
///
/// Only non-worktree sources inherit here — worktree-backed sources are reused
/// by the worktree path. The cwd is existence-checked because a source can be
/// pinned into a sibling's worktree that the snapshot stack later disposes;
/// resume otherwise skips cwd validation.
fn resume_inherited_cwd(source: Option<&ResumeSourceData>) -> Option<&str> {
    let source = source?;
    if source.worktree_path.is_some() || source.child_cwd.is_empty() {
        return None;
    }
    if !Path::new(&source.child_cwd).is_dir() {
        tracing::warn!(
            source_subagent_id = %source.subagent_id,
            child_cwd = %source.child_cwd,
            "Resume source cwd no longer exists; using parent workspace"
        );
        return None;
    }
    Some(source.child_cwd.as_str())
}
/// Select the cwd override for a child: a resume inherits the source's cwd
/// (never its own `request.cwd`); a fresh spawn uses `request.cwd`.
fn select_override_cwd<'a>(
    resume_source: Option<&'a ResumeSourceData>,
    request_cwd: Option<&'a str>,
) -> Option<&'a str> {
    if resume_source.is_some() {
        resume_inherited_cwd(resume_source)
    } else {
        request_cwd
    }
}
async fn load_resume_source(
    resume_id: &str,
    parent_session_id: &str,
    parent_cwd: &Path,
) -> Option<ResumeSourceData> {
    let resume_id = resume_id.to_owned();
    let parent_session_id = parent_session_id.to_owned();
    let parent_cwd = parent_cwd.to_path_buf();
    tokio::task::spawn_blocking(move || {
        durable_resume_source_for(&resume_id, &parent_session_id, &parent_cwd)
    })
    .await
    .unwrap_or_else(|error| {
        tracing::warn!(%error, "failed to load subagent resume metadata");
        None
    })
}

fn durable_resume_source_for(
    id: &str,
    parent_session_id: &str,
    parent_cwd: &Path,
) -> Option<ResumeSourceData> {
    let parent_info = SessionInfo {
        id: acp::SessionId::new(parent_session_id),
        cwd: parent_cwd.to_string_lossy().into_owned(),
    };
    let meta_path = session::persistence::session_dir(&parent_info)
        .join("subagents")
        .join(id)
        .join("meta.json");
    let data = std::fs::read_to_string(meta_path).ok()?;
    let meta: SubagentMeta = serde_json::from_str(&data).ok()?;
    if meta.parent_session_id != parent_session_id
        || !matches!(meta.status.as_str(), "completed" | "failed" | "cancelled")
    {
        return None;
    }
    Some(ResumeSourceData {
        subagent_id: meta.subagent_id,
        child_session_id: meta.child_session_id,
        child_cwd: meta.child_cwd.unwrap_or_default(),
        worktree_path: meta.worktree_path.map(PathBuf::from),
        snapshot_ref: meta.snapshot_ref,
        subagent_type: meta.subagent_type,
        persona: meta.persona,
        model_id: meta.effective_model_id,
        model_route: meta.model_route,
    })
}
/// Resolve the MCP pool a child subagent should import from its parent.
///
/// Inheritance applies to **every** agent source (built-in, user, project,
/// and plugin). Plugin agents are not excluded: the parent already connected
/// these servers for the session. Agent-owned `mcpServers` (spawned by the
/// child itself) are handled separately and remain blocked for plugins.
///
/// Returns `None` when there is no parent pool or `inheritance` is
/// [`McpInheritance::None`] (avoids an empty import call downstream).
fn resolve_inherited_mcp_pool(
    parent_pool: Option<crate::session::mcp_servers::SharedMcpPool>,
    inheritance: &xai_grok_agent::config::McpInheritance,
) -> Option<crate::session::mcp_servers::SharedMcpPool> {
    parent_pool.and_then(|pool| filter_pool_by_inheritance(pool, inheritance))
}
/// Apply `McpInheritance` filtering to a parent MCP pool snapshot.
///
/// Returns `None` for `McpInheritance::None` (no pool at all — avoids
/// an empty import call downstream). For `Named`/`Except`, retains or
/// removes the matching server names in-place.
fn filter_pool_by_inheritance(
    mut pool: crate::session::mcp_servers::SharedMcpPool,
    inheritance: &xai_grok_agent::config::McpInheritance,
) -> Option<crate::session::mcp_servers::SharedMcpPool> {
    match inheritance {
        McpInheritance::All => Some(pool),
        McpInheritance::None => None,
        McpInheritance::Named(names) => {
            let before = pool.server_names().count();
            pool.restrict_to(names.iter().cloned());
            tracing::debug!(
                before,
                after = pool.server_names().count(),
                ?names,
                "MCP inheritance: Named filter applied"
            );
            Some(pool)
        }
        McpInheritance::Except(names) => {
            let before = pool.server_names().count();
            pool.exclude_names(names.iter().cloned());
            tracing::debug!(
                before,
                after = pool.server_names().count(),
                ?names,
                "MCP inheritance: Except filter applied"
            );
            Some(pool)
        }
    }
}
/// Resolve a subagent type name to its `AgentDefinition`, with the parent
/// session's CLI tool/permission overrides already applied (so the spawn path
/// can never obtain a definition that skips them).
fn resolve_agent_definition(
    subagent_type: &str,
    ctx: &SubagentSpawnContext,
) -> Option<xai_grok_agent::config::AgentDefinition> {
    let cli_agents = ctx
        .agent_config
        .as_ref()
        .map(|config| config.cli_agents.as_slice())
        .unwrap_or_default();
    let resolution_context = xai_grok_subagent_resolution::DefinitionResolutionContext {
        cwd: &ctx.parent_cwd,
        plugins: ctx.plugin_registry.as_deref(),
        cli_agents,
        toggles: &ctx.subagent_toggle,
        allowed_types: ctx.allowed_subagent_types.as_deref(),
    };
    let mut def = xai_grok_subagent_resolution::discover_agent_definition(
        subagent_type,
        &resolution_context,
    )?;
    ctx.apply_session_cli_overrides(&mut def);
    Some(def)
}
fn available_agent_names(ctx: &SubagentSpawnContext) -> Vec<String> {
    let cli_agents = ctx
        .agent_config
        .as_ref()
        .map(|config| config.cli_agents.as_slice())
        .unwrap_or_default();
    xai_grok_subagent_resolution::available_agent_names(
        &xai_grok_subagent_resolution::DefinitionResolutionContext {
            cwd: &ctx.parent_cwd,
            plugins: ctx.plugin_registry.as_deref(),
            cli_agents,
            toggles: &ctx.subagent_toggle,
            allowed_types: ctx.allowed_subagent_types.as_deref(),
        },
    )
}
/// Minimal per-session context for `validate_subagent_type`.
/// Avoids the heavy `SubagentSpawnContext` clone on the validation hot path.
#[derive(Default)]
pub(crate) struct SubagentValidationContext {
    pub parent_cwd: PathBuf,
    pub plugin_registry: Option<Arc<xai_grok_agent::plugins::PluginRegistry>>,
    pub subagent_toggle: HashMap<String, bool>,
    pub allowed_subagent_types: Option<Vec<String>>,
    pub cli_agent_names: Vec<String>,
}
/// Synchronously validate a subagent type against discovery + toggle + allow-list.
/// `Unknown { available }` is sorted by `str::cmp` for stable rendering.
pub(crate) fn validate_subagent_type(
    subagent_type: &str,
    ctx: &SubagentValidationContext,
) -> SubagentValidateTypeOutcome {
    let context = xai_grok_subagent_resolution::DefinitionValidationContext {
        cwd: &ctx.parent_cwd,
        plugins: ctx.plugin_registry.as_deref(),
        cli_agent_names: &ctx.cli_agent_names,
        toggles: &ctx.subagent_toggle,
        allowed_types: ctx.allowed_subagent_types.as_deref(),
    };
    match xai_grok_subagent_resolution::validate_agent_name(subagent_type, &context) {
        Ok(()) => SubagentValidateTypeOutcome::Ok,
        Err(xai_grok_subagent_resolution::ResolutionError::Unknown { available, .. }) => {
            SubagentValidateTypeOutcome::Unknown { available }
        }
        Err(xai_grok_subagent_resolution::ResolutionError::Disabled { .. }) => {
            SubagentValidateTypeOutcome::Disabled
        }
        Err(xai_grok_subagent_resolution::ResolutionError::NotAllowed { allowed, .. }) => {
            SubagentValidateTypeOutcome::NotAllowed { allowed }
        }
        Err(
            xai_grok_subagent_resolution::ResolutionError::PersonaResolution(_)
            | xai_grok_subagent_resolution::ResolutionError::ResumeValidation(_),
        ) => SubagentValidateTypeOutcome::ValidationUnavailable,
    }
}
/// Gate an already-resolved subagent type against the `[subagents.toggle]`
/// disable map and the parent's allow-list.
///
/// The caller must have already confirmed the type resolves to an
/// `AgentDefinition`; this checks ONLY the toggle + allow-list gates,
/// returning `Ok` when the type may run and `Disabled` / `NotAllowed`
/// otherwise (never `Unknown` / `ValidationUnavailable`). Shared by
/// [`run_shell_child`] and [`describe_subagent_type`] so both apply
/// identical gates.
fn gate_subagent_type(
    subagent_type: &str,
    ctx: &SubagentSpawnContext,
) -> SubagentValidateTypeOutcome {
    let cli_agents = ctx
        .agent_config
        .as_ref()
        .map(|config| config.cli_agents.as_slice())
        .unwrap_or_default();
    let resolution_context = xai_grok_subagent_resolution::DefinitionResolutionContext {
        cwd: &ctx.parent_cwd,
        plugins: ctx.plugin_registry.as_deref(),
        cli_agents,
        toggles: &ctx.subagent_toggle,
        allowed_types: ctx.allowed_subagent_types.as_deref(),
    };
    match xai_grok_subagent_resolution::gate_agent_definition(subagent_type, &resolution_context) {
        Ok(()) => SubagentValidateTypeOutcome::Ok,
        Err(xai_grok_subagent_resolution::ResolutionError::Disabled { .. }) => {
            SubagentValidateTypeOutcome::Disabled
        }
        Err(xai_grok_subagent_resolution::ResolutionError::NotAllowed { allowed, .. }) => {
            SubagentValidateTypeOutcome::NotAllowed { allowed }
        }
        Err(
            xai_grok_subagent_resolution::ResolutionError::Unknown { .. }
            | xai_grok_subagent_resolution::ResolutionError::PersonaResolution(_)
            | xai_grok_subagent_resolution::ResolutionError::ResumeValidation(_),
        ) => SubagentValidateTypeOutcome::ValidationUnavailable,
    }
}
pub(crate) fn subagent_harness_flavor_is_representable(agent_type: &str) -> bool {
    xai_grok_subagent_resolution::subagent_harness_flavor_is_representable(agent_type)
}
/// Apply the harness-dependent toolset/prompt re-selection to a resolved
/// agent definition.
///
/// The harness flavor (alternate vs grok-build) normally follows the PARENT
/// agent: `GrokBuildOrchestrator` parents give children
/// the alternate harness; the orchestrator keeps children lean, and other parents
/// inherit the file-tool override (hashline vs standard). A `/goal` role may
/// pass `harness_agent_type` to OVERRIDE that flavor regardless of the parent
/// (so a grok-build session can run an alternate-harness verifier and vice-versa);
/// `None` for every non-goal spawn ⇒ the parent decides (unchanged). The base
/// toolset stays role-dependent on `subagent_type` (general-purpose →
/// implementer, else explorer), so the role keeps a capable toolset on the
/// chosen harness.
///
/// Extracted so both [`run_shell_child`] (real spawn) and
/// [`describe_subagent_type`] (read-only probe) build the SAME `tool_config`
/// for a given `(subagent_type, harness_agent_type, parent_name)` — no
/// duplication.
fn resolve_subagent_toolset(
    subagent_type: &str,
    harness_agent_type: Option<&str>,
    ctx: &SubagentSpawnContext,
    definition: &mut xai_grok_agent::config::AgentDefinition,
) {
    let resolution_context = xai_grok_subagent_resolution::HarnessToolsetContext {
        harness_override: harness_agent_type,
        parent_agent_name: ctx.parent_agent_name.as_deref(),
        parent_model_agent_type: ctx.parent_model_agent_type.as_deref(),
        file_tool_overrides: ctx.file_tool_overrides.as_deref(),
    };
    xai_grok_subagent_resolution::apply_harness_toolset(
        subagent_type,
        &resolution_context,
        definition,
    );
    if let Some(harness_agent_type) = harness_agent_type {
        let _ = rebind_builtin_subagent_to_strict_harness(definition, harness_agent_type, ctx);
    }
}
/// Match a strict-harness tool's kind against the role's allowed kinds.
///
/// Grok Build `list_dir` reports [`ToolKind::List`] whereas Codex `list_dir`
/// reports [`ToolKind::ListDir`]. Treat both as the same directory-listing
/// capability so rebinding a built-in role (`general-purpose`, `explore`,
/// `plan`) to the `codex` harness keeps `Codex:list_dir`.
fn strict_harness_kind_allowed(kind: ToolKind, allowed_kinds: &[ToolKind]) -> bool {
    match kind {
        ToolKind::List | ToolKind::ListDir => {
            allowed_kinds.contains(&ToolKind::List) || allowed_kinds.contains(&ToolKind::ListDir)
        }
        other => allowed_kinds.contains(&other),
    }
}

/// Rebind a built-in subagent role to the strict harness required by its
/// effective model while preserving the role's capability shape.
///
/// Model overrides select a new provider/model route after the subagent role
/// has already been resolved. Strict harnesses such as `codex` are not wire
/// compatible with the stock Grok Build role definition: they require their
/// own prompt and file-tool family (`apply_patch`, Codex read/list/grep). The
/// role identity remains intact, while the strict harness prompt and toolset
/// replace the incompatible contract. Tools are filtered to the kinds the role
/// originally exposed so `explore` and `plan` do not gain write or execute
/// access.
fn rebind_builtin_subagent_to_strict_harness(
    definition: &mut xai_grok_agent::config::AgentDefinition,
    harness_agent_type: &str,
    ctx: &SubagentSpawnContext,
) -> Result<bool, String> {
    if !matches!(
        definition.scope,
        xai_grok_agent::config::AgentScope::BuiltIn
    ) || !matches!(
        definition.name.as_str(),
        "general-purpose" | "explore" | "plan"
    ) {
        return Ok(false);
    }
    if !xai_grok_agent::config::is_strict_harness_agent_type(harness_agent_type) {
        return Ok(false);
    }
    let harness = resolve_agent_definition(harness_agent_type, ctx).ok_or_else(|| {
        format!(
            "model requires strict harness '{harness_agent_type}', but that harness is unavailable"
        )
    })?;
    if !harness.is_strict_harness() {
        return Err(format!(
            "model requires strict harness '{harness_agent_type}', but the resolved definition is not strict"
        ));
    }

    let allowed_kinds: Vec<ToolKind> = definition
        .tool_config
        .tools
        .iter()
        .filter_map(|tool| tool.kind)
        .collect();
    let original_untyped_tools: Vec<_> = definition
        .tool_config
        .tools
        .iter()
        .filter(|tool| tool.kind.is_none())
        .cloned()
        .collect();
    let mut tool_config = harness.tool_config;
    tool_config.tools.retain(|tool| {
        tool.kind
            .is_some_and(|kind| strict_harness_kind_allowed(kind, &allowed_kinds))
    });
    for tool in original_untyped_tools {
        if !tool_config
            .tools
            .iter()
            .any(|candidate| candidate.id == tool.id)
        {
            tool_config.tools.push(tool);
        }
    }

    definition.prompt_mode = harness.prompt_mode;
    definition.tool_config = tool_config;
    definition.inject_default_tools = harness.inject_default_tools;
    definition.tools = harness.tools;
    definition.disallowed_tools = harness.disallowed_tools;
    definition.tool_overrides = harness.tool_overrides;
    definition.system_prompt = harness.system_prompt;
    definition.user_message_template = harness.user_message_template;
    Ok(true)
}
/// Map a resolved `ToolServerConfig` into a [`SubagentTypeSummary`].
///
/// Keys on each entry's `ToolConfig.kind` (first tool per kind wins).
/// Entries with `kind: None` — `from_id`/MCP/custom tools — are SKIPPED, so
/// this is NOT a byte-for-byte equivalent of the finalize-time `kind_to_name`
/// map (which keys on the registry `entry.kind`); the two agree for the
/// builtin goal toolsets, where every tool's kind is populated by
/// `From<&T: Tool>`, but diverge for `kind: None` tools (which carry no
/// capability signal anyway). The client-facing name is
/// `ToolConfig::resolve_client_name(default_id)` where `default_id` is the
/// unqualified tool id (the `"<namespace>:"` prefix on `tc.id` is stripped),
/// so a `name_override` is reflected. The read/search/execute flags are what
/// the per-role capability gates key on.
fn summarize_tool_config(
    config: &xai_grok_tools::registry::types::ToolServerConfig,
) -> SubagentTypeSummary {
    let mut tool_names: HashMap<ToolKind, String> = HashMap::new();
    for tc in &config.tools {
        let Some(kind) = tc.kind else { continue };
        let default_id = tc.id.rsplit(':').next().unwrap_or(tc.id.as_str());
        let client_name = tc.resolve_client_name(default_id);
        tool_names.entry(kind).or_insert(client_name);
    }
    SubagentTypeSummary {
        can_read: tool_names.contains_key(&ToolKind::Read),
        can_search: tool_names.contains_key(&ToolKind::Search),
        can_execute: tool_names.contains_key(&ToolKind::Execute),
        tool_names,
    }
}
/// Describe a subagent type's resolved toolset WITHOUT spawning it.
///
/// Runs the same resolution path as [`run_shell_child`] —
/// [`resolve_agent_definition`] + [`gate_subagent_type`] +
/// [`resolve_subagent_toolset`] — then summarizes the resulting
/// `tool_config`. Backs the `SubagentEvent::DescribeType` drain arm; the
/// parent uses the summary for the per-role capability gate and prompt
/// rendering before committing a configured `/goal` `{model, agent_type}` pair.
///
/// `harness_agent_type` is the `/goal`-only harness override: when set it must
/// resolve to an `AgentDefinition` via this module's [`resolve_agent_definition`]
/// (name-based project/plugin/builtin lookup — `by_name_in_cwd_with_plugins` +
/// `BuiltinAgentName`). That is equivalent to the main session for builtin
/// harness names but does NOT apply the main session's env / ACP-profile /
/// strict-harness precedence. An unresolvable harness returns `Unknown` so the
/// `/goal` caller fails open to the session harness; otherwise it decides the
/// summarized toolset's flavor. `None` (every non-goal probe) defers the flavor
/// to the parent agent (unchanged).
pub(crate) fn describe_subagent_type(
    subagent_type: &str,
    harness_agent_type: Option<&str>,
    ctx: &SubagentSpawnContext,
) -> SubagentDescribeOutcome {
    if let Some(harness) = harness_agent_type
        && resolve_agent_definition(harness, ctx).is_none()
    {
        return SubagentDescribeOutcome::Unknown {
            available: available_agent_names(ctx),
        };
    }
    let Some(mut definition) = resolve_agent_definition(subagent_type, ctx) else {
        return SubagentDescribeOutcome::Unknown {
            available: available_agent_names(ctx),
        };
    };
    match gate_subagent_type(subagent_type, ctx) {
        SubagentValidateTypeOutcome::Disabled => return SubagentDescribeOutcome::Disabled,
        SubagentValidateTypeOutcome::NotAllowed { allowed } => {
            return SubagentDescribeOutcome::NotAllowed { allowed };
        }
        SubagentValidateTypeOutcome::Unknown { available } => {
            return SubagentDescribeOutcome::Unknown { available };
        }
        SubagentValidateTypeOutcome::ValidationUnavailable
        | SubagentValidateTypeOutcome::CoordinatorGone => {
            return SubagentDescribeOutcome::Unavailable;
        }
        SubagentValidateTypeOutcome::Ok => {}
        _ => return SubagentDescribeOutcome::Unavailable,
    }
    resolve_subagent_toolset(subagent_type, harness_agent_type, ctx, &mut definition);
    SubagentDescribeOutcome::Ok(summarize_tool_config(&definition.tool_config))
}
/// Resolve a subagent's turn limit: its own `maxTurns` wins, else inherit the parent's.
fn resolve_subagent_max_turns(
    definition_max_turns: Option<u32>,
    parent_max_turns: Option<usize>,
) -> Option<usize> {
    definition_max_turns
        .map(|v| v as usize)
        .or(parent_max_turns)
}
/// Resolve a retained worktree or restore its snapshot; never run a resumed
/// isolated child in the parent checkout when identity or restoration fails.
/// Prepare the isolated worktree for a resumed subagent.
///
/// Returns `(worktree_path, rehydrated_now)`, where `rehydrated_now` is `true`
/// when a previously removed worktree was freshly restored from `snapshot_ref`
/// (and must therefore be removed again if setup fails before the child runs).
async fn prepare_resume_subagent_worktree(
    dest: &std::path::Path,
    source_repo: &std::path::Path,
    original_subagent_id: &str,
    snapshot_ref: Option<&str>,
) -> anyhow::Result<(std::path::PathBuf, bool)> {
    match std::fs::symlink_metadata(dest) {
        Ok(_) => {
            xai_grok_workspace::worktree::validate_subagent_worktree_for_resume(
                dest,
                source_repo,
                original_subagent_id,
            )
            .await?;
            Ok((dest.to_path_buf(), false))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let snapshot_ref = snapshot_ref.ok_or_else(|| {
                anyhow::anyhow!("isolated worktree is missing and no snapshot is available")
            })?;
            let restored = crate::session::worktree::rehydrate_subagent_worktree(
                dest,
                source_repo,
                snapshot_ref,
                Some(original_subagent_id),
            )
            .await?;
            Ok((restored, true))
        }
        Err(error) => Err(error.into()),
    }
}
/// The parent session's working directory — the source path for a subagent
/// worktree. Prefers the reconstructed `SessionInfo` cwd, falling back to
/// `parent_cwd`.
fn parent_source_cwd(ctx: &SubagentSpawnContext) -> std::path::PathBuf {
    ctx.parent_session_info
        .as_ref()
        .map(|i| std::path::PathBuf::from(&i.cwd))
        .unwrap_or_else(|| std::path::PathBuf::from(&ctx.parent_cwd))
}
/// Effective permission mode for a spawned subagent. Plugin agents never honor a
/// non-default mode; under the pin, `bypassPermissions` downgrades to `Default`
/// so a repo/profile/`--agents` def can't restore auto-approve. Caller logs it.
fn resolve_subagent_permission_mode(
    requested: xai_grok_agent::config::PermissionMode,
    is_plugin: bool,
    policy_block: Option<&'static str>,
) -> xai_grok_agent::config::PermissionMode {
    if is_plugin {
        return PermissionMode::Default;
    }
    if policy_block.is_some() && requested == PermissionMode::BypassPermissions {
        return PermissionMode::Default;
    }
    requested
}
/// Main repo root for a subagent's source: the durable repo a completion snapshot is transferred into and the repo a resume rehydrates from — both arms MUST resolve this identically.
fn resolve_subagent_source_repo(ctx: &SubagentSpawnContext) -> std::path::PathBuf {
    let source_cwd = parent_source_cwd(ctx);
    xai_grok_workspace::session::git::find_main_repo_root_from_path(&source_cwd)
        .unwrap_or(source_cwd)
}
enum SubagentWaitOutcome {
    Cancelled,
    TurnResult(Box<Result<SubagentPromptTurnResult, oneshot::error::RecvError>>),
}

struct SubagentWaitResult {
    outcome: SubagentWaitOutcome,
    final_text_override: Option<String>,
}

impl SubagentWaitResult {
    fn new(outcome: SubagentWaitOutcome) -> Self {
        Self {
            outcome,
            final_text_override: None,
        }
    }

    fn cancelled() -> Self {
        Self::new(SubagentWaitOutcome::Cancelled)
    }
}

const SUBAGENT_FINAL_SUMMARY_MIN_CHARS: usize = 200;
const SUBAGENT_FINAL_SUMMARY_CONTINUATION_PROMPT: &str = concat!(
    "Your previous final response is too brief for a parent-agent handoff. Continue with a ",
    "technically complete handoff summary covering the work performed, key files or components ",
    "touched or inspected, decisions made, verification status, remaining risks, and exact next ",
    "steps. Be concise but complete."
);

fn should_request_final_summary_continuation(text: &str) -> bool {
    let trimmed = text.trim();
    !trimmed.is_empty() && trimmed.chars().count() < SUBAGENT_FINAL_SUMMARY_MIN_CHARS
}

fn is_completed_subagent_wait_outcome(outcome: &SubagentWaitOutcome) -> bool {
    matches!(
        outcome,
        SubagentWaitOutcome::TurnResult(result)
            if matches!(
                &**result,
                Ok(Ok(crate::session::commands::PromptTurnOk {
                    completion_kind: crate::session::commands::PromptCompletionKind::Completed,
                    ..
                }))
            )
    )
}

fn select_final_summary_wait_result(
    initial: SubagentWaitOutcome,
    initial_text: String,
    continuation: SubagentWaitOutcome,
    continuation_text: &str,
) -> SubagentWaitResult {
    if matches!(&continuation, SubagentWaitOutcome::Cancelled) {
        return SubagentWaitResult::cancelled();
    }
    if is_completed_subagent_wait_outcome(&continuation)
        && continuation_text.trim().chars().count() > initial_text.trim().chars().count()
    {
        return SubagentWaitResult::new(continuation);
    }
    SubagentWaitResult {
        outcome: initial,
        final_text_override: Some(initial_text),
    }
}

async fn await_subagent_turn_with_summary_floor(
    child_handle: &crate::session::SessionHandle,
    prompt_rx: oneshot::Receiver<SubagentPromptTurnResult>,
    cancel_token: CancellationToken,
) -> SubagentWaitResult {
    let initial = await_subagent_turn_or_cancellation(prompt_rx, cancel_token.clone()).await;
    if cancel_token.is_cancelled() {
        return SubagentWaitResult::cancelled();
    }
    if !is_completed_subagent_wait_outcome(&initial) {
        return SubagentWaitResult::new(initial);
    }
    let initial_text = child_actor_query(
        "initial_assistant_report",
        child_handle
            .chat_state_handle
            .get_trailing_assistant_report(),
        None,
    )
    .await
    .unwrap_or_default();
    if !should_request_final_summary_continuation(&initial_text) {
        return SubagentWaitResult::new(initial);
    }
    if cancel_token.is_cancelled() {
        return SubagentWaitResult::cancelled();
    }
    let (respond_to, continuation_rx) = oneshot::channel();
    if child_handle
        .cmd_tx
        .send(crate::session::commands::SessionCommand::Prompt {
            prompt_id: format!("subagent-summary-floor-{}", uuid::Uuid::now_v7()),
            origin: None,
            prompt_blocks: vec![agent_client_protocol::ContentBlock::Text(
                agent_client_protocol::TextContent::new(SUBAGENT_FINAL_SUMMARY_CONTINUATION_PROMPT),
            )],
            prompt_mode: crate::session::plan_mode::PromptMode::Agent,
            artifact_upload_ctx: None,
            client_identifier: None,
            screen_mode: None,
            verbatim: true,
            traceparent: xai_file_utils::trace_context::current_traceparent(),
            json_schema: None,
            send_now: false,
            admission: None,
            tool_overrides_update: None,
            respond_to,
            persist_ack: None,
            parsed_prompt_tx: None,
            initial_child_prompt_ready: None,
        })
        .is_err()
    {
        return SubagentWaitResult::new(initial);
    }
    let continuation =
        await_subagent_turn_or_cancellation(continuation_rx, cancel_token.clone()).await;
    if cancel_token.is_cancelled() {
        return SubagentWaitResult::cancelled();
    }
    let continuation_text = if is_completed_subagent_wait_outcome(&continuation) {
        child_actor_query(
            "continuation_assistant_report",
            child_handle
                .chat_state_handle
                .get_trailing_assistant_report(),
            None,
        )
        .await
        .unwrap_or_default()
    } else {
        String::new()
    };
    if cancel_token.is_cancelled() {
        return SubagentWaitResult::cancelled();
    }
    select_final_summary_wait_result(initial, initial_text, continuation, &continuation_text)
}

async fn await_subagent_turn_or_cancellation(
    prompt_rx: oneshot::Receiver<SubagentPromptTurnResult>,
    cancel_token: CancellationToken,
) -> SubagentWaitOutcome {
    tokio::select! {
        _ = cancel_token.cancelled() => SubagentWaitOutcome::Cancelled,
        turn_result = prompt_rx => SubagentWaitOutcome::TurnResult(Box::new(turn_result)),
    }
}
async fn signals_snapshot_counts(child_handle: &SessionHandle) -> (u32, u32) {
    child_actor_query(
        "signals_snapshot",
        child_handle.signals_handle.snapshot(),
        None,
    )
    .await
    .map(|snapshot| (snapshot.tool_call_count, snapshot.turn_count))
    .unwrap_or((0, 0))
}

async fn child_actor_query<Output>(
    what: &'static str,
    query: impl std::future::Future<Output = Output>,
    fallback: Output,
) -> Output {
    match tokio::time::timeout(std::time::Duration::from_secs(10), query).await {
        Ok(value) => value,
        Err(_) => {
            tracing::warn!(
                query = what,
                "child actor did not answer in time; using fallback"
            );
            fallback
        }
    }
}
fn cancellation_error_message(
    category: Option<xai_grok_session_events::types::CancellationCategory>,
    context: Option<&crate::session::commands::CancellationContext>,
) -> String {
    let detail = context.and_then(|ctx| {
        let tool = ctx.tool_name.as_deref();
        let reason = ctx.reason.as_deref();
        let hook = ctx.hook_name.as_deref();
        match (tool, reason, hook) {
            (Some(t), Some(r), Some(h)) => Some(format!("{r} for tool `{t}` (hook: {h})")),
            (Some(t), Some(r), None) => Some(format!("{r} for tool `{t}`")),
            (Some(t), None, _) => Some(format!("tool `{t}`")),
            _ => None,
        }
    });
    match (category, &detail) {
        (Some(CancellationCategory::PermissionRejected), Some(d)) => {
            format!("Subagent turn was cancelled: user rejected permission — {d}")
        }
        (Some(CancellationCategory::PermissionRejected), None) => {
            "Subagent turn was cancelled: user rejected a permission prompt".to_string()
        }
        (Some(CancellationCategory::PermissionCancelled), _) => {
            "Subagent turn was cancelled: user cancelled a permission prompt".to_string()
        }
        (Some(CancellationCategory::HookDenied), Some(d)) => {
            format!("Subagent turn was cancelled: hook denied — {d}")
        }
        (Some(CancellationCategory::HookDenied), None) => {
            "Subagent turn was cancelled: blocked by a hook".to_string()
        }
        (Some(CancellationCategory::MidTurnAbort), _) => {
            "Subagent turn was cancelled: aborted mid-turn".to_string()
        }
        _ => "Subagent turn was cancelled".to_string(),
    }
}
/// Whether a completed subagent should trigger an auto-wake synthetic prompt.
///
/// Returns `true` only for background subagents with auto-wake enabled whose
/// result has not already been consumed (via block-wait or explicit kill).
/// Also suppressed while the parent's goal loop is active (mirrors the bash
/// gate in `notification_bridge`); skipping the inject also skips the
/// the completion reservation, leaving surfaces 2/3 free to drain it.
/// `parent_channel_open` folds `inject_subagent_completed_prompt`'s own
/// no-channel bail into the decision, so the `will_wake` stamped on the
/// completion notification can never promise a wake the inject won't do.
///
/// `cancelled` results never wake: a child dies cancelled because the user
/// (or parent teardown) killed it — most acutely the Ctrl+C race where the
/// shared coordinator's caller-gone reap (`background_if_caller_gone`)
/// detaches a foreground child to background moments before the in-flight
/// `SubagentEvent::Cancel` lands its token, which would otherwise wake the
/// model right after the user stopped everything. The completion is still
/// recorded, so reminder/drain surfaces can report it later.
fn should_auto_wake_subagent(
    run_in_background: bool,
    cancelled: bool,
    auto_wake_enabled: bool,
    block_waited: bool,
    explicitly_killed: bool,
    goal_loop_active: bool,
    parent_channel_open: bool,
) -> bool {
    run_in_background
        && !cancelled
        && auto_wake_enabled
        && !block_waited
        && !explicitly_killed
        && !goal_loop_active
        && parent_channel_open
}
/// Inject a synthetic prompt into the parent session for a completed background
/// subagent, enabling auto-wake when the agent is idle.
///
/// Only called for background subagents when auto-wake is enabled
/// and the result has not been consumed (via block-wait or explicit kill).
fn inject_subagent_completed_prompt(
    subagent_id: &str,
    result: &SubagentResult,
    request: &SubagentRequest,
    task_completion_reservations: &Option<
        xai_grok_tools::reminders::task_completion::TaskCompletionReservations,
    >,
    parent_cmd_tx: Option<&mpsc::UnboundedSender<SessionCommand>>,
    task_output_tool_name: &str,
    synthetic_trace_tx: &Option<
        mpsc::UnboundedSender<crate::upload::turn::SyntheticTurnTraceRequest>,
    >,
    gateway: &GatewaySender,
    admission_generation: Option<&str>,
) -> bool {
    let Some(cmd_tx) = parent_cmd_tx else {
        return false;
    };
    if let Some(reservations) = task_completion_reservations {
        reservations.reserve(subagent_id.to_string());
    }
    let summary =
        xai_grok_tools::implementations::grok_build::task::completion_summary(request, result);
    let message = xai_grok_tools::reminders::task_completion::format_subagent_completion(
        &summary,
        Some(task_output_tool_name),
        None,
    );
    let wrapped = xai_grok_tools::reminders::wrap_reminder(&message);
    let prompt_id = format!("subagent-completed-{subagent_id}");
    let before_rx = if synthetic_trace_tx.is_some() {
        let (before_tx, before_rx) = tokio::sync::oneshot::channel();
        let _ = cmd_tx.send(SessionCommand::CopyFile {
            respond_to: before_tx,
        });
        Some(before_rx)
    } else {
        None
    };
    let (respond_to, completion_rx) = tokio::sync::oneshot::channel();
    let prompt_blocks = vec![acp::ContentBlock::Text(acp::TextContent::new(wrapped))];
    if cmd_tx
        .send(SessionCommand::Prompt {
            prompt_id: prompt_id.clone(),
            origin: None,
            prompt_blocks,
            prompt_mode: crate::session::plan_mode::PromptMode::Agent,
            artifact_upload_ctx: None,
            client_identifier: None,
            screen_mode: None,
            verbatim: true,
            traceparent: None,
            json_schema: None,
            send_now: false,
            admission: None,
            tool_overrides_update: None,
            respond_to,
            persist_ack: None,
            parsed_prompt_tx: None,
            initial_child_prompt_ready: None,
        })
        .is_err()
    {
        if let Some(reservations) = task_completion_reservations {
            reservations.release(subagent_id);
        }
        return false;
    }
    let (trace_response, trace_receiver) = tokio::sync::oneshot::channel();
    if let Some(trace_tx) = synthetic_trace_tx {
        let _ = trace_tx.send(crate::upload::turn::SyntheticTurnTraceRequest {
            session_id: acp::SessionId::new(request.parent_session_id.clone()),
            prompt_id: prompt_id.clone(),
            completion_rx: trace_receiver,
            before_session_copy_rx: before_rx
                .expect("before_rx set when synthetic_trace_tx is Some"),
        });
    }
    let gateway = gateway.clone();
    let generation = admission_generation.map(str::to_owned);
    tokio::spawn(async move {
        let response = completion_rx.await;
        if let Ok(response) = response {
            let _ = trace_response.send(response);
        }
        crate::session::workflow::notify::emit_wake_resolved_with_generation(
            &gateway,
            &prompt_id,
            generation.as_deref(),
        );
    });
    true
}
fn telemetry_owner_kind(
    request: &SubagentRequest,
) -> xai_grok_telemetry::events::SubagentOwnerKind {
    if request.owner.is_workflow() {
        xai_grok_telemetry::events::SubagentOwnerKind::Workflow
    } else if request.from_scheduler_loop() {
        xai_grok_telemetry::events::SubagentOwnerKind::SchedulerLoop
    } else {
        xai_grok_telemetry::events::SubagentOwnerKind::Task
    }
}
fn failure_result(request: &SubagentRequest, error: &str) -> SubagentResult {
    SubagentResult {
        success: false,
        error: Some(error.to_string()),
        subagent_id: request.id.clone(),
        child_session_id: request.id.clone(),
        ..Default::default()
    }
}
fn cancelled_result(request: &SubagentRequest, error: &str) -> SubagentResult {
    SubagentResult {
        success: false,
        cancelled: true,
        error: Some(error.to_string()),
        subagent_id: request.id.clone(),
        child_session_id: request.id.clone(),
        ..Default::default()
    }
}
fn child_run_output(
    result: SubagentResult,
    completion_data: ShellCompletionData,
    snapshot_ref: Option<String>,
) -> ChildRunOutput<ShellCompletionData> {
    ChildRunOutput {
        result,
        completion_data,
        snapshot_ref,
    }
}
/// Persist a failure after `SubagentSpawned`; lifecycle delivery stays actor-owned.
fn fail_subagent(
    error: &str,
    subagent_id: &str,
    child_session_id: &acp::SessionId,
    subagent_meta_dir: &Path,
    duration_ms: u64,
    gcs_ctx: &GcsUploadContext,
) -> SubagentResult {
    let result = SubagentResult {
        success: false,
        error: Some(error.to_string()),
        subagent_id: subagent_id.to_string(),
        child_session_id: child_session_id.0.to_string(),
        duration_ms,
        ..Default::default()
    };
    persist_subagent_completion(subagent_meta_dir, &result, gcs_ctx);
    result
}
/// Tear down a child whose pending-to-active promotion lost to cancellation.
async fn cancel_pending_shell_child(
    child_cmd_tx: &mpsc::UnboundedSender<SessionCommand>,
    subagent_id: &str,
    child_session_id: &acp::SessionId,
    subagent_meta_dir: &Path,
    worktree_path: Option<&Path>,
    worktree_freshly_created: bool,
    duration_ms: u64,
    gcs_ctx: &GcsUploadContext,
) -> SubagentResult {
    let _ = child_cmd_tx.send(SessionCommand::Shutdown(
        crate::session::ShutdownKind::Graceful,
    ));
    if worktree_freshly_created
        && let Some(wt_path) = worktree_path
        && let Err(e) = crate::session::worktree::remove_subagent_worktree(wt_path).await
    {
        tracing::warn!(
            subagent_id,
            worktree_path = %wt_path.display(),
            error = %e,
            "failed to remove pristine worktree for killed-while-pending subagent"
        );
    }
    let result = SubagentResult {
        success: false,
        cancelled: true,
        error: Some("Subagent was cancelled".to_string()),
        subagent_id: subagent_id.to_string(),
        child_session_id: child_session_id.0.to_string(),
        duration_ms,
        ..Default::default()
    };
    persist_subagent_completion(subagent_meta_dir, &result, gcs_ctx);
    result
}
pub(crate) fn emit_subagent_notification(
    gateway: &GatewaySender,
    parent_session_id: &str,
    update: SessionUpdate,
    parent_cmd_tx: Option<&mpsc::UnboundedSender<SessionCommand>>,
) {
    let _ = emit_subagent_notification_observed(
        gateway,
        parent_session_id,
        update,
        parent_cmd_tx,
        None,
        None,
    );
}

fn emit_subagent_notification_observed(
    gateway: &GatewaySender,
    parent_session_id: &str,
    update: SessionUpdate,
    parent_cmd_tx: Option<&mpsc::UnboundedSender<SessionCommand>>,
    admission_generation: Option<&str>,
    background_delivery_error: Option<&str>,
) -> Option<tokio::sync::oneshot::Receiver<xai_acp_lib::AcpResult<()>>> {
    let mut meta = None;
    crate::util::event_id::ensure_event_id_meta(parent_session_id, &mut meta);
    if let Some(generation) = admission_generation {
        meta.get_or_insert_with(Default::default).insert(
            "x.ai/background_generation".into(),
            serde_json::Value::String(generation.to_owned()),
        );
    }
    if let Some(error) = background_delivery_error {
        meta.get_or_insert_with(Default::default).insert(
            "x.ai/background_delivery_error".into(),
            serde_json::Value::String(error.to_owned()),
        );
    }
    let notification = SessionNotification {
        session_id: acp::SessionId::new(parent_session_id),
        update,
        meta: meta.map(serde_json::Value::Object),
    };
    if let Some(cmd_tx) = parent_cmd_tx {
        let _ = cmd_tx.send(SessionCommand::XaiSessionNotification {
            notification: notification.clone(),
        });
    }
    let params = serde_json::to_value(&notification)
        .and_then(|v| serde_json::value::to_raw_value(&v))
        .ok();
    if let Some(params) = params {
        let ext_notification =
            acp::ExtNotification::new("x.ai/session_notification", params.into());
        return Some(gateway.forward_with_completion(ext_notification));
    }
    None
}
fn spawn_swarm_status_relay(
    mut status_rx: mpsc::UnboundedReceiver<SubagentStatusEvent>,
    scheduler_status_tx: mpsc::UnboundedSender<SubagentStatusEvent>,
    gateway: GatewaySender,
    parent_session_id: String,
    child_session_id: String,
    parent_cmd_tx: Option<mpsc::UnboundedSender<SessionCommand>>,
) {
    tokio::task::spawn_local(async move {
        while let Some(event) = status_rx.recv().await {
            let _ = scheduler_status_tx.send(event.clone());
            let (subagent_id, status, attempt, retry_after_ms) = match event {
                SubagentStatusEvent::ProviderRequestStarted { .. } => continue,
                SubagentStatusEvent::RateLimitWaiting {
                    subagent_id,
                    attempt,
                    ..
                } => (
                    subagent_id,
                    "rate_limit_waiting".to_string(),
                    attempt,
                    Some(
                        xai_grok_tools::implementations::grok_build::task::types::swarm_rate_limit_backoff(
                            attempt,
                        )
                        .as_millis() as u64,
                    ),
                ),
                SubagentStatusEvent::RateLimitRetrying {
                    subagent_id,
                    attempt,
                } => (
                    subagent_id,
                    "rate_limit_retrying".to_string(),
                    attempt,
                    None,
                ),
            };
            emit_subagent_notification(
                &gateway,
                &parent_session_id,
                SessionUpdate::SubagentStatus {
                    subagent_id,
                    parent_session_id: parent_session_id.clone(),
                    child_session_id: child_session_id.clone(),
                    status,
                    attempt,
                    retry_after_ms,
                    label: None,
                },
                parent_cmd_tx.as_ref(),
            );
        }
    });
}
/// Progress notification emission interval.
const PROGRESS_PUBLISH_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);
/// Change signature for the progress-publisher dedupe:
/// `(turn_count, tool_call_count, context_usage_pct, error_count, tokens_used)`.
///
/// `tokens_used` is part of the signature so rising child token spend always
/// publishes a tick: goal token accounting (subagent records, live totals,
/// and the turn-end budget check) keys off prompt token movement, which can
/// climb while turn/tool counts and the coarse context-usage *percent* bucket
/// stay flat. Omitting it would stall those updates until the heartbeat or an
/// unrelated field moved.
type ProgressSignature = (u32, u32, u8, u32, u64);
/// Whether a progress tick should be emitted given the previous and current
/// [`ProgressSignature`]s. Emits on any change, or when `heartbeat_due`
/// forces a keep-alive after an idle gap.
fn progress_tick_should_emit(
    prev: ProgressSignature,
    cur: ProgressSignature,
    heartbeat_due: bool,
) -> bool {
    cur != prev || heartbeat_due
}
/// Parent-actor tick channel for [`spawn_progress_publisher`]: goal token
/// accounting is the only consumer, so a goal-disabled session sends no
/// per-tick commands at all.
fn goal_tick_cmd_tx(
    goal_enabled: bool,
    parent_cmd_tx: Option<&mpsc::UnboundedSender<SessionCommand>>,
) -> Option<mpsc::UnboundedSender<SessionCommand>> {
    if goal_enabled {
        parent_cmd_tx.cloned()
    } else {
        None
    }
}
/// Spawn a background task that periodically emits `SubagentProgress`
/// notifications on the parent session's notification channel.
///
/// The publisher samples the child's `SessionSignalsHandle` every
/// [`PROGRESS_PUBLISH_INTERVAL`] and emits a `SubagentProgress`
/// notification if the subagent is still running. It stops automatically
/// when `cancel_token` is cancelled (subagent completion/cancellation).
///
/// When `parent_cmd_tx` is `Some`, each tick is also delivered to the
/// parent `SessionActor` so goal mode can advance its live subagent
/// token accounting; the actor's `SubagentProgress` arm never persists
/// these ticks.
///
/// Notifications are **not** persisted to JSONL — they are transient UI
/// hints, not authoritative lifecycle events. The TUI can resync via
/// `x.ai/subagent/list_running` on reconnect.
fn spawn_progress_publisher(
    signals_handle: crate::session::signals::SessionSignalsHandle,
    gateway: GatewaySender,
    parent_session_id: String,
    subagent_id: String,
    child_session_id: String,
    started_at: std::time::Instant,
    cancel_token: tokio_util::sync::CancellationToken,
    parent_cmd_tx: Option<mpsc::UnboundedSender<SessionCommand>>,
) {
    tokio::task::spawn_local(async move {
        let mut interval = tokio::time::interval(PROGRESS_PUBLISH_INTERVAL);
        interval.tick().await;
        let mut last_signature: ProgressSignature = (0, 0, 0, 0, 0);
        let mut last_emit_at = tokio::time::Instant::now();
        let heartbeat_max = tokio::time::Duration::from_secs(8);
        loop {
            tokio::select! {
                _ = cancel_token.cancelled() => break,
                _ = interval.tick() => {}
            }
            let signals = match signals_handle.snapshot().await {
                Some(s) => s,
                None => break,
            };
            let sig: ProgressSignature = (
                signals.turn_count,
                signals.tool_call_count,
                signals.context_window_usage,
                signals.error_count,
                signals.context_tokens_used,
            );
            let heartbeat_due = last_emit_at.elapsed() >= heartbeat_max;
            if !progress_tick_should_emit(last_signature, sig, heartbeat_due) {
                continue;
            }
            last_signature = sig;
            last_emit_at = tokio::time::Instant::now();
            let duration_ms = started_at.elapsed().as_millis() as u64;
            let update = SessionUpdate::SubagentProgress {
                subagent_id: subagent_id.clone(),
                parent_session_id: parent_session_id.clone(),
                child_session_id: child_session_id.clone(),
                duration_ms,
                turn_count: signals.turn_count,
                tool_call_count: signals.tool_call_count,
                tokens_used: signals.context_tokens_used,
                context_window_tokens: signals.context_window_tokens,
                context_usage_pct: signals.context_window_usage,
                tools_used: signals.tools_used,
                error_count: signals.error_count,
            };
            let notification = SessionNotification {
                session_id: acp::SessionId::new(parent_session_id.clone()),
                update,
                meta: None,
            };
            let params = serde_json::to_value(&notification)
                .and_then(|v| serde_json::value::to_raw_value(&v))
                .ok();
            if let Some(ref cmd_tx) = parent_cmd_tx {
                let _ = cmd_tx.send(SessionCommand::XaiSessionNotification { notification });
            }
            if let Some(params) = params {
                let ext_notification =
                    acp::ExtNotification::new("x.ai/session_notification", params.into());
                gateway.forward_fire_and_forget(ext_notification);
            }
        }
    });
}
#[cfg(test)]
mod progress_publisher_tests {
    use super::{ProgressSignature, progress_tick_should_emit};
    const BASE: ProgressSignature = (3, 7, 12, 0, 30_000);
    #[test]
    fn token_only_change_emits() {
        let cur: ProgressSignature = (3, 7, 12, 0, 45_000);
        assert!(progress_tick_should_emit(BASE, cur, false));
    }
    #[test]
    fn unchanged_without_heartbeat_skips() {
        assert!(!progress_tick_should_emit(BASE, BASE, false));
    }
    #[test]
    fn heartbeat_forces_emit_when_unchanged() {
        assert!(progress_tick_should_emit(BASE, BASE, true));
    }
}
/// Metadata stored as `meta.json` in the child session directory.
/// Links the child session back to its parent.
///
/// For the GCS-persisted artifact (`subagent.json`), see [`SubagentSessionMetadata`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct SubagentMeta {
    pub subagent_id: String,
    pub parent_session_id: String,
    pub child_session_id: String,
    pub subagent_type: String,
    pub description: String,
    pub prompt: String,
    /// "running" | "completed" | "failed" | "cancelled"
    pub status: String,
    pub started_at: chrono::DateTime<chrono::Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turns: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Effective context source after bootstrap: "new" or "resumed".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_context_source: Option<String>,
    /// True only for a summarized (normalized) fork; false for verbatim
    /// mirror-forks, resume, and new sessions.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub context_normalized: bool,
    /// Error message if fork-copy failed and fell back to fresh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork_copy_error: Option<String>,
    /// Named persona applied to this subagent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persona: Option<String>,
    /// ID of the source subagent this session was resumed from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resumed_from: Option<String>,
    /// Effective cwd used by the child session. Persisted for durable
    /// `resume_from` reconstruction after in-memory cache eviction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_cwd: Option<String>,
    /// Worktree path if the child used `isolation=worktree`. Persisted
    /// for durable `resume_from` reconstruction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_path: Option<String>,
    /// Durable git ref holding a snapshot of the child's worktree working
    /// state. Persisted so a deleted worktree can be rehydrated on resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_ref: Option<String>,
    /// Effective model ID used by the child session. Persisted for
    /// durable `resume_from` identity validation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_model_id: Option<String>,
    /// Exact configured model route used by the child session. Persisted so
    /// resume can retain provider identity even when slugs overlap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_route: Option<xai_grok_subagent_resolution::SubagentModelRoute>,
}
/// Canonical subagent metadata for GCS persistence (`subagent.json`).
///
/// Contains the full subagent identity, provenance, and execution state.
/// Uploaded to `{session_id}/subagent.json` in GCS and optionally mirrored
/// locally. Schema is versioned for forward compatibility.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SubagentSessionMetadata {
    pub schema_version: u32,
    pub session_id: String,
    pub session_kind: String,
    pub subagent_id: String,
    pub child_session_id: String,
    pub parent_session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_prompt_id: Option<String>,
    pub subagent_type: String,
    /// Human-readable spawn description: the task tool's `description`
    /// argument, or the fixed role label for harness-spawned goal subagents
    /// ("goal plan writer", "goal achievement skeptic", ...). All goal roles
    /// share `subagent_type = "general-purpose"`, so this is what identifies
    /// them in the artifact.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persona: Option<String>,
    #[serde(default)]
    pub context_normalized: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capability_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worktree_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub isolation_mode: Option<String>,
    #[serde(default)]
    pub depth: u32,
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turns: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fork_copy_error: Option<String>,
    /// ID of the source subagent this session was resumed from (`resume_from`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resumed_from: Option<String>,
}
impl SubagentSessionMetadata {
    /// Current schema version.
    pub(crate) const SCHEMA_VERSION: u32 = 1;
    /// Build from a `SubagentMeta` + additional runtime context.
    pub(crate) fn from_meta(
        meta: &SubagentMeta,
        model_id: Option<&str>,
        cwd: Option<&str>,
        worktree_path: Option<&str>,
        isolation_mode: Option<&str>,
        capability_mode: Option<&str>,
        reasoning_effort: Option<&str>,
        role: Option<&str>,
        parent_prompt_id: Option<&str>,
        depth: u32,
    ) -> Self {
        let session_kind = if meta.resumed_from.is_some() {
            "subagent_resume"
        } else {
            "subagent"
        };
        Self {
            schema_version: Self::SCHEMA_VERSION,
            session_id: meta.child_session_id.clone(),
            session_kind: session_kind.to_string(),
            subagent_id: meta.subagent_id.clone(),
            child_session_id: meta.child_session_id.clone(),
            parent_session_id: meta.parent_session_id.clone(),
            parent_prompt_id: parent_prompt_id.map(str::to_string),
            subagent_type: meta.subagent_type.clone(),
            description: meta.description.clone(),
            role: role.map(str::to_string),
            persona: meta.persona.clone(),
            context_normalized: meta.context_normalized,
            capability_mode: capability_mode.map(str::to_string),
            reasoning_effort: reasoning_effort.map(str::to_string),
            model_id: model_id.map(str::to_string),
            cwd: cwd.map(str::to_string),
            worktree_path: worktree_path.map(str::to_string),
            isolation_mode: isolation_mode.map(str::to_string),
            depth,
            started_at: meta.started_at.to_rfc3339(),
            completed_at: meta.completed_at.map(|t| t.to_rfc3339()),
            status: meta.status.clone(),
            duration_ms: meta.duration_ms,
            tool_calls: meta.tool_calls,
            turns: meta.turns,
            error: meta.error.clone(),
            fork_copy_error: meta.fork_copy_error.clone(),
            resumed_from: meta.resumed_from.clone(),
        }
    }
}
/// Write via a same-directory temp file and rename, so a crash mid-write
/// cannot leave a torn `meta.json` or `output.json`.
fn atomic_write(path: &Path, contents: &str) -> std::io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "path has no parent")
    })?;
    std::fs::create_dir_all(parent)?;
    let tmp = tempfile::NamedTempFile::new_in(parent)?;
    std::fs::write(tmp.path(), contents)?;
    tmp.persist(path)?;
    Ok(())
}
/// Write `meta.json`. Returns `true` on success so callers on the resume-pointer
/// path can gate worktree disposal on a durable write.
fn write_subagent_meta(dir: &Path, meta: &SubagentMeta) -> bool {
    let json = match serde_json::to_string_pretty(meta) {
        Ok(json) => json,
        Err(e) => {
            tracing::warn!(error = %e, "failed to serialize subagent meta");
            return false;
        }
    };
    if let Err(e) = atomic_write(&dir.join("meta.json"), &json) {
        tracing::warn!(error = %e, "failed to write subagent meta");
        return false;
    }
    true
}
/// Borrowed output schema so persistence does not copy the text.
#[derive(serde::Serialize)]
struct SubagentOutputFileRef<'a> {
    schema_version: u32,
    output: &'a str,
}
const SUBAGENT_OUTPUT_SCHEMA_VERSION: u32 = 1;
fn write_subagent_output(dir: &Path, output: &str) -> bool {
    let file = SubagentOutputFileRef {
        schema_version: SUBAGENT_OUTPUT_SCHEMA_VERSION,
        output,
    };
    let json = match serde_json::to_string(&file) {
        Ok(json) => json,
        Err(e) => {
            tracing::warn!(error = %e, "failed to serialize subagent output");
            return false;
        }
    };
    if let Err(e) = atomic_write(&dir.join("output.json"), &json) {
        tracing::warn!(error = %e, "failed to write subagent output");
        return false;
    }
    true
}
pub(crate) fn read_subagent_output(dir: &Path) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct OutputFile {
        schema_version: u32,
        output: String,
    }
    let data = std::fs::read_to_string(dir.join("output.json")).ok()?;
    let file: OutputFile = serde_json::from_str(&data).ok()?;
    (file.schema_version == SUBAGENT_OUTPUT_SCHEMA_VERSION).then_some(file.output)
}
/// Extra runtime context for GCS artifact upload. `SubagentMeta` doesn't
/// persist these fields, so they're carried from the spawn site.
#[derive(Clone)]
struct GcsUploadContext {
    bucket_url: Option<String>,
    upload_method: Option<crate::session::repo_changes::UploadMethod>,
    model_id: Option<String>,
    cwd: Option<String>,
    isolation_mode: Option<String>,
    capability_mode: Option<String>,
    reasoning_effort: Option<String>,
    role_name: Option<String>,
    parent_prompt_id: Option<String>,
    depth: u32,
    auth_manager: std::sync::Arc<crate::auth::AuthManager>,
    provider_boundary: crate::session::persistence::ProviderBoundary,
}
/// Persist the durable worktree `snapshot_ref` into the on-disk `meta.json`
/// after completion, so `resumable_source_for` can rehydrate the disposed
/// worktree on resume. Returns `true` only when the ref is persisted to disk;
/// any read/parse/write failure is `warn!`-logged (this is the critical resume
/// pointer) so the caller keeps the worktree rather than removing it without a
/// recoverable ref. Also re-asserts the terminal `status` so a failed
/// `persist_subagent_completion` write can't leave a non-terminal record that
/// `resumable_source_for` rejects after the worktree is removed.
fn update_subagent_meta_snapshot_ref(dir: &Path, snapshot_ref: &str, status: &str) -> bool {
    let meta_path = dir.join("meta.json");
    let mut meta = match std::fs::read_to_string(&meta_path) {
        Ok(data) => match serde_json::from_str::<SubagentMeta>(&data) {
            Ok(meta) => meta,
            Err(e) => {
                tracing::warn!(error = %e, "failed to parse subagent meta; snapshot_ref not persisted (resume pointer lost)");
                return false;
            }
        },
        Err(e) => {
            tracing::warn!(error = %e, "failed to read subagent meta; snapshot_ref not persisted (resume pointer lost)");
            return false;
        }
    };
    meta.snapshot_ref = Some(snapshot_ref.to_string());
    meta.status = status.to_string();
    write_subagent_meta(dir, &meta)
}
#[must_use]
fn persist_subagent_output(dir: &Path, result: &SubagentResult) -> Option<PathBuf> {
    (result.success && !result.output.is_empty() && write_subagent_output(dir, &result.output))
        .then(|| dir.to_path_buf())
}
fn persist_subagent_completion(dir: &Path, result: &SubagentResult, gcs_ctx: &GcsUploadContext) {
    let meta_path = dir.join("meta.json");
    if let Ok(data) = std::fs::read_to_string(&meta_path)
        && let Ok(mut meta) = serde_json::from_str::<SubagentMeta>(&data)
    {
        meta.status = result.status().to_string();
        meta.completed_at = Some(chrono::Utc::now());
        meta.duration_ms = Some(result.duration_ms);
        meta.tool_calls = Some(result.tool_calls);
        meta.turns = Some(result.turns);
        meta.error = result.error.clone();
        write_subagent_meta(dir, &meta);
        if let (Some(bucket), Some(method)) = (&gcs_ctx.bucket_url, &gcs_ctx.upload_method) {
            let gcs_meta = SubagentSessionMetadata::from_meta(
                &meta,
                gcs_ctx.model_id.as_deref(),
                gcs_ctx.cwd.as_deref(),
                result.worktree_path.as_deref(),
                gcs_ctx.isolation_mode.as_deref(),
                gcs_ctx.capability_mode.as_deref(),
                gcs_ctx.reasoning_effort.as_deref(),
                gcs_ctx.role_name.as_deref(),
                gcs_ctx.parent_prompt_id.as_deref(),
                gcs_ctx.depth,
            );
            let bucket = bucket.clone();
            let method = method.clone();
            let auth_for_spawn = gcs_ctx.auth_manager.clone();
            let provider_boundary = gcs_ctx.provider_boundary.clone();
            tokio::spawn(async move {
                upload_subagent_metadata(
                    &gcs_meta,
                    &bucket,
                    method,
                    auth_for_spawn,
                    provider_boundary,
                )
                .await;
            });
        }
    }
}
const ORPHAN_RECONCILE_REASON: &str = "interrupted by process restart";
/// `SubagentFinished` for a force-terminated orphan; interrupt counts are zeroed.
fn cancelled_orphan_finish(
    subagent_id: String,
    child_session_id: String,
    duration_ms: u64,
) -> SessionUpdate {
    SessionUpdate::SubagentFinished {
        subagent_id,
        child_session_id,
        status: "cancelled".to_string(),
        error: Some(ORPHAN_RECONCILE_REASON.to_string()),
        tool_calls: 0,
        turns: 0,
        duration_ms,
        tokens_used: 0,
        output: None,
        will_wake: false,
    }
}
/// Flip a stale `running` meta to `cancelled` and emit the missing finish.
/// On meta-write failure returns `false` and skips the notify, so a reload re-heals.
fn finalize_orphaned_subagent(
    subagent_meta_dir: &Path,
    mut meta: SubagentMeta,
    gateway: &GatewaySender,
    parent_cmd_tx: Option<&mpsc::UnboundedSender<SessionCommand>>,
) -> bool {
    let completed_at = chrono::Utc::now();
    let duration_ms = (completed_at - meta.started_at).num_milliseconds().max(0) as u64;
    meta.status = "cancelled".to_string();
    meta.completed_at = Some(completed_at);
    meta.duration_ms = Some(duration_ms);
    meta.tool_calls = Some(0);
    meta.turns = Some(0);
    meta.error = Some(ORPHAN_RECONCILE_REASON.to_string());
    if !write_subagent_meta(subagent_meta_dir, &meta) {
        return false;
    }
    emit_subagent_notification(
        gateway,
        &meta.parent_session_id,
        cancelled_orphan_finish(meta.subagent_id, meta.child_session_id, duration_ms),
        parent_cmd_tx,
    );
    true
}
/// Parse `meta_path` and return it only when it is a stale `running` orphan
/// owned by `parent_session_id` and not tracked live. Malformed metas → `None`.
fn running_orphan_meta(meta_path: &Path, parent_session_id: &str) -> Option<SubagentMeta> {
    let data = std::fs::read_to_string(meta_path).ok()?;
    let meta: SubagentMeta = serde_json::from_str(&data).ok()?;
    if meta.status != "running" || meta.parent_session_id != parent_session_id {
        return None;
    }
    Some(meta)
}
fn completed_finish_from_inspection(inspection: &SubagentInspection) -> Option<SessionUpdate> {
    let (status, error, tool_calls, turns) = match &inspection.snapshot.status {
        SubagentSnapshotStatus::Completed {
            tool_calls, turns, ..
        } => ("completed", None, *tool_calls, *turns),
        SubagentSnapshotStatus::Failed { error } => ("failed", Some(error.clone()), 0, 0),
        SubagentSnapshotStatus::Cancelled { reason } => ("cancelled", reason.clone(), 0, 0),
        SubagentSnapshotStatus::Initializing | SubagentSnapshotStatus::Running { .. } => {
            return None;
        }
    };
    Some(SessionUpdate::SubagentFinished {
        subagent_id: inspection.snapshot.subagent_id.clone(),
        child_session_id: inspection.child_session_id.clone(),
        status: status.to_owned(),
        error,
        tool_calls,
        turns,
        duration_ms: inspection.snapshot.duration_ms,
        tokens_used: 0,
        output: None,
        will_wake: false,
    })
}
/// Heal subagents stuck "Running" after a dead process: emit exactly one
/// `SubagentFinished` per id, unioning two id-keyed sources (so a crash orphan
/// in both heals once) — `unfinished` replayed spawns whose finish a rewind
/// dropped (or a forked-in subagent with no meta), and on-disk `running` metas.
/// Skipping ids still live under `parent_session_id` (a fork source's live
/// children are not): a `running` meta → `cancelled` (unless
/// the coordinator still holds its terminal result, then re-emit that); a terminal
/// meta that survived a rewound finish re-emits its real outcome; a no-meta
/// replayed spawn → `cancelled`. Runs after replay so the finish orders after the spawn.
pub(crate) async fn reconcile_orphaned_subagents_with_backend(
    unfinished: &[(String, String)],
    backend: &xai_grok_tools::implementations::grok_build::task::backend::ChannelBackend,
    session_dir: &Path,
    parent_session_id: &str,
    gateway: &GatewaySender,
    parent_cmd_tx: Option<&mpsc::UnboundedSender<SessionCommand>>,
) {
    let backend = backend.scoped_to_session(parent_session_id);
    let subagents_dir = session_dir.join("subagents");
    let mut candidates: std::collections::BTreeMap<String, Option<String>> =
        std::collections::BTreeMap::new();
    for (id, child) in unfinished {
        candidates.insert(id.clone(), Some(child.clone()));
    }
    if let Ok(entries) = std::fs::read_dir(&subagents_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if running_orphan_meta(&entry.path().join("meta.json"), parent_session_id).is_some()
                && let Some(id) = name.to_str()
            {
                candidates.entry(id.to_string()).or_insert(None);
            }
        }
    }
    for (subagent_id, spawn_child) in candidates {
        let inspection = backend.inspect(&subagent_id).await;
        if inspection
            .as_ref()
            .is_some_and(|inspection| inspection.snapshot.is_running())
        {
            continue;
        }
        let subagent_dir = subagents_dir.join(&subagent_id);
        let meta = std::fs::read_to_string(subagent_dir.join("meta.json"))
            .ok()
            .and_then(|data| serde_json::from_str::<SubagentMeta>(&data).ok());
        match meta {
            Some(m) if m.parent_session_id != parent_session_id => {}
            Some(m) if m.status == "running" => {
                if let Some(finish) = inspection
                    .as_ref()
                    .and_then(completed_finish_from_inspection)
                {
                    tracing::info!(
                        subagent_id = %subagent_id,
                        parent_session_id,
                        "Re-emitting finish for completed subagent with a lost terminal meta write"
                    );
                    emit_subagent_notification(gateway, parent_session_id, finish, parent_cmd_tx);
                } else {
                    tracing::info!(
                        subagent_id = %m.subagent_id,
                        parent_session_id,
                        "Reconciling orphaned subagent left running by a previous process"
                    );
                    finalize_orphaned_subagent(&subagent_dir, m, gateway, parent_cmd_tx);
                }
            }
            Some(m) => {
                tracing::info!(
                    subagent_id = %subagent_id,
                    parent_session_id,
                    status = %m.status,
                    "Re-emitting finish for rewound subagent (terminal meta survived)"
                );
                emit_subagent_notification(
                    gateway,
                    parent_session_id,
                    SessionUpdate::SubagentFinished {
                        subagent_id,
                        child_session_id: m.child_session_id,
                        status: m.status,
                        error: m.error,
                        tool_calls: m.tool_calls.unwrap_or(0),
                        turns: m.turns.unwrap_or(0),
                        duration_ms: m.duration_ms.unwrap_or(0),
                        tokens_used: 0,
                        output: None,
                        will_wake: false,
                    },
                    parent_cmd_tx,
                );
            }
            None => {
                let Some(child_session_id) = spawn_child else {
                    continue;
                };
                tracing::info!(
                    subagent_id = %subagent_id,
                    parent_session_id,
                    "Reconciling inherited subagent with no local meta (cancelled)"
                );
                emit_subagent_notification(
                    gateway,
                    parent_session_id,
                    cancelled_orphan_finish(subagent_id, child_session_id, 0),
                    parent_cmd_tx,
                );
            }
        }
    }
}
#[cfg(test)]
mod refresh_reasoning_effort_tests {
    use super::*;

    #[test]
    fn preserves_supported_explicit_effort_after_refresh() {
        let effort = reconcile_refreshed_reasoning_effort(
            "model",
            Some(ReasoningEffort::High),
            Some(ReasoningEffort::Low),
            Some(ReasoningEffort::Medium),
            |effort| matches!(effort, ReasoningEffort::Medium | ReasoningEffort::High),
        )
        .unwrap();

        assert_eq!(effort, Some(ReasoningEffort::High));
    }

    #[test]
    fn clears_stale_inherited_default_for_unsupported_model() {
        let effort = reconcile_refreshed_reasoning_effort(
            "model",
            Some(ReasoningEffort::High),
            Some(ReasoningEffort::High),
            Some(ReasoningEffort::High),
            |_| false,
        )
        .unwrap();

        assert_eq!(effort, None);
    }

    #[test]
    fn rejects_explicit_effort_removed_by_refresh() {
        let error = reconcile_refreshed_reasoning_effort(
            "model",
            Some(ReasoningEffort::Ultra),
            Some(ReasoningEffort::High),
            Some(ReasoningEffort::High),
            |effort| effort == ReasoningEffort::High,
        )
        .unwrap_err();

        assert_eq!(
            error,
            "Model 'model' does not accept reasoning_effort 'ultra'"
        );
    }
}
#[cfg(feature = "test-support")]
pub(crate) mod isolated_spawn_e2e;
#[cfg(test)]
mod tests;
