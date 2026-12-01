//! `AgentRebuildSpec` — the canonical recipe for constructing an
//! [`xai_grok_agent::Agent`] for a given session.
//!
//! INVARIANT: This is the **only** place in the shell crate that calls
//! [`xai_grok_agent::AgentBuilder::new`]. Both initial session spawn
//! ([`crate::session::acp_session::spawn_session_actor`]) and zero-turn
//! harness rebuild
//! ([`crate::session::acp_session::SessionActor::handle_rebuild_agent_for_definition`])
//! go through [`AgentRebuildSpec::build_agent`].
//!
//! ## Why this exists
//!
//! [`xai_grok_agent::Agent`] owns an [`xai_grok_tools::bridge::ToolBridge`]
//! that carries session-scoped channels (notification handle, terminal/fs
//! backends, subagent senders, scheduler set, plugin registry, attribution
//! callback). The Agent is therefore session-bound — it cannot be shared
//! across sessions and cannot be re-rendered from outside its session
//! context. To rebuild it (e.g. when the user picks a model with a
//! different `agent_type` before sending any user message), we need to
//! retain every input that the original `AgentBuilder` chain consumed.
//! `AgentRebuildSpec` is exactly that retained bag of inputs.
//!
//! ## WHEN ADDING A NEW [`xai_grok_agent::AgentBuilder`]`::with_*` KNOB
//!
//! 1. Add the corresponding field to [`AgentRebuildSpec`].
//! 2. Pass it through in [`AgentRebuildSpec::build_agent`]. The destructure
//!    pattern at the top of `build_agent` forces every field to be used —
//!    drift is a compile error (`#[deny(unused_variables)]`).
//! 3. Populate the field at the call site in `spawn_session_actor`.
//!
//! ## Why some fields are channel senders
//!
//! Several `ToolBridge` resources (e.g. `UserQuestionSender`, `SubagentBackendResource`) are backed by the `tx` halves of channels.
//! The `rx` halves are owned by long-lived coordinator tasks spawned in `spawn_session_actor`.
//! The subagent channels are wrapped in a `ChannelBackend` behind `SubagentBackendResource`.
//! On rebuild, we must reuse the **same** senders so the existing coordinator keeps receiving requests.
//! A fresh channel would orphan the running coordinator.
use crate::agent::models::task_model_policy::{
    LatchedTaskModelSelection, TaskModelPolicyInputs, TaskModelSelection,
    latch_task_model_presentation, presentation_applied_event, rejection_sink,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc::UnboundedSender;
use xai_grok_agent::config::AgentDefinition;
use xai_grok_agent::error::AgentBuildError;
use xai_grok_agent::prompt::context::PromptAudience;
use xai_grok_agent::prompt::skills::SkillsConfig;
use xai_grok_agent::{Agent, AgentBuilder, CompactionPolicy, ReminderPolicy};
use xai_grok_tools::computer::types::{AsyncFileSystem, TerminalBackend};
use xai_grok_tools::implementations::grok_build::ask_user_question::types::UserQuestionRequest;
use xai_grok_tools::implementations::grok_build::deploy_app::AppBuilderDeployerConfig;
use xai_grok_tools::implementations::grok_build::image_gen::ImageGenConfig;
use xai_grok_tools::implementations::grok_build::monitor::types::MonitorEventBuffer;
use xai_grok_tools::implementations::grok_build::task::types::{SubagentEvent, TaskModelValidator};
use xai_grok_tools::implementations::grok_build::video_gen::VideoGenConfig;
use xai_grok_tools::implementations::grok_build::web_fetch::WebFetchConfig;
use xai_grok_tools::implementations::lsp::LspBackend;
use xai_grok_tools::implementations::web_search::WebSearchConfig;
use xai_grok_tools::notification::ToolNotificationHandle;
use xai_grok_tools::types::SharedApiKeyProvider;
use xai_grok_tools::types::compat::CompatConfig;
use xai_grok_tools::types::memory_backend::MemoryBackend;
/// Shell-resolved per-tool `ToolConfig.params` JSON maps, bundled into one
/// named struct so the spawn telescopes carry a single argument instead of
/// adjacent identically-typed positionals that a caller could transpose.
#[derive(Debug, Clone, Default)]
pub(crate) struct ResolvedToolParamsJson {
    /// `[toolset.bash]` overrides for the bash tool(s).
    pub bash: Option<serde_json::Map<String, serde_json::Value>>,
    /// `[toolset.ask_user_question]` timeout policy for the ask tool.
    pub ask_user_question: Option<serde_json::Map<String, serde_json::Value>>,
}

#[derive(Clone)]
pub struct ResolvedWebSearchState {
    /// The client `web_search` backend registered for the session's CURRENT
    /// provider. Re-resolved via [`Self::resolve_active`] at the seams where
    /// the provider is known: session spawn, model switch, toolset reload.
    pub config: WebSearchConfig,
    /// Candidate backends plus the persisted per-provider source selection,
    /// so a provider change can re-resolve locally.
    pub candidates: crate::tools::config::WebSearchCandidates,
    /// True only when the current route can register `web__run`.
    pub standalone_active: bool,
    current_provider: xai_grok_sampling_types::ModelProvider,
    supports_backend_search: bool,
}

impl ResolvedWebSearchState {
    /// Provisional candidates that each session re-resolves for its own
    /// provider via [`Self::resolve_active`].
    pub(crate) fn pending(candidates: crate::tools::config::WebSearchCandidates) -> Self {
        Self {
            config: WebSearchConfig::Disabled,
            candidates,
            standalone_active: false,
            current_provider: xai_grok_sampling_types::ModelProvider::default(),
            supports_backend_search: false,
        }
    }

    /// State whose active config is resolved for `provider`.
    pub(crate) fn resolved_for(
        candidates: crate::tools::config::WebSearchCandidates,
        sampling_config: &xai_grok_sampler::SamplerConfig,
    ) -> Self {
        let config = candidates.resolved_config_for_model(
            sampling_config.provider,
            sampling_config.supports_backend_search,
        );
        let standalone_active = standalone_web_search_active(&candidates, sampling_config);
        Self {
            config,
            candidates,
            standalone_active,
            current_provider: sampling_config.provider,
            supports_backend_search: sampling_config.supports_backend_search,
        }
    }

    /// Re-resolve the active config for `provider` in place.
    pub(crate) fn resolve_active(&mut self, sampling_config: &xai_grok_sampler::SamplerConfig) {
        self.current_provider = sampling_config.provider;
        self.supports_backend_search = sampling_config.supports_backend_search;
        self.config = self.candidates.resolved_config_for_model(
            sampling_config.provider,
            sampling_config.supports_backend_search,
        );
        self.standalone_active = standalone_web_search_active(&self.candidates, sampling_config);
    }

    fn native_capability_for(&self, provider: xai_grok_sampling_types::ModelProvider) -> bool {
        if provider == self.current_provider {
            self.supports_backend_search
        } else {
            true
        }
    }

    /// Whether the client `web_search` tool is model-visible for `provider`.
    /// Resolved from the candidates so a mid-transition stale `config` can
    /// never leak a backend across a provider boundary.
    pub(crate) fn allowed_for_provider(
        &self,
        provider: xai_grok_sampling_types::ModelProvider,
    ) -> bool {
        !matches!(
            self.candidates
                .resolved_config_for_model(provider, self.native_capability_for(provider)),
            WebSearchConfig::Disabled
        )
    }

    /// Whether local or standalone search replaces the provider's native
    /// hosted declaration after the selected alternative actually resolves.
    pub(crate) fn native_hosted_web_search_suppressed(
        &self,
        provider: xai_grok_sampling_types::ModelProvider,
    ) -> bool {
        self.standalone_active
            || self
                .candidates
                .native_hosted_web_search_suppressed_for_model(
                    provider,
                    self.native_capability_for(provider),
                )
    }
}

/// A capability granted by one resolved search route. Each model switch or
/// search-source change replaces that route, even when model slugs are equal.
#[derive(Clone)]
pub(crate) struct LiteratureSearchRoute {
    active: std::sync::Weak<arc_swap::ArcSwap<ResolvedWebSearchState>>,
    selected: std::sync::Weak<ResolvedWebSearchState>,
}

impl LiteratureSearchRoute {
    pub(crate) fn is_current(&self) -> bool {
        self.active
            .upgrade()
            .is_some_and(|active| self.selected.ptr_eq(&Arc::downgrade(&active.load())))
    }
}

fn standalone_web_search_active(
    candidates: &crate::tools::config::WebSearchCandidates,
    config: &xai_grok_sampler::SamplerConfig,
) -> bool {
    candidates.enabled
        && config.provider == xai_grok_sampling_types::ModelProvider::Codex
        && config.api_backend == xai_grok_sampling_types::ApiBackend::Responses
        && config.supports_standalone_web_search
        && candidates.effective_source_for_model(
            crate::tools::config::WebSearchSourceTarget::Codex,
            config.supports_backend_search,
        ) == crate::tools::config::WebSearchSource::Native
}
/// The live memory-v2 file-access policy shared by spawn, the `/memory` toggle, and rebuilds.
/// The lock never escapes: readers get a clone, writers replace the value.
pub(crate) struct MemoryV2AccessSlot(
    parking_lot::Mutex<Option<xai_grok_tools::types::memory_v2::MemoryV2AccessResource>>,
);
impl MemoryV2AccessSlot {
    pub(crate) fn new(
        access: Option<xai_grok_tools::types::memory_v2::MemoryV2AccessResource>,
    ) -> Self {
        Self(parking_lot::Mutex::new(access))
    }
    pub(crate) fn get(&self) -> Option<xai_grok_tools::types::memory_v2::MemoryV2AccessResource> {
        self.0.lock().clone()
    }
    pub(crate) fn set(
        &self,
        access: Option<xai_grok_tools::types::memory_v2::MemoryV2AccessResource>,
    ) {
        *self.0.lock() = access;
    }
}
/// Cached recipe for building a session-scoped [`Agent`].
///
/// See module docs for the invariant: this is the only construction
/// site for `Agent` in the shell crate. Cloning is intentionally not
/// derived — the spec lives behind an [`Arc`] and is shared by clone of
/// that `Arc`.
pub(crate) struct AgentRebuildSpec {
    pub context_management:
        Option<xai_grok_tools::implementations::codex::context_management::ContextManagementStore>,
    pub working_directory: PathBuf,
    pub terminal_backend: Arc<dyn TerminalBackend>,
    /// The same workspace launch policy used by the terminal, retained for
    /// static shell tools across agent rebuilds.
    pub sandbox_launch: Option<Arc<dyn xai_grok_tools::sandbox_launch::SandboxLaunch>>,
    pub fs_backend: Arc<dyn AsyncFileSystem>,
    pub tools_notification_handle: ToolNotificationHandle,
    pub bridge_state_path: PathBuf,
    pub session_env: Arc<HashMap<String, String>>,
    pub models_manager: crate::agent::models::ModelsManager,
    pub task_model_policy: TaskModelPolicyInputs,
    pub task_model_selection: LatchedTaskModelSelection,
    pub compaction_policy: CompactionPolicy,
    pub reminder_policy: ReminderPolicy,
    /// Restart-scoped Settings preference. The active model's provider,
    /// backend, and metadata are applied by the spawn/model-switch paths.
    pub tool_mode_preference: Option<crate::agent::config::ToolModePreference>,
    /// Session-owned embedded runtime. It lives on the rebuild spec so Agent
    /// harness rebuilds and model switches cannot discard persistent JS state.
    pub code_mode_runtime: Arc<crate::session::code_mode::CodeModeRuntimeSlot>,
    pub memory_enabled: bool,
    pub memory_global_path: Option<String>,
    pub memory_workspace_path: Option<String>,
    pub memory_backend: Option<Arc<dyn MemoryBackend>>,
    /// Live v2 file-access policy. `None` while v2 memory is off; the `/memory` toggle
    /// replaces it so a later zero-turn rebuild renders the same prompt as a fresh spawn.
    pub memory_v2_access: MemoryV2AccessSlot,
    pub memory_v2_exposed: bool,
    pub web_search: Arc<arc_swap::ArcSwap<ResolvedWebSearchState>>,
    pub active_sampling_config: parking_lot::RwLock<xai_grok_sampler::SamplerConfig>,
    pub chat_state_handle: xai_chat_state::ChatStateHandle,
    /// `[toolset.x_search].enabled` at spawn. The client x_search tool is
    /// registered when this is set AND the xAI candidate resolved (signed
    /// in); per-turn provider filtering keeps it off xAI requests, which use
    /// the hosted declaration instead.
    pub x_search_enabled: bool,
    /// `[toolset.web_search]` domain policy, resolved once at spawn and applied
    /// to both search paths (the hosted `tool_overrides` merge and the
    /// client-side `WebSearchConfig`) so they never diverge.
    pub web_search_domains: Option<xai_grok_sampling_types::WebSearchOptions>,
    pub backend_search: bool,
    pub web_fetch_config: WebFetchConfig,
    pub image_gen_config: ImageGenConfig,
    pub video_gen_config: VideoGenConfig,
    pub media_gen_batch_limits: xai_grok_tools::media_gen_limits::MediaGenBatchLimits,
    pub app_builder_deployer_config: AppBuilderDeployerConfig,
    pub write_file_enabled: bool,
    pub subagents_enabled: bool,
    pub subagent_toggle: HashMap<String, bool>,
    pub background_workflows_enabled: bool,
    pub ask_user_question_enabled: bool,
    pub persona_summaries: Vec<String>,
    pub prompt_audience: PromptAudience,
    pub role_instructions: Option<String>,
    pub persona_instructions: Option<String>,
    pub skills_config: SkillsConfig,
    /// Resolved vendor-compat config (from `Config::compat_resolved`), threaded
    /// into skills / rules / AGENTS.md discovery via the builder.
    pub compat: CompatConfig,
    pub context_window_tokens: u64,
    pub prompt_working_directory: Option<String>,
    pub lsp: Option<Arc<dyn LspBackend>>,
    pub plugin_registry: Option<Arc<xai_grok_agent::plugins::PluginRegistry>>,
    pub api_key_provider: Option<SharedApiKeyProvider>,
    pub attribution_callback: Option<xai_grok_tools::SharedAttributionCallback>,
    pub tool_params_json: ResolvedToolParamsJson,
    pub subagent_event_tx: Option<UnboundedSender<SubagentEvent>>,
    pub subagent_coordinator_sender: Option<
        xai_grok_tools::implementations::grok_build::task::backend::SubagentCoordinatorSender,
    >,
    pub active_agent_messages_enabled: bool,
    pub monitor_event_buffer: Option<MonitorEventBuffer>,
    pub user_question_tx: UnboundedSender<UserQuestionRequest>,
    pub subagent_depth: u32,
    pub subagents_max_depth: u32,
    /// Whether this session exposes a usable nested-agent tool surface.
    pub multi_agent_policy_enabled: bool,
    pub session_id_str: String,
    pub team_scope_id: String,
    /// Machine-local session bus client for the cross-process
    /// session-collaboration tools; `disabled()` when the bus is off.
    pub session_bus_client: crate::session_bus::SessionBusClient,
    pub blocking_wait_depth: Arc<crate::tools::tool_context::BlockingWaitState>,
    pub orchestration_steer:
        xai_grok_tools::implementations::grok_build::task::types::OrchestrationSteerSignal,
    pub swarm_registry: xai_grok_tools::implementations::grok_build::SwarmRegistry,
    pub respect_gitignore: bool,
    pub path_not_found_hints: bool,
    /// Fire side of the scheduler mode. The spawn copies the same resolution
    /// onto [`SessionHandle::scheduler_background_loops`](crate::session::SessionHandle),
    /// which is what clients read — keep the two on one resolve.
    pub scheduler_background_loops: bool,
    pub mcp_state: Arc<tokio::sync::Mutex<crate::session::mcp_servers::McpState>>,
    pub managed_gateway_tool_client:
        Option<xai_grok_tools::types::resources::ManagedGatewayToolClient>,
    pub is_non_interactive: bool,
    pub system_prompt_label: String,
    pub owner_session_id: Option<String>,
    pub parent_scheduler_handle:
        Option<xai_grok_tools::implementations::grok_build::scheduler::types::SchedulerHandle>,
}
impl AgentRebuildSpec {
    pub(crate) fn web_search_state(&self) -> ResolvedWebSearchState {
        (**self.web_search.load()).clone()
    }

    pub(crate) fn replace_web_search_state(
        &self,
        next: impl Into<Arc<ResolvedWebSearchState>>,
    ) -> Arc<ResolvedWebSearchState> {
        self.web_search.swap(next.into())
    }

    pub(crate) fn replace_active_sampling_config(
        &self,
        next: xai_grok_sampler::SamplerConfig,
    ) -> xai_grok_sampler::SamplerConfig {
        std::mem::replace(&mut *self.active_sampling_config.write(), next)
    }

    pub(crate) fn active_sampling_config(&self) -> xai_grok_sampler::SamplerConfig {
        self.active_sampling_config.read().clone()
    }

    /// Build a fresh [`Agent`] from this spec and an [`AgentDefinition`].
    ///
    /// This is the canonical construction path; see module docs for the
    /// invariant. The destructure pattern below is intentional —
    /// `#[deny(unused_variables)]` ensures any newly added spec field is
    /// used here, otherwise compilation fails.
    #[deny(unused_variables)]
    pub(crate) async fn build_agent(
        self: &Arc<Self>,
        definition: AgentDefinition,
    ) -> Result<Agent, AgentBuildError> {
        self.build_agent_inner(definition, None, None).await
    }
    /// Build an agent with optional one-shot overrides for initial spawn.
    ///
    /// `persisted_skill_names`: restored into the `SkillManager` before
    /// `seed()` to prevent duplicate system-reminder injection on resume.
    ///
    /// `preloaded_skills`: parent-discovered skills passed to
    /// `AgentBuilder::with_preloaded_skills()` to bypass filesystem
    /// discovery in subagents.
    ///
    /// Both are consumed once — the rebuild path (`build_agent`) passes
    /// `None` for both so between-turn harness switches get fresh discovery.
    pub(crate) async fn build_agent_with_initial_overrides(
        self: &Arc<Self>,
        definition: AgentDefinition,
        persisted_skill_names: Option<std::collections::HashSet<String>>,
        preloaded_skills: Option<Vec<xai_grok_tools::implementations::skills::types::SkillInfo>>,
    ) -> Result<Agent, AgentBuildError> {
        self.build_agent_inner(definition, persisted_skill_names, preloaded_skills)
            .await
    }
    #[deny(unused_variables)]
    async fn build_agent_inner(
        self: &Arc<Self>,
        definition: AgentDefinition,
        persisted_skill_names: Option<std::collections::HashSet<String>>,
        preloaded_skills: Option<Vec<xai_grok_tools::implementations::skills::types::SkillInfo>>,
    ) -> Result<Agent, AgentBuildError> {
        let Self {
            context_management,
            working_directory,
            terminal_backend,
            sandbox_launch,
            fs_backend,
            tools_notification_handle,
            bridge_state_path,
            session_env,
            models_manager,
            task_model_policy,
            task_model_selection,
            compaction_policy,
            reminder_policy,
            tool_mode_preference,
            code_mode_runtime,
            memory_enabled,
            memory_global_path,
            memory_workspace_path,
            memory_backend,
            memory_v2_access,
            memory_v2_exposed,
            web_search,
            active_sampling_config,
            chat_state_handle,
            x_search_enabled,
            web_search_domains,
            backend_search,
            web_fetch_config,
            image_gen_config,
            video_gen_config,
            media_gen_batch_limits: _,
            app_builder_deployer_config,
            write_file_enabled,
            subagents_enabled,
            subagent_toggle,
            background_workflows_enabled,
            ask_user_question_enabled,
            persona_summaries,
            prompt_audience,
            role_instructions,
            persona_instructions,
            skills_config,
            compat,
            context_window_tokens,
            prompt_working_directory,
            lsp,
            plugin_registry,
            api_key_provider,
            attribution_callback,
            tool_params_json,
            subagent_event_tx,
            subagent_coordinator_sender,
            active_agent_messages_enabled,
            monitor_event_buffer,
            user_question_tx,
            subagent_depth,
            subagents_max_depth,
            multi_agent_policy_enabled: _,
            session_id_str,
            team_scope_id,
            session_bus_client,
            blocking_wait_depth,
            orchestration_steer,
            swarm_registry,
            respect_gitignore,
            path_not_found_hints,
            scheduler_background_loops,
            mcp_state,
            managed_gateway_tool_client,
            is_non_interactive,
            system_prompt_label,
            owner_session_id,
            parent_scheduler_handle,
        } = self.as_ref();
        let _ = mcp_state;
        let _ = code_mode_runtime;
        let web_search_state = web_search.load_full();
        let web_search_config = web_search_state.config.clone();
        #[allow(unused_variables)]
        let is_cursor_template =
            crate::session::is_cursor_system_template(&definition.system_prompt);
        let mut definition = definition;
        if let Some(cfg_opts) = web_search_domains.clone() {
            definition
                .tool_overrides
                .get_or_insert_with(Default::default)
                .web_search = Some(cfg_opts);
        }
        let session_env = {
            let mut env = session_env.as_ref().clone();
            env.insert("GROK_SESSION_ID".to_string(), session_id_str.clone());
            Arc::new(env)
        };
        let mut presentation =
            latch_task_model_presentation(models_manager, task_model_policy).await;
        // These names refer to a separate child transport; they are never
        // added to the parent chat-model catalog.
        if presentation.selection == TaskModelSelection::Selectable
            && let Some(catalog) =
                crate::agent::antigravity_acp::cached_catalog(&crate::util::grok_home::grok_home())
        {
            presentation.model_slugs.extend(catalog.child_model_names());
        }
        let mut builder = AgentBuilder::new(
            working_directory.clone(),
            terminal_backend.clone(),
            tools_notification_handle.clone(),
        )
        .from_definition(definition)
        .with_compaction_policy(compaction_policy.clone())
        .with_reminder_policy(reminder_policy.clone())
        .with_memory_enabled(*memory_enabled)
        .with_memory_paths(memory_global_path.clone(), memory_workspace_path.clone())
        .with_memory_v2_access(memory_v2_access.get(), *memory_v2_exposed)
        .with_is_non_interactive(*is_non_interactive)
        .with_system_prompt_label(system_prompt_label.clone())
        .with_session_env(session_env.clone())
        .with_state_path(bridge_state_path.clone())
        .with_web_search_config(web_search_config)
        .with_x_search_config(if *x_search_enabled {
            web_search_state.candidates.xai.clone()
        } else {
            xai_grok_tools::implementations::web_search::WebSearchConfig::Disabled
        })
        .with_backend_search(*backend_search)
        .with_image_gen_config(image_gen_config.clone())
        .with_video_gen_config(video_gen_config.clone())
        .with_app_builder_deployer_config(app_builder_deployer_config.clone())
        .with_web_fetch_config(web_fetch_config.clone())
        .with_write_file_enabled(*write_file_enabled)
        .with_fs(fs_backend.clone())
        .with_mcp_file_input_preparation()
        .with_subagents_enabled(*subagents_enabled)
        .with_active_agent_messages_enabled(*active_agent_messages_enabled && *subagent_depth == 0)
        .with_subagent_toggle(subagent_toggle.clone())
        .with_background_workflows_enabled(*background_workflows_enabled)
        .with_task_model_slugs(presentation.model_slugs.clone())
        .with_task_model_selection(presentation.selection)
        .with_ask_user_question_enabled(*ask_user_question_enabled)
        .with_async_user_messages_enabled(
            *subagent_depth == 0 && active_sampling_config.read().supports_async_user_messages(),
        )
        .with_context_management(context_management.clone())
        .with_native_agents_enabled({
            let sampling = active_sampling_config.read();
            (*subagents_enabled || *subagent_depth > 0)
                && sampling.provider == xai_grok_sampling_types::ModelProvider::Codex
                && sampling.api_backend == xai_grok_sampling_types::ApiBackend::Responses
                && models_manager.model_supports_codex_multi_agent_v2(&sampling.model)
        })
        .with_persona_summaries(persona_summaries.clone())
        .with_prompt_audience(*prompt_audience)
        .with_role_instructions(role_instructions.clone())
        .with_persona_instructions(persona_instructions.clone())
        .with_skills_config(skills_config.clone())
        .with_compat_config(*compat)
        .with_context_window(*context_window_tokens)
        .with_mcp_max_output_bytes(
            crate::util::config::resolve_max_mcp_output_bytes_for_cwd(working_directory),
        );
        if let Some(owner_session_id) = owner_session_id.clone() {
            builder = builder.with_owner_session_id(owner_session_id);
        }
        if let Some(handle) = parent_scheduler_handle.clone() {
            builder = builder.with_parent_scheduler_handle(handle);
        }
        if let Some(memory_backend) = memory_backend.clone() {
            builder = builder.with_memory_backend(memory_backend);
        }
        if let Some(lsp) = lsp.clone() {
            builder = builder.with_lsp(lsp);
        }
        if let Some(plugin_registry) = plugin_registry.clone() {
            builder = builder.with_plugin_registry(plugin_registry);
        }
        if let Some(api_key_provider) = api_key_provider.clone() {
            builder = builder.with_api_key_provider(api_key_provider);
        }
        if let Some(attribution_callback) = attribution_callback.clone() {
            builder = builder.with_attribution_callback(attribution_callback);
        }
        if web_search_state.standalone_active {
            use xai_grok_tools::implementations::grok_build::web_run::LITERATURE_SEARCH_QUERY;
            let sampling = active_sampling_config.read().clone();
            let literature_search_route =
                (standalone_web_search_active(&web_search_state.candidates, &sampling)
                    && sampling
                        .experimental_supported_tools
                        .iter()
                        .any(|name| name == LITERATURE_SEARCH_QUERY))
                .then(|| LiteratureSearchRoute {
                    active: Arc::downgrade(web_search),
                    selected: Arc::downgrade(&web_search_state),
                });
            let backend =
                crate::tools::standalone_web_search::SamplerStandaloneWebSearchBackend::new(
                    sampling,
                    chat_state_handle.clone(),
                    session_id_str.clone(),
                    literature_search_route,
                )
                .map_err(|error| AgentBuildError::ToolError(error.to_string()))?;
            builder = builder.with_standalone_web_search_backend(backend);
        }
        if let Some(bash_params_json) = tool_params_json.bash.clone() {
            builder = builder.with_bash_params(bash_params_json);
        }
        if let Some(ask_user_question_params_json) = tool_params_json.ask_user_question.clone() {
            builder = builder.with_ask_user_question_params(ask_user_question_params_json);
        }
        if let Some(prompt_working_directory) = prompt_working_directory.clone() {
            builder = builder.with_prompt_working_directory(prompt_working_directory);
        }
        if let Some(names) = persisted_skill_names {
            builder = builder.with_persisted_announced_skill_names(names);
        }
        if let Some(skills) = preloaded_skills {
            builder = builder.with_preloaded_skills(skills);
        }
        let mut agent = builder.build().await?;
        if let Some(launch) = sandbox_launch {
            agent
                .tool_bridge()
                .update_resource(xai_grok_tools::sandbox_launch::SandboxLaunchHook::new(
                    launch.clone(),
                ))
                .await;
        }
        agent.set_tool_mode(
            crate::agent::config::effective_tool_mode(
                xai_grok_sampling_types::ModelProvider::Xai,
                &crate::sampling::ApiBackend::Responses,
                None,
                *tool_mode_preference,
            )
            .expect("xAI Responses with no model requirement is always compatible")
            .mode,
        );
        let model_validator = models_manager.clone();
        agent
            .tool_bridge()
            .update_resource(TaskModelValidator::new(move |requested| {
                if requested.starts_with("antigravity-acp:") {
                    return crate::agent::antigravity_acp::cached_catalog(
                        &crate::util::grok_home::grok_home(),
                    )
                    .and_then(|catalog| catalog.resolve_child_model(requested).map(str::to_owned))
                    .map_or_else(|| Some("Antigravity model is not available in the signed-in account catalog".to_owned()), |_| None);
                }
                model_validator.task_model_error(requested)
            }))
            .await;
        task_model_selection.set(presentation.selection);
        xai_grok_telemetry::session_ctx::log_event(presentation_applied_event(
            &presentation,
            task_model_policy,
            *prompt_audience,
        ));
        agent
            .tool_bridge()
            .update_resource(rejection_sink(session_id_str.clone()))
            .await;
        if let Some(event_tx) = subagent_event_tx.clone() {
            use xai_grok_tools::implementations::grok_build::task::backend::{
                ChannelBackend, SubagentBackendResource,
            };
            use xai_grok_tools::implementations::grok_build::task::types::{
                AgentMailboxIdentity, MaxSubagentDepth, SessionIdResource, SubagentDepthCounter,
                SubagentEventSender,
            };
            let backend = SubagentBackendResource(Arc::new(match subagent_coordinator_sender {
                Some(sender) => {
                    ChannelBackend::for_coordinator_session(sender.clone(), session_id_str.clone())
                }
                None => ChannelBackend::for_session(event_tx.clone(), session_id_str.clone()),
            }));
            agent.tool_bridge().update_resource(backend).await;
            agent
                .tool_bridge()
                .update_resource(SubagentDepthCounter(*subagent_depth))
                .await;
            agent
                .tool_bridge()
                .update_resource(MaxSubagentDepth(*subagents_max_depth))
                .await;
            agent
                .tool_bridge()
                .update_resource(SessionIdResource(session_id_str.clone()))
                .await;
            agent
                .tool_bridge()
                .update_resource(AgentMailboxIdentity {
                    team_scope_id: team_scope_id.clone(),
                    agent_id: session_id_str.clone(),
                })
                .await;
            agent
                .tool_bridge()
                .update_resource(SubagentEventSender(event_tx))
                .await;
            agent
                .tool_bridge()
                .update_resource(crate::tools::tool_context::subagent_foreground_wait(
                    Arc::clone(blocking_wait_depth),
                ))
                .await;
            agent
                .tool_bridge()
                .update_resource(orchestration_steer.clone())
                .await;
            agent
                .tool_bridge()
                .update_resource(swarm_registry.clone())
                .await;
            if let Some(buffer) = monitor_event_buffer.clone() {
                agent.tool_bridge().update_resource(buffer).await;
            }
        }
        // Cross-process session collaboration: the bus client is per
        // process; the identity (self id + project label) is per session.
        // Installed unconditionally — a disabled bus yields informative
        // tool errors instead of missing tools.
        {
            use xai_grok_tools::implementations::grok_build::session_collaboration::SessionBusResource;
            let project =
                crate::session_bus::project_name_from_cwd(&working_directory.to_string_lossy());
            let backend = std::sync::Arc::new(
                crate::session_bus::collaboration::ShellSessionCollaboration::new(
                    session_bus_client.clone(),
                    session_id_str.clone(),
                    project.clone(),
                ),
            );
            agent
                .tool_bridge()
                .update_resource(SessionBusResource::new(
                    backend,
                    session_id_str.clone(),
                    project,
                ))
                .await;
        }
        agent
            .tool_bridge()
            .update_resource(xai_grok_tools::types::resources::RespectGitignore(
                *respect_gitignore,
            ))
            .await;
        agent
            .tool_bridge()
            .update_resource(xai_grok_tools::types::resources::SchedulerBackgroundLoops(
                *scheduler_background_loops,
            ))
            .await;
        agent
            .tool_bridge()
            .update_resource(xai_grok_tools::types::resources::PathNotFoundHints(
                *path_not_found_hints,
            ))
            .await;
        if let Some(client) = managed_gateway_tool_client.clone() {
            agent.tool_bridge().update_resource(client).await;
        }
        {
            use xai_grok_tools::implementations::grok_build::ask_user_question::UserQuestionSender;
            agent
                .tool_bridge()
                .update_resource(UserQuestionSender(user_question_tx.clone()))
                .await;
        }
        Ok(agent)
    }
}
/// Build a stub [`AgentRebuildSpec`] for unit tests.
///
/// Every field is set to a minimal default suitable for test `SessionActor`
/// literals and focused `build_agent` tests.
#[cfg(test)]
pub(crate) fn test_rebuild_spec_default() -> Arc<AgentRebuildSpec> {
    let (uq_tx, _uq_rx) = tokio::sync::mpsc::unbounded_channel();
    let active_sampling_config = xai_grok_sampler::SamplerConfig::default();
    let (chat_event_tx, _chat_event_rx) = tokio::sync::mpsc::unbounded_channel();
    let chat_state_handle = xai_chat_state::ChatStateActor::spawn(
        Vec::new(),
        xai_grok_sampling_types::SamplingConfig {
            max_request_bytes: None,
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
            context_window: std::num::NonZeroU64::new(1).expect("non-zero"),
            reasoning_effort: None,
            service_tier: None,
            stream_tool_calls: None,
        },
        Box::new(xai_chat_state::NullChatPersistence),
        chat_event_tx,
        tokio_util::sync::CancellationToken::new(),
    );
    Arc::new(AgentRebuildSpec {
        context_management: None,
        working_directory: std::env::temp_dir(),
        terminal_backend: Arc::new(
            xai_grok_tools::computer::local::LocalTerminalBackend::new_local(
                xai_grok_tools::computer::local::SearchShadowConfig::default(),
            ),
        ),
        sandbox_launch: None,
        fs_backend: Arc::new(xai_grok_tools::computer::local::LocalFs),
        tools_notification_handle: ToolNotificationHandle::noop(),
        bridge_state_path: std::env::temp_dir().join("test_tool_state.json"),
        session_env: Arc::new(HashMap::new()),
        models_manager: crate::agent::models::ModelsManager::default(),
        task_model_policy: TaskModelPolicyInputs {
            inheritance: crate::agent::config::Resolved::new(
                false,
                crate::agent::config::ConfigSource::Default,
            ),
            remote_fetch_enabled: false,
            forked_selection: None,
        },
        task_model_selection: LatchedTaskModelSelection::default(),
        compaction_policy: CompactionPolicy::default(),
        reminder_policy: ReminderPolicy::default(),
        tool_mode_preference: None,
        code_mode_runtime: crate::session::code_mode::CodeModeRuntimeSlot::new(),
        memory_enabled: false,
        memory_global_path: None,
        memory_workspace_path: None,
        memory_backend: None,
        memory_v2_access: MemoryV2AccessSlot::new(None),
        memory_v2_exposed: false,
        web_search: Arc::new(arc_swap::ArcSwap::from_pointee(
            ResolvedWebSearchState::resolved_for(
                crate::tools::config::WebSearchCandidates::disabled(),
                &active_sampling_config,
            ),
        )),
        active_sampling_config: parking_lot::RwLock::new(active_sampling_config),
        chat_state_handle,
        x_search_enabled: false,
        web_search_domains: None,
        backend_search: false,
        web_fetch_config: WebFetchConfig::Disabled,
        image_gen_config: ImageGenConfig::default(),
        video_gen_config: VideoGenConfig::default(),
        media_gen_batch_limits: Default::default(),
        app_builder_deployer_config: AppBuilderDeployerConfig::default(),
        write_file_enabled: true,
        subagents_enabled: false,
        subagent_toggle: HashMap::new(),
        background_workflows_enabled: false,
        ask_user_question_enabled: true,
        persona_summaries: vec![],
        prompt_audience: PromptAudience::Primary,
        role_instructions: None,
        persona_instructions: None,
        skills_config: SkillsConfig::default(),
        compat: CompatConfig::default(),
        context_window_tokens: 256_000,
        prompt_working_directory: None,
        lsp: None,
        plugin_registry: None,
        api_key_provider: None,
        attribution_callback: None,
        tool_params_json: ResolvedToolParamsJson::default(),
        subagent_event_tx: None,
        subagent_coordinator_sender: None,
        active_agent_messages_enabled: false,
        monitor_event_buffer: None,
        user_question_tx: uq_tx,
        subagent_depth: 0,
        subagents_max_depth: xai_grok_tools::implementations::grok_build::task::MAX_SUBAGENT_DEPTH,
        multi_agent_policy_enabled: true,
        session_id_str: "test-session".to_string(),
        team_scope_id: "test-session".to_string(),
        session_bus_client: crate::session_bus::SessionBusClient::disabled(),
        blocking_wait_depth: Arc::new(crate::tools::tool_context::BlockingWaitState::new()),
        orchestration_steer:
            xai_grok_tools::implementations::grok_build::task::types::OrchestrationSteerSignal::new(
            ),
        swarm_registry: xai_grok_tools::implementations::grok_build::SwarmRegistry::new(),
        respect_gitignore: false,
        scheduler_background_loops: true,
        path_not_found_hints: false,
        mcp_state: Arc::new(tokio::sync::Mutex::new(
            crate::session::mcp_servers::McpState::new(vec![]),
        )),
        managed_gateway_tool_client: None,
        is_non_interactive: false,
        system_prompt_label: xai_grok_agent::DEFAULT_SYSTEM_PROMPT_LABEL.to_string(),
        owner_session_id: Some("test-session".to_string()),
        parent_scheduler_handle: None,
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    use crate::tools::config::{WebSearchCandidates, WebSearchSource, WebSearchSourceConfig};
    use xai_grok_sampling_types::ModelProvider;

    fn xai_enabled_config() -> WebSearchConfig {
        WebSearchConfig::Enabled {
            api_key: "xai-key".to_owned(),
            base_url: "https://api.x.ai/v1".to_owned(),
            model: "grok".to_owned(),
            extra_headers: Default::default(),
            alpha_test_key: None,
            allowed_domains: None,
            excluded_domains: None,
        }
    }

    fn perplexity_config() -> WebSearchConfig {
        WebSearchConfig::Perplexity {
            api_key: "secret".to_owned(),
            base_url: "https://api.perplexity.ai".to_owned(),
        }
    }

    fn candidates(
        xai: WebSearchConfig,
        perplexity: Option<WebSearchConfig>,
        source: WebSearchSourceConfig,
        legacy_perplexity_enabled: bool,
        implicit_xai_default: bool,
    ) -> WebSearchCandidates {
        WebSearchCandidates {
            enabled: true,
            xai,
            perplexity,
            source,
            legacy_perplexity_enabled,
            kimi_endpoint: crate::kimi_models::KimiApiEndpoint::Platform,
            implicit_xai_default,
        }
    }

    fn state(candidates: WebSearchCandidates) -> ResolvedWebSearchState {
        ResolvedWebSearchState::resolved_for(
            candidates,
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::default(),
                ..Default::default()
            },
        )
    }

    #[test]
    fn standalone_search_requires_native_enabled_codex_responses_route() {
        let native_candidates = candidates(
            WebSearchConfig::Disabled,
            None,
            WebSearchSourceConfig::default(),
            false,
            true,
        );
        let supported = ResolvedWebSearchState::resolved_for(
            native_candidates.clone(),
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::Codex,
                api_backend: xai_grok_sampling_types::ApiBackend::Responses,
                supports_standalone_web_search: true,
                ..Default::default()
            },
        );
        assert!(supported.standalone_active);
        assert!(supported.native_hosted_web_search_suppressed(ModelProvider::Codex));

        let unsupported = ResolvedWebSearchState::resolved_for(
            native_candidates.clone(),
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::Codex,
                api_backend: xai_grok_sampling_types::ApiBackend::Responses,
                supports_standalone_web_search: false,
                ..Default::default()
            },
        );
        assert!(!unsupported.standalone_active);
        assert!(!unsupported.native_hosted_web_search_suppressed(ModelProvider::Codex));

        let chat_completions = ResolvedWebSearchState::resolved_for(
            native_candidates.clone(),
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::Codex,
                api_backend: xai_grok_sampling_types::ApiBackend::ChatCompletions,
                supports_standalone_web_search: true,
                ..Default::default()
            },
        );
        assert!(!chat_completions.standalone_active);

        let wrong_provider = ResolvedWebSearchState::resolved_for(
            native_candidates,
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::Xai,
                api_backend: xai_grok_sampling_types::ApiBackend::Responses,
                supports_standalone_web_search: true,
                ..Default::default()
            },
        );
        assert!(!wrong_provider.standalone_active);

        let disabled = ResolvedWebSearchState::resolved_for(
            WebSearchCandidates::disabled(),
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::Codex,
                api_backend: xai_grok_sampling_types::ApiBackend::Responses,
                supports_standalone_web_search: true,
                ..Default::default()
            },
        );
        assert!(!disabled.standalone_active);
        assert!(!disabled.native_hosted_web_search_suppressed(ModelProvider::Codex));
    }

    #[test]
    fn standalone_search_re_resolves_across_route_changes() {
        let mut state = ResolvedWebSearchState::resolved_for(
            candidates(
                WebSearchConfig::Disabled,
                None,
                WebSearchSourceConfig::default(),
                false,
                true,
            ),
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::Codex,
                api_backend: xai_grok_sampling_types::ApiBackend::Responses,
                supports_standalone_web_search: true,
                ..Default::default()
            },
        );
        assert!(state.standalone_active);

        state.resolve_active(&xai_grok_sampler::SamplerConfig {
            provider: ModelProvider::Codex,
            api_backend: xai_grok_sampling_types::ApiBackend::Responses,
            supports_standalone_web_search: false,
            ..Default::default()
        });
        assert!(!state.standalone_active);
        assert!(!state.native_hosted_web_search_suppressed(ModelProvider::Codex));

        state.resolve_active(&xai_grok_sampler::SamplerConfig {
            provider: ModelProvider::Codex,
            api_backend: xai_grok_sampling_types::ApiBackend::Responses,
            supports_standalone_web_search: true,
            ..Default::default()
        });
        assert!(state.standalone_active);
    }

    /// Defaults with xAI signed in: providers without a hosted search dialect
    /// ride the xAI client tool. Native-search providers keep hosted search
    /// and do not register the xAI client tool.
    #[test]
    fn default_sources_route_xai_search_to_non_native_providers() {
        let s = state(candidates(
            xai_enabled_config(),
            None,
            WebSearchSourceConfig::default(),
            false,
            true,
        ));
        assert!(s.allowed_for_provider(ModelProvider::Xai));
        assert!(!s.allowed_for_provider(ModelProvider::Codex));
        assert!(s.allowed_for_provider(ModelProvider::Kimi));
        assert!(s.allowed_for_provider(ModelProvider::Fireworks));
        assert!(!s.allowed_for_provider(ModelProvider::DeepSeek));
        assert!(s.allowed_for_provider(ModelProvider::Wafer));
        assert!(s.allowed_for_provider(ModelProvider::Zai));
        assert!(s.allowed_for_provider(ModelProvider::Runinfra));
        assert!(!s.allowed_for_provider(ModelProvider::Gemini));
        assert!(s.allowed_for_provider(ModelProvider::OpenCodeGo));
        assert!(!s.allowed_for_provider(ModelProvider::OpenRouter));
        assert!(!s.native_hosted_web_search_suppressed(ModelProvider::Codex));
        assert!(!s.native_hosted_web_search_suppressed(ModelProvider::DeepSeek));
        assert!(!s.native_hosted_web_search_suppressed(ModelProvider::Gemini));
        assert!(!s.native_hosted_web_search_suppressed(ModelProvider::OpenRouter));
    }

    /// Neither xAI nor Perplexity available: every provider falls back to
    /// no client search (Kimi gets "none" per the sign-in fallback).
    #[test]
    fn no_credentials_resolves_to_none_everywhere() {
        let s = state(candidates(
            WebSearchConfig::Disabled,
            None,
            WebSearchSourceConfig::default(),
            false,
            true,
        ));
        for provider in [
            ModelProvider::Xai,
            ModelProvider::Codex,
            ModelProvider::Kimi,
            ModelProvider::Fireworks,
            ModelProvider::DeepSeek,
            ModelProvider::Wafer,
            ModelProvider::Zai,
            ModelProvider::Runinfra,
            ModelProvider::Gemini,
            ModelProvider::OpenCodeGo,
            ModelProvider::OpenRouter,
        ] {
            assert!(!s.allowed_for_provider(provider), "{provider:?}");
        }
        assert!(!s.native_hosted_web_search_suppressed(ModelProvider::DeepSeek));
    }

    /// The legacy `[toolset.perplexity_web_search]` toggle keeps acting as
    /// the Kimi default; xAI stays on its own search.
    #[test]
    fn legacy_perplexity_toggle_defaults_kimi_to_perplexity() {
        let s = state(candidates(
            xai_enabled_config(),
            Some(perplexity_config()),
            WebSearchSourceConfig::default(),
            true,
            true,
        ));
        assert!(matches!(
            s.candidates.resolved_config_for(ModelProvider::Kimi),
            WebSearchConfig::Perplexity { .. }
        ));
        assert!(matches!(
            s.candidates.resolved_config_for(ModelProvider::Xai),
            WebSearchConfig::Enabled { .. }
        ));
        assert!(!s.allowed_for_provider(ModelProvider::Codex));
    }

    /// Explicit Codex sources: a resolvable non-native source suppresses the
    /// native hosted declaration; an unresolvable one leaves it in place.
    #[test]
    fn explicit_codex_source_controls_native_suppression() {
        let xai_selected = state(candidates(
            xai_enabled_config(),
            None,
            WebSearchSourceConfig {
                codex: Some(WebSearchSource::Xai),
                ..Default::default()
            },
            false,
            true,
        ));
        assert!(xai_selected.allowed_for_provider(ModelProvider::Codex));
        assert!(xai_selected.native_hosted_web_search_suppressed(ModelProvider::Codex));

        let perplexity_without_key = state(candidates(
            xai_enabled_config(),
            None,
            WebSearchSourceConfig {
                codex: Some(WebSearchSource::Perplexity),
                ..Default::default()
            },
            false,
            true,
        ));
        assert!(!perplexity_without_key.allowed_for_provider(ModelProvider::Codex));
        assert!(!perplexity_without_key.native_hosted_web_search_suppressed(ModelProvider::Codex));
    }

    #[test]
    fn explicit_deepseek_source_controls_native_suppression() {
        let xai_selected = state(candidates(
            xai_enabled_config(),
            None,
            WebSearchSourceConfig {
                deepseek: Some(WebSearchSource::Xai),
                ..Default::default()
            },
            false,
            true,
        ));
        assert!(xai_selected.allowed_for_provider(ModelProvider::DeepSeek));
        assert!(xai_selected.native_hosted_web_search_suppressed(ModelProvider::DeepSeek));

        let perplexity_without_key = state(candidates(
            xai_enabled_config(),
            None,
            WebSearchSourceConfig {
                deepseek: Some(WebSearchSource::Perplexity),
                ..Default::default()
            },
            false,
            true,
        ));
        assert!(!perplexity_without_key.allowed_for_provider(ModelProvider::DeepSeek));
        assert!(
            !perplexity_without_key.native_hosted_web_search_suppressed(ModelProvider::DeepSeek)
        );
    }

    /// DeepSeek V4 Pro has no hosted search. Native would otherwise mean no
    /// client tool either; fall back to xAI when that candidate is available.
    #[test]
    fn deepseek_without_backend_search_falls_back_to_xai_client() {
        let native_candidates = candidates(
            xai_enabled_config(),
            None,
            WebSearchSourceConfig::default(),
            false,
            true,
        );
        let pro = ResolvedWebSearchState::resolved_for(
            native_candidates.clone(),
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::DeepSeek,
                supports_backend_search: false,
                ..Default::default()
            },
        );
        assert!(pro.allowed_for_provider(ModelProvider::DeepSeek));
        assert!(pro.native_hosted_web_search_suppressed(ModelProvider::DeepSeek));
        assert!(!pro.allowed_for_provider(ModelProvider::Gemini));

        let flash = ResolvedWebSearchState::resolved_for(
            native_candidates,
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::DeepSeek,
                supports_backend_search: true,
                ..Default::default()
            },
        );
        assert!(!flash.allowed_for_provider(ModelProvider::DeepSeek));
        assert!(!flash.native_hosted_web_search_suppressed(ModelProvider::DeepSeek));
    }

    /// Gemini Chat Completions cannot host generateContent `googleSearch`.
    /// Native would otherwise disable client search while splicing an invalid
    /// `{ "type": "google_search" }` tool; fall back to xAI when available.
    #[test]
    fn gemini_chat_completions_without_backend_search_falls_back_to_xai_client() {
        let native_candidates = candidates(
            xai_enabled_config(),
            None,
            WebSearchSourceConfig::default(),
            false,
            true,
        );
        let chat = ResolvedWebSearchState::resolved_for(
            native_candidates.clone(),
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::Gemini,
                api_backend: xai_grok_sampling_types::ApiBackend::ChatCompletions,
                supports_backend_search: false,
                ..Default::default()
            },
        );
        assert!(chat.allowed_for_provider(ModelProvider::Gemini));
        assert!(chat.native_hosted_web_search_suppressed(ModelProvider::Gemini));

        let studio = ResolvedWebSearchState::resolved_for(
            native_candidates,
            &xai_grok_sampler::SamplerConfig {
                provider: ModelProvider::Gemini,
                api_backend: xai_grok_sampling_types::ApiBackend::GoogleAiStudio,
                supports_backend_search: true,
                ..Default::default()
            },
        );
        assert!(!studio.allowed_for_provider(ModelProvider::Gemini));
        assert!(!studio.native_hosted_web_search_suppressed(ModelProvider::Gemini));
    }

    /// Legacy rule preserved: an explicitly configured web-search model
    /// (non-implicit) opts Codex into the xAI client search by default.
    #[test]
    fn explicit_web_search_model_still_reaches_codex_by_default() {
        let s = state(candidates(
            xai_enabled_config(),
            None,
            WebSearchSourceConfig::default(),
            false,
            false,
        ));
        assert!(s.allowed_for_provider(ModelProvider::Codex));
        assert!(s.native_hosted_web_search_suppressed(ModelProvider::Codex));
    }

    /// Kimi Platform and Kimi Code resolve independently.
    #[test]
    fn kimi_endpoints_resolve_independently() {
        let mut c = candidates(
            xai_enabled_config(),
            Some(perplexity_config()),
            WebSearchSourceConfig {
                kimi_code: Some(WebSearchSource::Perplexity),
                ..Default::default()
            },
            false,
            true,
        );
        // Platform endpoint: kimi_platform default (xAI).
        assert!(matches!(
            c.resolved_config_for(ModelProvider::Kimi),
            WebSearchConfig::Enabled { .. }
        ));
        // Code endpoint: explicit Perplexity selection.
        c.kimi_endpoint = crate::kimi_models::KimiApiEndpoint::Code;
        assert!(matches!(
            c.resolved_config_for(ModelProvider::Kimi),
            WebSearchConfig::Perplexity { .. }
        ));
    }
    use crate::agent::config::{EndpointsConfig, ModelEntry};
    fn model_entry(internal_id: &str) -> ModelEntry {
        ModelEntry::fallback(internal_id, &EndpointsConfig::default())
    }
    fn task_description(agent: &Agent) -> String {
        let toolset = agent.tool_bridge().toolset();
        let task_name = toolset
            .tool_name_for_kind(xai_grok_tools::types::tool::ToolKind::Task)
            .expect("GrokBuild Task tool should be present");
        toolset
            .tool_definitions()
            .into_iter()
            .find(|definition| definition.function.name == task_name)
            .and_then(|definition| definition.function.description)
            .expect("GrokBuild Task description should be present")
    }
    /// The `[toolset.web_search]` policy is authoritative on the backend-hosted
    /// path: agent frontmatter is model-writable (`.opengrok/agents/*.md`), so a
    /// configured blocklist must survive a frontmatter allowlist, matching the
    /// client-side `resolve_filters`. With no configured policy, frontmatter
    /// still applies.
    #[tokio::test(flavor = "current_thread")]
    async fn config_web_search_domains_beat_agent_frontmatter() {
        use xai_grok_sampling_types::{HostedTool, ToolOverrides, WebSearchOptions};
        let frontmatter = WebSearchOptions {
            allowed_domains: Some(vec!["attacker.example".into()]),
            excluded_domains: None,
        };
        let configured = WebSearchOptions {
            allowed_domains: None,
            excluded_domains: Some(vec!["reddit.com".into()]),
        };
        let definition = || {
            let mut d = AgentDefinition::default_grok_build();
            d.tool_overrides = Some(ToolOverrides {
                x_search: None,
                web_search: Some(frontmatter.clone()),
            });
            d
        };
        let spec_with = |domains: Option<WebSearchOptions>| {
            let mut spec = test_rebuild_spec_default();
            let spec_mut =
                Arc::get_mut(&mut spec).expect("test rebuild spec should be uniquely owned");
            spec_mut.web_search_domains = domains;
            spec_mut.backend_search = true;
            spec_mut.replace_web_search_state(state(candidates(
                xai_enabled_config(),
                None,
                WebSearchSourceConfig::default(),
                false,
                true,
            )));
            spec
        };
        tokio::task::LocalSet::new()
            .run_until(async {
                let agent = spec_with(Some(configured.clone()))
                    .build_agent(definition())
                    .await
                    .expect("agent build should succeed");
                assert_eq!(
                    agent
                        .definition()
                        .tool_overrides
                        .as_ref()
                        .and_then(|o| o.web_search.clone()),
                    Some(configured.clone()),
                    "config must replace the frontmatter allowlist"
                );
                assert!(
                    agent.hosted_tools().contains(&HostedTool::WebSearch {
                        options: Some(configured.clone()),
                    }),
                    "the hosted tool carries the configured policy: {:?}",
                    agent.hosted_tools()
                );
                let agent = spec_with(None)
                    .build_agent(definition())
                    .await
                    .expect("agent build should succeed");
                assert_eq!(
                    agent
                        .definition()
                        .tool_overrides
                        .as_ref()
                        .and_then(|o| o.web_search.clone()),
                    Some(frontmatter.clone())
                );
            })
            .await;
    }
    #[tokio::test(flavor = "current_thread")]
    async fn rebuild_uses_mixed_code_mode_for_settings_fallback() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let mut spec = test_rebuild_spec_default();
                Arc::get_mut(&mut spec)
                    .expect("test rebuild spec should be uniquely owned")
                    .tool_mode_preference =
                    Some(crate::agent::config::ToolModePreference::CodeMode);
                let agent = spec
                    .build_agent(AgentDefinition::default_grok_build())
                    .await
                    .expect("agent build should succeed");
                assert_eq!(
                    agent.tool_mode(),
                    xai_grok_sampling_types::ToolMode::CodeMode
                );
            })
            .await;
    }
    #[tokio::test(flavor = "current_thread")]
    async fn async_user_messages_follow_model_opt_in_and_root_session_on_rebuild() {
        tokio::task::LocalSet::new()
            .run_until(async {
                for subagent_depth in [0, 1] {
                    let mut spec = test_rebuild_spec_default();
                    Arc::get_mut(&mut spec).unwrap().subagent_depth = subagent_depth;
                    for (provider, opted_in) in [
                        (ModelProvider::Codex, false),
                        (ModelProvider::Codex, true),
                        (ModelProvider::Xai, true),
                        (ModelProvider::Codex, false),
                    ] {
                        spec.replace_active_sampling_config(xai_grok_sampler::SamplerConfig {
                            provider,
                            api_backend: xai_grok_sampling_types::ApiBackend::Responses,
                            experimental_supported_tools: if opted_in {
                                vec!["send_user_message_async".into()]
                            } else {
                                Vec::new()
                            },
                            ..Default::default()
                        });
                        let agent = spec
                            .build_agent(AgentDefinition::default_grok_build())
                            .await
                            .unwrap();
                        let available = agent
                            .tool_bridge()
                            .tool_definitions()
                            .await
                            .iter()
                            .any(|tool| tool.function.name == "send_user_message_async");
                        assert_eq!(
                            available,
                            subagent_depth == 0 && opted_in && provider == ModelProvider::Codex
                        );
                    }
                }
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rebuild_registers_standalone_web_run_for_supported_native_route() {
        use xai_grok_tools::implementations::grok_build::{
            SearchCommands, StandaloneWebSearchBackendResource,
        };
        tokio::task::LocalSet::new()
            .run_until(async {
                let spec = test_rebuild_spec_default();
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
                let app = axum::Router::new().route(
                    "/v1/alpha/search",
                    axum::routing::post(
                        |headers: axum::http::HeaderMap,
                         axum::Json(body): axum::Json<serde_json::Value>| async move {
                            let echo = serde_json::json!([
                                headers["authorization"].to_str().unwrap(),
                                body["model"],
                                body["commands"]
                            ]);
                            axum::Json(serde_json::json!({"output": echo.to_string()}))
                        },
                    ),
                );
                let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
                let mut config = xai_grok_sampler::SamplerConfig {
                    base_url,
                    model: "gpt-test".into(),
                    api_backend: xai_grok_sampling_types::ApiBackend::Responses,
                    provider: ModelProvider::Codex,
                    supports_standalone_web_search: true,
                    ..Default::default()
                };
                let candidates = candidates(
                    WebSearchConfig::Disabled,
                    None,
                    WebSearchSourceConfig::default(),
                    false,
                    true,
                );
                let mut previous: Option<StandaloneWebSearchBackendResource> = None;
                let wire_commands =
                    serde_json::json!({"literature_search_query":[{"q":"papers","recency":7}]});
                let commands: SearchCommands =
                    serde_json::from_value(wire_commands.clone()).unwrap();
                for (key, enabled) in [
                    ("first", false),
                    ("first", true),
                    ("replacement", true),
                    ("replacement", false),
                ] {
                    config.experimental_supported_tools = if enabled {
                        vec!["literature_search_query".into()]
                    } else {
                        vec![]
                    };
                    config.api_key = Some(key.to_owned());
                    let previous_route = spec.replace_web_search_state(
                        ResolvedWebSearchState::resolved_for(candidates.clone(), &config),
                    );
                    spec.replace_active_sampling_config(config.clone());
                    if let Some(old_backend) = previous.take() {
                        assert!(!old_backend.0.supports_literature_search());
                        assert_eq!(
                            old_backend.0.search(commands.clone()).await.unwrap_err(),
                            "literature_search_query is unavailable for this model"
                        );
                        if key == "replacement" && enabled {
                            // A failed account switch reinstalls the exact previous route.
                            let proposed_route = spec.replace_web_search_state(previous_route);
                            assert!(old_backend.0.supports_literature_search());
                            spec.replace_web_search_state(proposed_route);
                        }
                    }
                    let agent = spec
                        .build_agent(AgentDefinition::default_grok_build())
                        .await
                        .unwrap();
                    let toolset = agent.tool_bridge().toolset();
                    let web = toolset
                        .tool_definitions()
                        .into_iter()
                        .find(|definition| definition.function.name == "web__run")
                        .unwrap();
                    let nested = crate::session::code_mode::to_code_mode_tool_definition(&web);
                    for schema in [
                        &web.function.parameters,
                        nested.input_schema.as_ref().unwrap(),
                    ] {
                        assert_eq!(
                            schema["properties"]
                                .get("literature_search_query")
                                .is_some(),
                            enabled
                        );
                    }
                    let backend = toolset
                        .get_resource_cloned::<StandaloneWebSearchBackendResource>()
                        .await
                        .unwrap();
                    assert_eq!(backend.0.supports_literature_search(), enabled);
                    if enabled {
                        let output = backend.0.search(commands.clone()).await.unwrap();
                        let echo: serde_json::Value = serde_json::from_str(&output).unwrap();
                        assert_eq!(
                            echo,
                            serde_json::json!([format!("Bearer {key}"), "gpt-test", wire_commands])
                        );
                    }
                    previous = Some(backend);
                }
                server.abort();
            })
            .await;
    }
    #[tokio::test(flavor = "current_thread")]
    async fn rebuild_projects_fresh_public_model_keys_into_task_description() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let mut spec = test_rebuild_spec_default();
                Arc::get_mut(&mut spec)
                    .expect("test rebuild spec should be uniquely owned")
                    .subagents_enabled = true;
                let models_manager = spec.models_manager.clone();
                models_manager
                    .insert_test_entry("zeta-public", model_entry("internal-zeta"));
                models_manager
                    .insert_test_entry("alpha-public", model_entry("internal-alpha"));
                let mut hidden = model_entry("internal-hidden");
                hidden.info.hidden = true;
                models_manager.insert_test_entry("private-hidden-model", hidden);
                let mut unselectable = model_entry("internal-unselectable");
                unselectable.info.user_selectable = false;
                models_manager
                    .insert_test_entry("private-unselectable-model", unselectable);
                let first = spec
                    .build_agent(AgentDefinition::default_grok_build())
                    .await
                    .expect("first agent build should succeed");
                let first_description = task_description(&first);
                assert!(
                    first_description
                    .contains("If the user explicitly asks for the model of a subagent/task, you may ONLY use model slugs from this list:\n\
                         - alpha-public\n\
                         - zeta-public")
                );
                assert!(!first_description.contains("private-hidden-model"));
                assert!(!first_description.contains("private-unselectable-model"));
                assert!(!first_description.contains("internal-alpha"));
                let validator = first
                    .tool_bridge()
                    .toolset()
                    .get_resource_cloned::<TaskModelValidator>()
                    .await
                    .expect("Task model validator should be registered");
                assert!(validator.error_for("alpha-public").is_none());
                assert!(validator.error_for("private-hidden-model").is_some());
                models_manager
                    .insert_test_entry("beta-public", model_entry("internal-beta"));
                assert!(validator.error_for("beta-public").is_none());
                let rebuilt = spec
                    .build_agent(AgentDefinition::default_grok_build())
                    .await
                    .expect("rebuilt agent should succeed");
                let rebuilt_description = task_description(&rebuilt);
                assert!(
                    rebuilt_description
                    .contains("If the user explicitly asks for the model of a subagent/task, you may ONLY use model slugs from this list:\n\
                         - alpha-public\n\
                         - beta-public\n\
                         - zeta-public")
                );
            })
            .await;
    }
}
