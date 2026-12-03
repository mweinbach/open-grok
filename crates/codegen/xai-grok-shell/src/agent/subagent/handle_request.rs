use super::attempt_runner::{
    InitialChildPromptReadiness, OneTurnAttemptInput, OneTurnAttemptOutcome, OneTurnTraceCapture,
    OneTurnUsageInput, capture_and_fold_one_turn_usage, child_prompt, run_one_turn_attempt,
    wait_initial_child_prompt_readiness,
};
use super::prompt_turn_receipt::{
    ACTIVE_MESSAGE_RECEIPT_CAPACITY, AdmissionSettlement, FinalPromptTurnReceipt,
    PromptTurnReceiptDrain, PromptTurnReceiptOutcome, PromptTurnSettlementInput,
    reduce_prompt_turn_settlement,
};
use super::*;
use xai_grok_sampling_types::ReasoningEffort;
use xai_grok_telemetry::events::{SubagentModelOverrideRejected, SubagentModelRejectionReason};
use xai_grok_tools::implementations::grok_build::task::model_policy::{self, TaskModelSelection};
use xai_grok_tools::implementations::{grok_build, opencode};

/// Close the shared boundary immediately, then require its durable parent
/// marker before starting work with a provider that denies xAI exports.
async fn admit_child_provider(
    provider: xai_grok_sampling_types::ModelProvider,
    boundary: &crate::session::persistence::ProviderBoundary,
    parent_persistence: Option<&mpsc::UnboundedSender<crate::session::persistence::PersistenceMsg>>,
) -> std::io::Result<()> {
    boundary.observe(provider);
    if provider.profile().allows_xai_services() || boundary.is_ephemeral() {
        return Ok(());
    }
    let tx = parent_persistence
        .ok_or_else(|| std::io::Error::other("parent session persistence is unavailable"))?;
    let (respond_to, response) = oneshot::channel();
    tx.send(crate::session::persistence::PersistenceMsg::CloseXaiExportAndAck { respond_to })
        .map_err(|_| std::io::Error::other("parent session persistence is unavailable"))?;
    response
        .await
        .map_err(|_| std::io::Error::other("parent session persistence acknowledgement was lost"))?
}

/// `None` on resume: the source model stays pinned.
pub(super) fn explicit_tool_model(
    overrides: &SubagentRuntimeOverrides,
    is_resume: bool,
) -> Option<(String, TaskModelSelection)> {
    let ModelOverrideProvenance::Tool { selection } = overrides.model_override_provenance else {
        return None;
    };
    if is_resume {
        return None;
    }
    overrides.model.clone().map(|model| (model, selection))
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TaskModelAdmissionError {
    HiddenSelection,
    Unavailable(String),
}
/// The originating mode is enforced before availability, whatever the catalog says now.
pub(super) fn admit_explicit_tool_model(
    requested: &str,
    selection: TaskModelSelection,
    available: &indexmap::IndexMap<String, crate::agent::config::ModelEntry>,
    has_xai_session: bool,
    has_codex_session: bool,
) -> Result<(), TaskModelAdmissionError> {
    match selection {
        TaskModelSelection::Inherited => Err(TaskModelAdmissionError::HiddenSelection),
        TaskModelSelection::Selectable => {
            crate::agent::models::task_model_error_for_catalog_with_provider_auth(
                requested,
                available,
                has_xai_session,
                has_codex_session,
            )
            .map_or(Ok(()), |message| {
                Err(TaskModelAdmissionError::Unavailable(message))
            })
        }
    }
}
/// Upstream `remote_config::task_model_policy::selection_telemetry_kind`,
/// kept local until that presentation policy finds its fork `models/` home.
fn selection_telemetry_kind(
    selection: TaskModelSelection,
) -> xai_grok_telemetry::events::SubagentModelSelectionKind {
    match selection {
        TaskModelSelection::Selectable => {
            xai_grok_telemetry::events::SubagentModelSelectionKind::Selectable
        }
        TaskModelSelection::Inherited => {
            xai_grok_telemetry::events::SubagentModelSelectionKind::Inherited
        }
    }
}

fn validate_subagent_reasoning_effort(
    raw: Option<&str>,
    model_id: &str,
    accepts: impl FnOnce(ReasoningEffort) -> bool,
) -> Result<Option<ReasoningEffort>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let effort = raw
        .parse::<ReasoningEffort>()
        .map_err(|error| format!("Invalid subagent reasoning_effort {raw:?}: {error}"))?;
    if !accepts(effort) {
        return Err(format!(
            "Model '{model_id}' does not accept reasoning_effort '{effort}'"
        ));
    }
    Ok(Some(effort))
}

fn child_has_spawn_tools(definition: &xai_grok_agent::config::AgentDefinition) -> bool {
    definition.tool_config.tools.iter().any(|tool| {
        matches!(
            tool.kind,
            Some(
                xai_grok_tools::types::tool::ToolKind::Task
                    | xai_grok_tools::types::tool::ToolKind::AgentSwarm
                    | xai_grok_tools::types::tool::ToolKind::Workflow
            )
        )
    })
}

fn child_multi_agent_policy_enabled(
    definition: &xai_grok_agent::config::AgentDefinition,
    model_policy_enabled: bool,
) -> bool {
    model_policy_enabled && child_has_spawn_tools(definition)
}

fn apply_resolved_child_tool_policy(
    definition: &mut xai_grok_agent::config::AgentDefinition,
    capability_mode: Option<xai_tool_types::SubagentCapabilityMode>,
    child_depth: u32,
    max_depth: u32,
    is_swarm: bool,
    is_workflow: bool,
    subagent_id: &str,
) {
    let tools_before_policy = definition.tool_config.tools.len();
    // Swarm and workflow members stay flat even when ordinary subagent nesting
    // is raised. Their cohort scheduler or script is the sole orchestrator.
    let allow_nested_subagents = !is_swarm && !is_workflow && child_depth < max_depth;
    xai_grok_subagent_resolution::apply_child_tool_policy(
        definition,
        capability_mode,
        allow_nested_subagents,
    );
    if let Some(mode) = capability_mode {
        tracing::info!(
            subagent_id,
            capability_mode = ?mode,
            tools_remaining = definition.tool_config.tools.len(),
            "Applied capability mode filter to agent tool config"
        );
    }
    // Children must never drive the plan-mode lifecycle because the approval
    // would render on the parent agent's view as if the parent presented it.
    let before_plan_strip = definition.tool_config.tools.len();
    strip_plan_mode_tools(&mut definition.tool_config);
    if definition.tool_config.tools.len() < before_plan_strip {
        tracing::info!(
            subagent_id,
            "Stripped plan-mode tools from subagent tool config"
        );
    }
    if !allow_nested_subagents {
        // Strip the full nested-spawn surface, not only the single-agent tool.
        strip_nested_spawn_tools(&mut definition.tool_config);
        if definition.tool_config.tools.len() < tools_before_policy {
            tracing::info!(
                subagent_id,
                child_depth,
                "Stripped task, agent_swarm, and workflow tools from child at max depth"
            );
        }
    }
    if is_workflow {
        definition.tool_config.tools.retain(|tool| {
            !matches!(
                tool.id.rsplit(':').next(),
                Some("scheduler_create" | "scheduler_list" | "scheduler_delete")
            )
        });
    }
}

/// Runtime adapter for one shell child. Shared lifecycle state is owned by the
/// `xai-grok-tools` coordinator actor and reached only through `reporter`.
#[tracing::instrument(
    name = "subagent.handle_request",
    skip_all,
    fields(
        subagent_id = %run.request.id,
        parent_session_id = %ctx.parent_session_id,
        subagent_type = %run.request.subagent_type,
    )
)]
pub(crate) async fn run_shell_child(
    run: grok_build::task::coordinator::ChildRunRequest<ShellChildRuntime>,
    mut ctx: SubagentSpawnContext,
    gateway: &GatewaySender,
    parent_handle: Option<&SessionHandle>,
) -> ChildRunOutput<ShellCompletionData> {
    let grok_build::task::coordinator::ChildRunRequest {
        mut request,
        admission_generation,
        cancellation: cancel_token,
        reporter,
        wake_origin,
        queued_for,
        session_running,
    } = run;
    let start = std::time::Instant::now();
    let mut completion_data = ShellCompletionData::from_context(&ctx);
    let provider_registry_guard = super::ProviderRegistryGuard::register(
        ctx.provider_registry.clone(),
        &request.id,
        &cancel_token,
    );
    if cancel_token.is_cancelled() {
        return child_run_output(
            cancelled_result(&request, "Subagent was cancelled"),
            completion_data,
            None,
        );
    }
    // Fork delta: an agent_swarm member resumed from a prior member adopts the
    // source's subagent_type/persona BEFORE definition resolution so the
    // resumed child rebuilds with the source identity.
    let pre_resolved_resume_source = if let Some(resume_id) = request
        .swarm
        .as_ref()
        .and_then(|_| request.resume_from.as_deref())
        .filter(|id| is_valid_resume_id(id))
        .map(str::to_string)
    {
        match reporter
            .resume_source(&resume_id, &ctx.parent_session_id)
            .await
        {
            SubagentResumeLookup::Active => {
                let msg = format!(
                    "Cannot resume from subagent '{resume_id}': it is still running. \
                     Wait for it to complete before resuming."
                );
                return child_run_output(failure_result(&request, &msg), completion_data, None);
            }
            SubagentResumeLookup::Completed(info) => Some(
                load_resume_source(&resume_id, &ctx.parent_session_id, &ctx.parent_cwd)
                    .await
                    .unwrap_or_else(|| ResumeSourceData {
                        subagent_id: info.subagent_id,
                        child_session_id: info.child_session_id,
                        child_cwd: info.child_cwd,
                        worktree_path: info.worktree_path.map(PathBuf::from),
                        snapshot_ref: info.snapshot_ref,
                        subagent_type: info.subagent_type,
                        persona: info.persona,
                        model_id: info.model_id,
                        model_route: None,
                    }),
            ),
            SubagentResumeLookup::Missing => {
                match load_resume_source(&resume_id, &ctx.parent_session_id, &ctx.parent_cwd).await
                {
                    Some(info) => Some(info),
                    None => {
                        let msg = format!(
                            "Cannot resume from subagent '{resume_id}': not found. \
                             The subagent may have been evicted or the ID is invalid."
                        );
                        return child_run_output(
                            failure_result(&request, &msg),
                            completion_data,
                            None,
                        );
                    }
                }
            }
        }
    } else {
        None
    };
    if let Some(ref source) = pre_resolved_resume_source {
        request.subagent_type = source.subagent_type.clone();
        request.runtime_overrides.persona = source.persona.clone();
    }
    let Some(mut definition) = resolve_agent_definition(&request.subagent_type, &ctx) else {
        let msg = format!("Unknown subagent type: {}", request.subagent_type);
        return child_run_output(failure_result(&request, &msg), completion_data, None);
    };
    match gate_subagent_type(&request.subagent_type, &ctx) {
        SubagentValidateTypeOutcome::Disabled => {
            let msg = format!(
                "Subagent '{}' is disabled via [subagents.toggle] in config.toml",
                request.subagent_type
            );
            return child_run_output(failure_result(&request, &msg), completion_data, None);
        }
        SubagentValidateTypeOutcome::NotAllowed { allowed } => {
            let msg = format!(
                "agent can only spawn: {}; '{}' not allowed",
                allowed.join(", "),
                request.subagent_type
            );
            return child_run_output(failure_result(&request, &msg), completion_data, None);
        }
        SubagentValidateTypeOutcome::Unknown { .. }
        | SubagentValidateTypeOutcome::ValidationUnavailable
        | SubagentValidateTypeOutcome::CoordinatorGone => {
            let msg = format!("Cannot validate subagent '{}'", request.subagent_type);
            return child_run_output(failure_result(&request, &msg), completion_data, None);
        }
        SubagentValidateTypeOutcome::Ok => {}
        _ => {
            let msg = format!("Cannot validate subagent '{}'", request.subagent_type);
            return child_run_output(failure_result(&request, &msg), completion_data, None);
        }
    }
    resolve_subagent_toolset(
        &request.subagent_type,
        request.runtime_overrides.harness_agent_type.as_deref(),
        &ctx,
        &mut definition,
    );
    let cwd = ctx
        .parent_session_info
        .as_ref()
        .map(|i| std::path::Path::new(&i.cwd));
    let mut effective_runtime = xai_grok_subagent_resolution::resolve_runtime_config(
        &request.subagent_type,
        &request.runtime_overrides,
        &ctx.subagent_roles,
        &ctx.subagent_personas,
        cwd,
        &definition,
    );
    let prompt = request.prompt.clone();
    if let Some(ref err) = effective_runtime.persona_error {
        tracing::error!(
            subagent_id = %request.id,
            error = err,
            "Persona resolution failed, aborting subagent spawn"
        );
        return child_run_output(failure_result(&request, err), completion_data, None);
    }
    if let Some(ref err) = effective_runtime.config_error {
        tracing::error!(
            subagent_id = %request.id,
            error = err,
            "Subagent role/persona configuration invalid, aborting subagent spawn"
        );
        return child_run_output(failure_result(&request, err), completion_data, None);
    }
    if let Some(ref warn) = effective_runtime.role_prompt_warning {
        tracing::warn!(
            subagent_id = %request.id,
            warning = warn,
            "Role prompt_file degraded, continuing without role prompt"
        );
    }
    let resume_source = if pre_resolved_resume_source.is_some() {
        pre_resolved_resume_source
    } else if let Some(resume_id) = request
        .resume_from
        .as_deref()
        .filter(|s| is_valid_resume_id(s))
    {
        if wake_origin.is_some() {
            load_resume_source(resume_id, &ctx.parent_session_id, &ctx.parent_cwd).await
        } else {
            match reporter
                .resume_source(resume_id, &ctx.parent_session_id)
                .await
            {
                SubagentResumeLookup::Active => {
                    let msg = format!(
                        "Cannot resume from subagent '{resume_id}': it is still running. \
                         Wait for it to complete before resuming."
                    );
                    return child_run_output(failure_result(&request, &msg), completion_data, None);
                }
                SubagentResumeLookup::Completed(info) => Some(
                    // Prefer the durable meta.json: it carries the fork's
                    // provider-pinned model_route, which the in-memory
                    // registry does not.
                    load_resume_source(resume_id, &ctx.parent_session_id, &ctx.parent_cwd)
                        .await
                        .unwrap_or_else(|| ResumeSourceData {
                            subagent_id: info.subagent_id,
                            child_session_id: info.child_session_id,
                            child_cwd: info.child_cwd,
                            worktree_path: info.worktree_path.map(PathBuf::from),
                            snapshot_ref: info.snapshot_ref,
                            subagent_type: info.subagent_type,
                            persona: info.persona,
                            model_id: info.model_id,
                            model_route: None,
                        }),
                ),
                SubagentResumeLookup::Missing => {
                    match load_resume_source(resume_id, &ctx.parent_session_id, &ctx.parent_cwd)
                        .await
                    {
                        Some(info) => Some(info),
                        None => {
                            let msg = format!(
                                "Cannot resume from subagent '{resume_id}': not found. \
                                 The subagent may have been evicted or the ID is invalid."
                            );
                            return child_run_output(
                                failure_result(&request, &msg),
                                completion_data,
                                None,
                            );
                        }
                    }
                }
            }
        }
    } else {
        None
    };
    if let Some(ref source) = resume_source {
        // Fork delta: report the resolved type, but do not overwrite
        // `request.subagent_type` — that would void `validate_resume_identity`
        // below. (Swarm resumes already adopt the source type pre-definition.)
        let _ = reporter
            .set_resolved_subagent_type(source.subagent_type.clone())
            .await;
        if request.runtime_overrides.model.is_some() {
            tracing::debug!(
                subagent_id = %request.id,
                "Ignoring caller model override on resume; source model will be pinned"
            );
        }
        effective_runtime.model = None;
        if let Err(e) = xai_grok_subagent_resolution::validate_resume_identity(
            &request.subagent_type,
            request.runtime_overrides.persona.as_deref(),
            source,
        ) {
            return child_run_output(
                failure_result(&request, &e.to_string()),
                completion_data,
                None,
            );
        }
    }
    // The ACP catalog is a separate transport, never a sampler model. A
    // reserved but unavailable selector must not reach the native fallback.
    let external_resume_model = match resume_source.as_ref() {
        Some(source) => match antigravity_acp_runner::resume_model(&ctx, source) {
            Ok(model) => model,
            Err(message) => {
                return child_run_output(failure_result(&request, message), completion_data, None);
            }
        },
        None => None,
    };
    let selected_model = if let Some(source) = resume_source.as_ref() {
        external_resume_model
            .as_deref()
            .or(source.model_id.as_deref())
    } else {
        effective_runtime
            .model
            .as_deref()
            .or_else(|| {
                ctx.subagent_model_overrides
                    .get(&request.subagent_type)
                    .map(String::as_str)
            })
            .or_else(|| match &definition.model {
                ModelOverride::Override(model) => Some(model.as_str()),
                ModelOverride::Inherit => None,
            })
    };
    let external_model = match antigravity_acp_runner::resolve_model(selected_model) {
        Ok(model) => model,
        Err(message) => {
            return child_run_output(failure_result(&request, message), completion_data, None);
        }
    };
    if let Some((requested, selection)) =
        explicit_tool_model(&request.runtime_overrides, resume_source.is_some())
        && let Err(error) =
            if external_model.is_some() && selection == TaskModelSelection::Selectable {
                Ok(())
            } else {
                admit_explicit_tool_model(
                    &requested,
                    selection,
                    &ctx.available_models,
                    ctx.auth_manager
                        .current_or_expired()
                        .is_some_and(|auth| auth.is_session_auth()),
                    crate::codex_auth::is_logged_in(),
                )
            }
    {
        let message = match error {
            TaskModelAdmissionError::HiddenSelection => {
                xai_grok_telemetry::session_ctx::log_event(SubagentModelOverrideRejected {
                    parent_session_id: request.parent_session_id.clone(),
                    owner: telemetry_owner_kind(&request),
                    reason: SubagentModelRejectionReason::HiddenSelection,
                });
                model_policy::hidden_selection_message(model_policy::MODEL_PARAM)
            }
            TaskModelAdmissionError::Unavailable(message) => message,
        };
        return child_run_output(failure_result(&request, &message), completion_data, None);
    }
    let (worktree_path, worktree_owned_for_cleanup) = if let Some(ref source) = resume_source {
        match source.worktree_path.as_deref() {
            None if request
                .runtime_overrides
                .isolation
                .is_some_and(|mode| mode != xai_tool_types::SubagentIsolationMode::None) =>
            {
                let message = "Cannot resume with worktree isolation: the original subagent has no isolated worktree";
                return child_run_output(failure_result(&request, message), completion_data, None);
            }
            None => (None, None),
            Some(dest) => {
                let source_repo = resolve_subagent_source_repo(&ctx);
                match prepare_resume_subagent_worktree(
                    dest,
                    &source_repo,
                    &source.subagent_id,
                    source.snapshot_ref.as_deref(),
                )
                .await
                {
                    Ok((path, rehydrated_now)) => {
                        let cleanup = rehydrated_now.then(|| path.clone());
                        (Some(path), cleanup)
                    }
                    Err(error) => {
                        let message = format!("Cannot resume isolated subagent worktree: {error}");
                        return child_run_output(
                            failure_result(&request, &message),
                            completion_data,
                            None,
                        );
                    }
                }
            }
        }
    } else if effective_runtime.isolation != xai_tool_types::SubagentIsolationMode::None {
        let source_cwd = parent_source_cwd(&ctx);
        let dest = match crate::session::worktree::worktree_base_dir_for_source(&source_cwd) {
            Ok(base) => base.join(format!("subagent-{}", request.id)),
            Err(e) => {
                tracing::warn!(
                    subagent_id = %request.id,
                    error = %e,
                    "Could not resolve worktree base dir, using temp dir for subagent worktree"
                );
                std::env::temp_dir()
                    .join("grok-subagent-worktrees")
                    .join(&request.id)
            }
        };
        let source_clone = source_cwd;
        let subagent_id = request.id.clone();
        let creation_mode: xai_fast_worktree::CreationMode = ctx.worktree_type.into();
        let btrfs_delegate = crate::session::worktree::btrfs_delegate_from_env();
        let (grove_enabled, grove_gate_source) =
            crate::util::config::grove_worktree_gate(ctx.remote_settings.as_ref());
        match tokio::task::spawn_blocking(move || {
            let mut builder = xai_fast_worktree::WorktreeBuilder::new(&source_clone, &dest)
                .working_tree_mode(xai_fast_worktree::WorkingTreeMode::PreserveWorkingTree)
                .creation_mode(creation_mode)
                .worktree_kind(xai_fast_worktree::WorktreeKind::Subagent)
                .session_id(subagent_id);
            if let Some(opts) = crate::util::config::grove_worktree_opts_if_enabled(grove_enabled) {
                builder = builder.grove_worktree(opts);
            }
            if let Some(delegate) = btrfs_delegate {
                builder = builder.btrfs_delegate(delegate);
            }
            builder.create()
        })
        .await
        {
            Ok(Ok(report)) => {
                tracing::info!(
                    subagent_id = %request.id,
                    worktree_path = %report.worktree_path.display(),
                    commit = %report.commit,
                    grove_worktree = grove_enabled,
                    grove_gate_source,
                    "Created isolated worktree for subagent"
                );
                let path = report.worktree_path;
                (Some(path.clone()), Some(path))
            }
            Ok(Err(error)) => {
                let message = format!("Cannot create isolated subagent worktree: {error}");
                return child_run_output(failure_result(&request, &message), completion_data, None);
            }
            Err(error) => {
                let message = format!("Isolated subagent worktree creation failed: {error}");
                return child_run_output(failure_result(&request, &message), completion_data, None);
            }
        }
    } else {
        (None, None)
    };
    let mut worktree_cleanup_guard = SubagentWorktreeCleanupGuard::new(worktree_owned_for_cleanup);
    let worktree_freshly_created = resume_source.is_none() && worktree_path.is_some();
    if let Some(raw_cwd) = request.cwd.as_deref() {
        match sanitize_cwd_value(raw_cwd) {
            Some(cwd_path) => {
                if worktree_path.is_none() && resume_source.is_none() {
                    let p = Path::new(&cwd_path);
                    if !p.is_dir() {
                        let msg = if p.exists() {
                            format!("cwd \"{cwd_path}\" exists but is not a directory")
                        } else {
                            format!("cwd \"{cwd_path}\" does not exist")
                        };
                        return child_run_output(
                            failure_result(&request, &msg),
                            completion_data,
                            None,
                        );
                    }
                }
                request.cwd = Some(cwd_path);
            }
            None => request.cwd = None,
        }
    }
    if effective_runtime.reasoning_effort.is_some() || effective_runtime.capability_mode.is_some() {
        tracing::info!(
            subagent_id = %request.id,
            reasoning_effort = ?effective_runtime.reasoning_effort,
            capability_mode = ?effective_runtime.capability_mode,
            "Resolved runtime overrides for subagent"
        );
    }
    effective_runtime.capability_mode = xai_grok_subagent_resolution::intersect_capability_modes(
        effective_runtime.capability_mode,
        definition.capability_mode,
    );
    if let Some((alias, model)) = external_model {
        return antigravity_acp_runner::run_external_child(
            &request,
            &ctx,
            gateway,
            parent_handle,
            reporter,
            &cancel_token,
            &definition,
            &effective_runtime,
            resume_source.as_ref(),
            worktree_path.as_deref(),
            &alias,
            &model,
            completion_data,
            start,
        )
        .await;
    }
    let child_depth = request
        .runtime_overrides
        .spawn_depth
        .unwrap_or(ctx.parent_depth + 1);
    apply_resolved_child_tool_policy(
        &mut definition,
        effective_runtime.capability_mode,
        child_depth,
        ctx.subagents_max_depth,
        request.owner.is_swarm(),
        request.owner.is_workflow(),
        &request.id,
    );
    let (mut effective_sampling_config, mut effective_model_id) = resolve_effective_model_config(
        effective_runtime.model.as_deref(),
        &request.subagent_type,
        &definition.model,
        &ctx,
    )
    .await;
    let subagent_max_turns = resolve_subagent_max_turns(definition.max_turns, ctx.parent_max_turns);
    {
        let model_str = &effective_sampling_config.model;
        let model_unknown = !model_str.is_empty()
            && !ctx.available_models.is_empty()
            && !ctx.available_models.contains_key(model_str)
            && !ctx
                .available_models
                .values()
                .any(|e| e.info().model == *model_str);
        if model_unknown {
            let (parent_config, parent_mid) = read_parent_sampling_config(&ctx).await;
            tracing::warn!(
                subagent_id = %request.id,
                resolved_model = %model_str,
                parent_model = %parent_config.model,
                "Resolved subagent model not found in available models — \
                 falling back to parent model"
            );
            effective_sampling_config = parent_config;
            effective_model_id = parent_mid;
        }
    }
    if let Some(ref source) = resume_source {
        if let Some(resolved) = resolve_resume_model_route(source, &ctx) {
            tracing::info!(
                subagent_id = % request.id, resolved_model = % effective_model_id.0,
                source_model = ? source.model_id,
                source_route = ? source.model_route,
                "Pinning resumed child to source model route"
            );
            effective_sampling_config = resolved.0;
            effective_model_id = resolved.1;
        } else {
            let msg = format!(
                "Cannot resume from subagent '{}': source model route is unavailable \
                 or ambiguous in the model catalogue.",
                source.subagent_id,
            );
            worktree_cleanup_guard.cleanup_now().await;
            return child_run_output(failure_result(&request, &msg), completion_data, None);
        }
    }
    if request.runtime_overrides.harness_agent_type.is_none()
        && let Some(model_agent_type) = crate::agent::config::find_model_by_id(
            &ctx.available_models,
            effective_model_id.0.as_ref(),
        )
        .map(|entry| entry.info().agent_type.as_str())
    {
        match rebind_builtin_subagent_to_strict_harness(&mut definition, model_agent_type, &ctx) {
            Ok(true) => {
                tracing::info!(
                    subagent_id = %request.id,
                    model = %effective_model_id.0,
                    harness_agent_type = model_agent_type,
                    "Rebound built-in subagent to effective model's strict harness"
                );
                apply_resolved_child_tool_policy(
                    &mut definition,
                    effective_runtime.capability_mode,
                    child_depth,
                    ctx.subagents_max_depth,
                    request.owner.is_swarm(),
                    request.owner.is_workflow(),
                    &request.id,
                );
            }
            Ok(false) => {}
            Err(error) => {
                worktree_cleanup_guard.cleanup_now().await;
                return child_run_output(failure_result(&request, &error), completion_data, None);
            }
        }
    }
    // Codex v2 treats Ultra as a proactive multi-agent policy, not only an
    // effort tier. A flat child cannot satisfy that instruction.
    let multi_agent_policy_enabled = child_has_spawn_tools(&definition);
    let native_agent_protocol = ctx
        .models_manager
        .model_supports_codex_multi_agent_v2(effective_model_id.0.as_ref());
    if let Some(native) = &request.runtime_overrides.native_agent {
        if let Some(message) = &native.message
            && let Err(error) = crate::session::native_agents::message_item(
                message,
                effective_sampling_config.provider,
                effective_sampling_config.api_backend,
                native_agent_protocol,
            )
        {
            worktree_cleanup_guard.cleanup_now().await;
            return child_run_output(failure_result(&request, &error), completion_data, None);
        }
        if let Some(tier) = &native.service_tier {
            let offered = crate::agent::config::find_model_by_id(
                &ctx.available_models,
                effective_model_id.0.as_ref(),
            )
            .is_some_and(|entry| {
                entry
                    .info()
                    .service_tiers
                    .iter()
                    .any(|option| &option.id == tier)
            });
            if !offered {
                worktree_cleanup_guard.cleanup_now().await;
                return child_run_output(
                    failure_result(
                        &request,
                        "Requested service tier is not advertised by the child model",
                    ),
                    completion_data,
                    None,
                );
            }
            effective_sampling_config.service_tier = Some(tier.clone());
        }
    }
    effective_sampling_config.codex_multi_agent_v2 = child_multi_agent_policy_enabled(
        &definition,
        effective_sampling_config.codex_multi_agent_v2,
    );
    let reasoning_effort = validate_subagent_reasoning_effort(
        effective_runtime.reasoning_effort.as_deref(),
        effective_model_id.0.as_ref(),
        |effort| {
            ctx.models_manager
                .model_accepts_reasoning_effort(effective_model_id.0.as_ref(), effort)
        },
    );
    match reasoning_effort {
        Ok(Some(effort)) => effective_sampling_config.reasoning_effort = Some(effort),
        Ok(None) => {}
        Err(message) => {
            worktree_cleanup_guard.cleanup_now().await;
            return child_run_output(failure_result(&request, &message), completion_data, None);
        }
    }
    // Effective context mode: explicit `context` param > child-model catalog
    // default > fresh. A resolved fork then splits on model identity: same
    // model as the parent mirrors raw items (verbatim path), a different
    // model gets the plaintext digest (raw items never cross the boundary).
    let child_context_default = crate::agent::config::find_model_by_id(
        &ctx.available_models,
        effective_model_id.0.as_ref(),
    )
    .and_then(|entry| entry.info().subagent_context_default);
    let fork_directive = ForkDirective::resolve(
        request.context,
        child_context_default,
        effective_model_id.0.as_ref(),
        ctx.model_id.0.as_ref(),
    );
    if fork_directive != ForkDirective::None {
        tracing::info!(
            subagent_id = %request.id,
            requested = ?request.context,
            model_default = ?child_context_default,
            child_model = %effective_model_id.0,
            parent_model = %ctx.model_id.0,
            directive = ?fork_directive,
            "Resolved subagent fork directive"
        );
    }
    if let Err(error) = admit_child_provider(
        effective_sampling_config.provider,
        &ctx.provider_boundary,
        ctx.parent_persistence_tx.as_ref(),
    )
    .await
    {
        let message = format!("Failed to persist the parent export boundary for child: {error}");
        worktree_cleanup_guard.cleanup_now().await;
        return child_run_output(failure_result(&request, &message), completion_data, None);
    }
    let subagent_id = request.id.clone();
    let child_session_id = acp::SessionId::new(subagent_id.clone());
    let override_cwd = select_override_cwd(resume_source.as_ref(), request.cwd.as_deref());
    let effective_cwd = resolve_child_cwd(worktree_path.as_deref(), override_cwd, &ctx.parent_cwd)
        .to_string_lossy()
        .into_owned();
    let child_session_info = SessionInfo {
        id: child_session_id.clone(),
        cwd: effective_cwd,
    };
    let child_session_dir = session::persistence::session_dir(&child_session_info);
    if let Err(e) = crate::util::grok_home::ensure_sessions_cwd_dir(&child_session_info.cwd) {
        tracing::warn!(?e, "failed to ensure sessions cwd dir for subagent session");
    }
    let parent_session_dir = session::persistence::session_dir(&SessionInfo {
        id: acp::SessionId::new(ctx.parent_session_id.clone()),
        cwd: ctx.parent_cwd.to_string_lossy().to_string(),
    });
    let subagent_meta_dir = parent_session_dir.join("subagents").join(&subagent_id);
    let InitialContext {
        source: context_source,
        copy_error: fork_copy_error,
        prefix_len: inherited_prefix_len,
        conversation: forked_conversation,
        verbatim_fork: context_verbatim_fork,
    } = match bootstrap_initial_context(
        &request,
        resume_source.as_ref(),
        &ctx,
        &child_session_info,
        &child_session_dir,
        effective_model_id.0.as_ref(),
        effective_sampling_config.context_window,
        fork_directive,
    )
    .await
    {
        BootstrapInitialContext::Ready(ctx) => ctx,
        BootstrapInitialContext::ResumeAbort(msg) => {
            tracing::error!(
                subagent_id = %request.id,
                error = %msg,
                "Resume-copy failed, aborting subagent spawn"
            );
            worktree_cleanup_guard.cleanup_now().await;
            return child_run_output(failure_result(&request, &msg), completion_data, None);
        }
    };
    if let Err(error) = refresh_kimi_sampling_config_for_spawn(
        &mut effective_sampling_config,
        &effective_model_id,
        &ctx,
    ) {
        worktree_cleanup_guard.cleanup_now().await;
        return child_run_output(failure_result(&request, &error), completion_data, None);
    }
    let tracker_provider = effective_sampling_config.provider;
    let tracker_backend = effective_sampling_config.api_backend;
    provider_registry_guard.set_provider(tracker_provider);
    let verbatim_mirror_fork =
        context_source == InitialContextSource::Forked && context_verbatim_fork;
    let (task_prompt_text, prompt_origin) =
        child_prompt(&prompt, &ctx.parent_session_id, wake_origin.as_ref());
    let (mut forked_conversation, mut inherited_prefix_len) =
        (forked_conversation, inherited_prefix_len.unwrap_or(0));
    if let Some(message) = request
        .runtime_overrides
        .native_agent
        .as_ref()
        .and_then(|native| native.message.as_ref())
    {
        let item = crate::session::native_agents::message_item(
            message,
            effective_sampling_config.provider,
            effective_sampling_config.api_backend,
            native_agent_protocol,
        )
        .expect("native message route validated");
        forked_conversation.push(item);
    }
    if crate::session::is_cursor_user_template(&definition.user_message_template)
        && context_source != InitialContextSource::Resumed
        && !verbatim_mirror_fork
    {
    } else if context_source != InitialContextSource::Resumed && !verbatim_mirror_fork {
        if let Some(ref pi) = effective_runtime.persona_instructions {
            let reminder = xai_grok_sampling_types::conversation::ConversationItem::system_reminder(
                format!("<system-reminder>\n{pi}\n</system-reminder>"),
            );
            let insert_at = inherited_prefix_len.min(forked_conversation.len());
            forked_conversation.insert(insert_at, reminder);
            inherited_prefix_len += 1;
        }
    }
    let effective_source_str = match &context_source {
        InitialContextSource::New => "new",
        InitialContextSource::Forked => "forked",
        InitialContextSource::Resumed => "resumed",
    };
    let meta_model_route =
        resolved_model_route(&effective_sampling_config, &effective_model_id, &ctx);
    let subagent_meta = SubagentMeta {
        subagent_id: subagent_id.clone(),
        parent_session_id: ctx.parent_session_id.clone(),
        child_session_id: child_session_id.0.to_string(),
        subagent_type: request.subagent_type.clone(),
        description: request.description.clone(),
        prompt: request.prompt.clone(),
        status: "running".to_string(),
        started_at: chrono::Utc::now(),
        completed_at: None,
        duration_ms: None,
        tool_calls: None,
        turns: None,
        error: None,
        effective_context_source: Some(effective_source_str.to_string()),
        context_normalized: fork_context_normalized(&context_source, context_verbatim_fork),
        fork_copy_error: fork_copy_error.clone(),
        persona: effective_runtime.persona.clone(),
        resumed_from: request.resume_from.clone(),
        child_cwd: Some(child_session_info.cwd.clone()),
        worktree_path: worktree_path
            .as_ref()
            .map(|p| p.to_string_lossy().to_string()),
        snapshot_ref: None,
        effective_model_id: Some(effective_model_id.0.to_string()),
        model_route: meta_model_route,
    };
    let child_allows_xai_export = effective_sampling_config
        .provider
        .profile()
        .allows_xai_services()
        && ctx.provider_boundary.allows_xai_export();
    let child_gcs_bucket_url = child_allows_xai_export
        .then(|| ctx.gcs_bucket_url.clone())
        .flatten();
    let child_gcs_upload_method = child_allows_xai_export
        .then(|| ctx.gcs_upload_method.clone())
        .flatten();
    write_subagent_meta(&subagent_meta_dir, &subagent_meta);
    if let (Some(bucket_url), Some(upload_method)) =
        (&child_gcs_bucket_url, &child_gcs_upload_method)
    {
        let gcs_meta = SubagentSessionMetadata::from_meta(
            &subagent_meta,
            Some(&*effective_model_id.0),
            Some(&child_session_info.cwd),
            None,
            None,
            None,
            effective_runtime.reasoning_effort.as_deref(),
            effective_runtime.role_name.as_deref(),
            request.parent_prompt_id.as_deref(),
            0,
        );
        let bucket = bucket_url.clone();
        let method = upload_method.clone();
        let auth_for_spawn = ctx.auth_manager.clone();
        let provider_boundary = ctx.provider_boundary.clone();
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
    let gcs_upload_ctx = GcsUploadContext {
        bucket_url: child_gcs_bucket_url.clone(),
        upload_method: child_gcs_upload_method.clone(),
        model_id: Some(effective_model_id.0.to_string()),
        cwd: Some(child_session_info.cwd.clone()),
        reasoning_effort: effective_runtime.reasoning_effort.clone(),
        role_name: effective_runtime.role_name.clone(),
        parent_prompt_id: request.parent_prompt_id.clone(),
        auth_manager: ctx.auth_manager.clone(),
        provider_boundary: ctx.provider_boundary.clone(),
        isolation_mode: Some(format!("{:?}", effective_runtime.isolation)),
        capability_mode: effective_runtime
            .capability_mode
            .as_ref()
            .map(|m| format!("{m:?}")),
        depth: child_depth,
    };
    let _ = emit_subagent_notification_observed(
        gateway,
        &ctx.parent_session_id,
        SessionUpdate::SubagentSpawned {
            subagent_id: subagent_id.clone(),
            child_session_id: child_session_id.0.to_string(),
            parent_session_id: ctx.parent_session_id.clone(),
            parent_prompt_id: request.parent_prompt_id.clone(),
            subagent_type: request.subagent_type.clone(),
            description: request.description.clone(),
            effective_context_source: Some(effective_source_str.to_string()),
            context_normalized: fork_context_normalized(&context_source, context_verbatim_fork),
            capability_mode: effective_runtime
                .capability_mode
                .and_then(|m| serde_json::to_value(m).ok())
                .and_then(|v| v.as_str().map(String::from)),
            persona: effective_runtime.persona.clone(),
            role: effective_runtime.role_name.clone(),
            model: Some(effective_model_id.0.to_string()),
            resumed_from: request.resume_from.clone(),
            swarm_id: request.swarm.as_ref().map(|swarm| swarm.swarm_id.clone()),
            swarm_description: request
                .swarm
                .as_ref()
                .map(|swarm| swarm.description.clone()),
            swarm_index: request.swarm.as_ref().map(|swarm| swarm.index),
            swarm_item: request.swarm.as_ref().and_then(|swarm| swarm.item.clone()),
            swarm_expected_members: request.swarm.as_ref().map(|swarm| swarm.expected_members),
            workflow_run_id: request.owner.workflow_run_id().map(str::to_string),
        },
        ctx.parent_cmd_tx.as_ref(),
        admission_generation.as_deref(),
        None,
    );
    completion_data.spawned_notification_emitted = true;
    let early_gcs_ctx = GcsUploadContext {
        bucket_url: child_gcs_bucket_url.clone(),
        upload_method: child_gcs_upload_method.clone(),
        model_id: None,
        cwd: None,
        isolation_mode: None,
        capability_mode: None,
        reasoning_effort: effective_runtime.reasoning_effort.clone(),
        role_name: effective_runtime.role_name.clone(),
        parent_prompt_id: request.parent_prompt_id.clone(),
        depth: 0,
        auth_manager: ctx.auth_manager.clone(),
        provider_boundary: ctx.provider_boundary.clone(),
    };
    let sampling_client = match crate::sampling::Client::new(effective_sampling_config.clone()) {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("Sampling client error: {e}");
            let result = fail_subagent(
                &msg,
                &subagent_id,
                &child_session_id,
                &subagent_meta_dir,
                0,
                &early_gcs_ctx,
            );
            worktree_cleanup_guard.cleanup_now().await;
            return child_run_output(result, completion_data, None);
        }
    };
    let persistence = match session::persistence::new_with_explicit_dir_and_parent(
        &child_session_info,
        child_session_dir.clone(),
        effective_model_id.clone(),
        sampling_client,
        effective_sampling_config.model.clone(),
        ctx.provider_boundary.clone(),
        ctx.parent_persistence_tx.clone(),
    )
    .await
    {
        Ok(p) => p,
        Err(e) => {
            let msg = format!("Persistence error: {e}");
            let result = fail_subagent(
                &msg,
                &subagent_id,
                &child_session_id,
                &subagent_meta_dir,
                0,
                &early_gcs_ctx,
            );
            worktree_cleanup_guard.cleanup_now().await;
            return child_run_output(result, completion_data, None);
        }
    };
    let child_cwd = resolve_child_cwd(worktree_path.as_deref(), override_cwd, &ctx.parent_cwd);
    let covered_by_parent = xai_fsnotify::watch_root_covers(&ctx.parent_cwd, &child_cwd);
    let subagent_fs_watch = FsWatchCapabilities {
        hunk_tracking: ctx.hunk_tracking_enabled && !covered_by_parent,
        ..FsWatchCapabilities::none()
    };
    let child_cwd_abs = xai_grok_paths::AbsPathBuf::new(child_cwd).unwrap_or_else(|_| {
        xai_grok_paths::AbsPathBuf::new(std::env::current_dir().unwrap_or_default())
            .expect("current_dir should be absolute")
    });
    let mut tool_ctx = ToolContext::with_preloaded_env(
        child_cwd_abs,
        Some(gateway.clone()),
        Some(child_session_id.clone()),
        ctx.fs.clone(),
        ctx.terminal.clone(),
        ctx.hunk_tracker_handle.clone(),
        (*ctx.session_env).clone(),
    )
    .with_hunk_tracking_enabled(ctx.hunk_tracking_enabled);
    tool_ctx.subagent_event_tx = Some(ctx.subagent_event_tx.clone());
    tool_ctx.subagent_coordinator_sender = ctx.subagent_coordinator_sender.clone();
    let task_output_budget = request
        .runtime_overrides
        .output_token_budget
        .map(crate::tools::tool_context::TaskOutputTokenBudget::limited);
    tool_ctx.task_output_token_budget = task_output_budget.clone();
    tool_ctx.sampler_retry_only_before_output = task_output_budget.is_some();
    tool_ctx.monitor_event_buffer = Some(MonitorEventBuffer::default());
    tool_ctx.subagent_depth = child_depth;
    tool_ctx.lsp = ctx.lsp.clone();
    tool_ctx.process_scope = ctx.process_scope.clone();
    let parent_traceparent = xai_file_utils::trace_context::current_traceparent();
    let tracker_child_cwd = child_session_info.cwd.clone();
    let tracker_model_id = effective_model_id.0.to_string();
    let tracker_model_route =
        resolved_model_route(&effective_sampling_config, &effective_model_id, &ctx);
    let initial_child_tokens = xai_chat_state::estimate_conversation_tokens(&forked_conversation);
    let model_entry = crate::agent::config::find_model_by_id(
        &ctx.available_models,
        effective_model_id.0.as_ref(),
    );
    let model_has_own_creds = model_entry.is_some_and(|entry| entry.has_own_credentials());
    // Credential provenance belongs to the fully resolved sampler, not the
    // parent's ACP auth method. A Codex model can be selected from an xAI
    // session (and vice versa), so consulting only `auth_method_id` here can
    // make a Codex OAuth child look like xAI API-key auth and drop its live
    // refresh resolver.
    let inherited_auth_type =
        crate::agent::config::resolve_chat_state_auth_type_for_sampling_config(
            &effective_sampling_config,
            ctx.auth_manager
                .current_or_expired()
                .as_ref()
                .map(|auth| auth.key.as_str()),
            subagent_auth_type(model_entry, &ctx.auth_method_id),
        );
    let credentials = xai_chat_state::Credentials {
        api_key: effective_sampling_config.api_key.clone(),
        auth_type: inherited_auth_type,
        alpha_test_key: ctx.alpha_test_key.clone(),
        client_version: effective_sampling_config.client_version.clone(),
    };
    xai_grok_telemetry::unified_log::info(
        "subagent spawn credentials",
        None,
        Some(serde_json::json!(
            { "subagent_id" : & request.id, "subagent_type" : & request
            .subagent_type, "effective_model" : effective_model_id.0.as_ref(),
            "effective_model_raw" : & effective_sampling_config.model, "base_url" : &
            effective_sampling_config.base_url, "effective_auth" :
            sampling_auth_log_metadata(& effective_sampling_config), "auth_type" : format!("{:?}",
            inherited_auth_type), "model_has_own_creds" : model_has_own_creds,
            "auth_method_id" : ctx.auth_method_id.0.as_ref(), "parent_model" : ctx
            .model_id.0.as_ref(), "parent_auth" : sampling_auth_log_metadata(& ctx
            .sampling_config), "context_window" : effective_sampling_config
            .context_window, }
        )),
    );
    let attribution_callback: Option<xai_grok_sampler::SharedAttributionCallback> =
        effective_sampling_config.attribution_callback.clone();
    let agent_memory_scope = definition.memory;
    let agent_name_for_memory = definition.name.clone();
    let is_plugin_agent = definition.plugin_name.is_some();
    let yolo_policy_block = xai_grok_workspace::permission::resolution::yolo_disabled_by_policy();
    let agent_permission_mode = resolve_subagent_permission_mode(
        definition.permission_mode.clone(),
        is_plugin_agent,
        yolo_policy_block,
    );
    if agent_permission_mode != definition.permission_mode {
        if is_plugin_agent {
            tracing::warn!(
                agent = %definition.name,
                plugin = ?definition.plugin_name,
                "ignoring permissionMode on plugin agent (not supported for security)"
            );
        } else {
            tracing::warn!(
                agent = %definition.name,
                "ignoring subagent permissionMode=bypassPermissions: always-approve disabled by managed policy"
            );
        }
    }
    if let Some(scope) = agent_memory_scope {
        let memory_tools: Vec<xai_grok_tools::registry::types::ToolConfig> = vec![
            (&grok_build::ReadFileTool).into(),
            (&grok_build::SearchReplaceTool).into(),
            (&opencode::OpenCodeWriteTool).into(),
        ];
        for tc in memory_tools {
            if !definition.tool_config.tools.iter().any(|t| t.id == tc.id) {
                definition.tool_config.tools.push(tc);
            }
        }
        let resolved_mem = scope.resolve_dir(&agent_name_for_memory, &ctx.parent_cwd);
        let memory_dir = &resolved_mem.path;
        let memory_md = memory_dir.join("MEMORY.md");
        if memory_md.is_file()
            && let Ok(content) = std::fs::read_to_string(&memory_md)
        {
            const MAX_LINES: usize = 200;
            const MAX_BYTES: usize = 25 * 1024;
            let truncated: String = content
                .lines()
                .take(MAX_LINES)
                .collect::<Vec<_>>()
                .join("\n");
            let truncated =
                xai_grok_tools::util::truncate::truncate_str(&truncated, MAX_BYTES).to_string();
            if !truncated.is_empty() {
                let injection = format!(
                    "\n\n<agent-memory>\nMemory directory: {}\n\n{truncated}\n</agent-memory>",
                    memory_dir.display()
                );
                definition.prompt_body =
                    Some(definition.prompt_body.unwrap_or_default() + injection.as_str());
            }
        }
    }
    let is_plugin_agent = definition.plugin_name.is_some();
    if let Some(ref hooks_config) = definition.hooks {
        if is_plugin_agent {
            tracing::warn!(
                agent = %definition.name,
                plugin = ?definition.plugin_name,
                "ignoring hooks on plugin agent (not supported for security)"
            );
        } else if !crate::agent::folder_trust::agent_inline_hooks_allowed(definition.scope, || {
            crate::agent::folder_trust::project_scope_allowed(&ctx.parent_cwd)
        }) {
            tracing::warn!(
                agent = %definition.name,
                "ignoring hooks on untrusted project agent (folder not trusted; re-run with --trust)"
            );
        } else {
            let hooks_val = hooks_config.as_value();
            let (specs, errors) = xai_grok_hooks::config::parse_hooks_from_value_with_dir(
                &hooks_val,
                &format!("agent:{}", definition.name),
                &ctx.parent_cwd,
            );
            for e in &errors {
                tracing::warn!(agent = %definition.name, error = ?e, "agent hook parse error");
            }
            if !specs.is_empty() {
                let specs: Vec<_> = specs
                    .into_iter()
                    .map(|mut s| {
                        if s.event == xai_grok_hooks::event::HookEventName::Stop {
                            s.event = xai_grok_hooks::event::HookEventName::SubagentStop;
                        }
                        s
                    })
                    .collect();
                let mut registry = ctx
                    .hook_registry
                    .as_ref()
                    .map(|r| (**r).clone())
                    .unwrap_or_default();
                registry.append_specs(specs);
                ctx.hook_registry = Some(std::sync::Arc::new(registry));
            }
        }
    }
    let agent_mcp_servers = crate::session::agent_mcp::materialize_agent_mcp_servers(
        &definition,
        &ctx.parent_mcp_configs,
        &ctx.parent_cwd,
    );
    let parent_mcp_pool =
        resolve_inherited_mcp_pool(ctx.parent_mcp_pool.take(), &definition.mcp_inheritance);
    let mcp_inherited_count = parent_mcp_pool
        .as_ref()
        .map(|p| p.len() as u32)
        .unwrap_or(0);
    if mcp_inherited_count > 0 {
        tracing::info!(
            subagent_id = %request.id,
            mcp_count = mcp_inherited_count,
            "Subagent inherited MCP servers from parent pool"
        );
    }
    let inherit_skills = definition.inherit_skills;
    let definition_background = definition.background.unwrap_or(false);
    if inherit_skills && ctx.parent_skills.is_none() {
        let parent_cwd_str = ctx.parent_cwd.to_string_lossy().to_string();
        ctx.parent_skills = Some(
            xai_grok_agent::prompt::skills::list_skills_with_plugins(
                Some(&parent_cwd_str),
                &ctx.parent_skills_config,
                ctx.plugin_registry.as_deref(),
                ctx.parent_compat,
            )
            .await,
        );
    }
    let skills_inherited_count = if inherit_skills {
        ctx.parent_skills
            .as_ref()
            .map(|s| s.len() as u32)
            .unwrap_or(0)
    } else {
        0
    };
    if skills_inherited_count > 0 {
        tracing::info!(
            subagent_id = %request.id,
            skills_count = skills_inherited_count,
            "Subagent inherited skills from parent"
        );
    }
    let mcp_owned_count = agent_mcp_servers.len() as u32;
    xai_grok_telemetry::session_ctx::log_event(xai_grok_telemetry::events::SubagentLaunched {
        subagent_id: request.id.clone(),
        parent_session_id: request.parent_session_id.clone(),
        subagent_type: request.subagent_type.clone(),
        owner: telemetry_owner_kind(&request),
        model_selection: match request.runtime_overrides.model_override_provenance {
            ModelOverrideProvenance::Tool { selection } => {
                Some(selection_telemetry_kind(selection))
            }
            ModelOverrideProvenance::Harness => None,
        },
        workflow_run_id: request.owner.workflow_run_id().map(str::to_string),
        queued_ms: queued_for.map(|queued| u64::try_from(queued.as_millis()).unwrap_or(u64::MAX)),
        session_running: u32::try_from(session_running).unwrap_or(u32::MAX),
        persona: request.runtime_overrides.persona.clone(),
        fork_context: matches!(context_source, InitialContextSource::Forked),
        resume_from: request.resume_from.clone(),
        isolated_worktree: worktree_path.is_some(),
        mcp_inherited_count,
        mcp_owned_count,
        skills_inherited_count,
    });
    let subagent_session_default_agent_profile = Some(definition.name.clone());
    let subagent_model_id = effective_sampling_config.model.clone();
    let _ = persistence
        .tx
        .send(crate::session::persistence::PersistenceMsg::CurrentModel {
            model_id: effective_model_id.clone(),
            provider: effective_sampling_config.provider,
            agent: crate::session::persistence::PersistedAgent::from(&definition),
            reasoning_effort: Some(effective_sampling_config.reasoning_effort),
            context_window: None,
            resolved_tool_policy: None,
        });
    let parent_surface_snapshot = (verbatim_mirror_fork && !request.owner.is_workflow())
        .then(|| ctx.parent_tool_snapshot.clone())
        .flatten();
    let forked_tool_override = parent_surface_snapshot
        .as_ref()
        .map(|snapshot| snapshot.function_tools.clone());
    let resolved_tool_policy_override = parent_surface_snapshot
        .as_ref()
        .and_then(|snapshot| snapshot.resolved_policy);
    let tool_mode_preference = ctx
        .agent_config
        .as_ref()
        .and_then(|config| config.ui.code_mode);
    let scheduler_status_tx = request
        .swarm
        .as_ref()
        .and_then(|swarm| swarm.status_tx.clone());
    let (child_status_tx, child_status_rx) = if scheduler_status_tx.is_some() {
        let (tx, rx) = mpsc::unbounded_channel();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let session_bootstrap_started = std::time::Instant::now();
    let spawn_prepare_ms = start.elapsed().as_millis() as u64;
    let spawn_result = session::spawn_session_on_thread(
        child_session_info,
        // v1: cross-session identity belongs to root sessions; subagent
        // sessions run bus-less (tools report the bus as disabled).
        crate::session_bus::SessionBusClient::disabled(),
        gateway.clone(),
        effective_sampling_config,
        credentials,
        crate::agent::auth_method::new_shared_auth_method_id(Some(ctx.auth_method_id.clone())),
        Some(ctx.auth_manager.clone()),
        attribution_callback,
        tool_ctx,
        agent_mcp_servers,
        vec![],
        Default::default(),
        parent_mcp_pool,
        Vec::new(),
        true,
        false,
        None,
        persistence,
        forked_conversation,
        None,
        None,
        initial_child_tokens,
        crate::session::StartupHints {
            inherited_prefix_len: Some(inherited_prefix_len),
            is_subagent: true,
            non_interactive: ctx.parent_non_interactive,
            parent_session_id: Some(ctx.parent_session_id.clone()),
            subagent_type: Some(request.subagent_type.clone()),
            preserve_inherited_system: verbatim_mirror_fork,
            parent_cwd: Some(ctx.parent_cwd.clone()),
            // Verbatim forks inherit the parent's cache identity. Resume
            // copies already wrote that key into the child's summary, so
            // restore it here instead of minting the new child session id.
            cache_affinity_id: if verbatim_mirror_fork {
                Some(super::parent_prompt_cache_affinity(&ctx))
            } else {
                crate::session::persistence::cache_affinity_from_session_dir(&child_session_dir)
            },
            subagent_status_tx: child_status_tx,
            multi_agent_policy_enabled: Some(multi_agent_policy_enabled),
            ..Default::default()
        },
        xai_grok_workspace::permission::ClientType::Generic,
        ctx.resolve_auto_compact_threshold_percent(&subagent_model_id),
        xai_grok_agent::DEFAULT_SYSTEM_PROMPT_LABEL.to_string(),
        xai_chat_state::CompactionMode::Summary,
        ctx.resolve_compaction_verbatim_input(),
        ctx.resolve_long_reasoning_reminder(),
        ctx.resolve_compaction_tool_choice(),
        false,
        ctx.agent_config
            .as_ref()
            .is_none_or(|config| config.is_remote_compaction_v2_enabled()),
        None,
        None,
        std::sync::Arc::new(parking_lot::Mutex::new(
            xai_grok_workspace::file_system::CodebaseIndexManager::new(),
        )),
        false,
        subagent_fs_watch,
        None,
        None,
        None,
        None,
        false,
        false,
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
        definition,
        tool_mode_preference,
        resolved_tool_policy_override,
        true,
        subagent_session_default_agent_profile,
        if inherit_skills {
            ctx.parent_skills_config.clone()
        } else {
            xai_grok_agent::prompt::skills::SkillsConfig::default()
        },
        if inherit_skills {
            ctx.parent_skills.take()
        } else {
            None
        },
        ctx.parent_compat,
        false,
        None,
        None,
        None,
        Vec::new(),
        None,
        if verbatim_mirror_fork {
            None
        } else if let Some(scope) = agent_memory_scope {
            ctx.memory_config.as_ref().map(|mc| {
                let mut c = mc.clone();
                let resolved = scope.resolve_dir(&agent_name_for_memory, &ctx.parent_cwd);
                c.enabled = true;
                c.root_dir_override = Some(resolved.path);
                c.flat_memory_root = resolved.is_project_scoped;
                c
            })
        } else {
            ctx.memory_config.clone()
        },
        false,
        Default::default(),
        ctx.managed_mcp_state.clone(),
        ctx.managed_mcp_proxy_base_url.clone(),
        effective_model_id,
        ctx.yolo_mode
            || matches!(
                agent_permission_mode,
                xai_grok_agent::config::PermissionMode::BypassPermissions
            ),
        false,
        false,
        None,
        ctx.inference_idle_timeout_secs,
        None,
        ctx.web_search_config.clone(),
        ctx.web_fetch_config.clone(),
        ctx.image_gen_config.clone(),
        ctx.video_gen_config.clone(),
        ctx.app_builder_deployer_config.clone(),
        ctx.write_file_enabled,
        ctx.goal_enabled,
        ctx.background_workflows_enabled,
        true,
        ctx.subagents_max_depth,
        ctx.workflow_max_concurrent_agents,
        ctx.ask_user_question_enabled,
        ctx.client_hooks.clone(),
        None,
        std::collections::HashMap::new(),
        Vec::new(),
        xai_grok_agent::prompt::context::PromptAudience::Subagent,
        effective_runtime.role_prompt.clone(),
        None,
        ctx.disable_web_search,
        ctx.backend_tools_enabled,
        ctx.respect_gitignore,
        ctx.path_not_found_hints,
        ctx.resolve_tool_params_json(),
        ctx.plugin_registry.clone(),
        None,
        ctx.models_manager.clone(),
        parent_traceparent,
        ctx.permission_handle.clone(),
        ctx.api_key_provider.clone(),
        ctx.image_description_model.clone(),
        ctx.hook_registry.clone(),
        ctx.workspace_ops.clone(),
        vec![],
        ctx.todo_gate,
        std::mem::take(&mut ctx.remote_settings),
        std::mem::take(&mut ctx.laziness_debug_log),
        ctx.parent_terminal_backend.clone(),
        if request.owner.is_workflow() {
            None
        } else {
            ctx.parent_scheduler_handle.clone()
        },
        subagent_max_turns,
        forked_tool_override,
        // Upstream passes `ctx.feature(Feature::SubagentModelInheritance)`;
        // the fork-idiom resolver carries the same env > config > remote >
        // default(false) tiers. `false` = not a chat-kind session.
        // (Upstream's `spawn_ctx` spawn-timer arg is dropped: the fork has
        // no spawn-phase telemetry infra to attach here.)
        ctx.resolve_subagent_model_inheritance(),
        false,
        ctx.sampling_gate.clone(),
    )
    .await;
    let session_bootstrap_ms = session_bootstrap_started.elapsed().as_millis() as u64;
    let session_ready_at = std::time::Instant::now();
    let (child_handle, mut permission_rx, _system_prompt, child_thread) = match spawn_result {
        Ok(r) => {
            worktree_cleanup_guard.disarm();
            r
        }
        Err(e) => {
            let msg = format!("Failed to spawn child session: {e}");
            let result = fail_subagent(
                &msg,
                &subagent_id,
                &child_session_id,
                &subagent_meta_dir,
                start.elapsed().as_millis() as u64,
                &gcs_upload_ctx,
            );
            worktree_cleanup_guard.cleanup_now().await;
            return child_run_output(result, completion_data, None);
        }
    };
    let (receipt_sink, receipt_stream) = mpsc::channel(ACTIVE_MESSAGE_RECEIPT_CAPACITY);
    let receipt_drain = PromptTurnReceiptDrain::start(
        receipt_stream,
        child_handle.cmd_tx.clone(),
        cancel_token.clone(),
    );
    let (prompt_ready, prompt_ready_rx) = oneshot::channel();
    let mut attempt = Box::pin(run_one_turn_attempt(OneTurnAttemptInput {
        child_handle: &child_handle,
        request: &request,
        child_session_id: child_session_id.0.as_ref(),
        worktree_path: worktree_path.as_deref(),
        task_prompt_text: &task_prompt_text,
        prompt_origin,
        inherited_tool_overrides: ctx.inherited_tool_overrides.clone(),
        gcs_bucket_url: child_gcs_bucket_url.as_deref(),
        gcs_upload_method: child_gcs_upload_method.as_ref(),
        cancel_token: cancel_token.clone(),
        child_run_started_at: start,
        prompt_ready: Some(prompt_ready),
    }));
    let readiness = wait_initial_child_prompt_readiness(
        cancel_token.cancelled(),
        prompt_ready_rx,
        &mut attempt,
        std::time::Duration::from_secs(30),
    )
    .await;
    let admission_timed_out = matches!(&readiness, InitialChildPromptReadiness::TimedOut);
    let ready_to_first_turn_ms = session_ready_at.elapsed().as_millis() as u64;
    let mut completed_before_ack = None;
    let promoted = match readiness {
        InitialChildPromptReadiness::Admitted => {
            reporter
                .started(StartedChild {
                    child_session_id: child_session_id.0.to_string(),
                    persona: effective_runtime.persona.clone(),
                    resumed_from: request.resume_from.clone(),
                    child_cwd: tracker_child_cwd,
                    worktree_path: worktree_path
                        .as_ref()
                        .map(|path| path.to_string_lossy().into_owned()),
                    effective_model_id: tracker_model_id.clone(),
                    definition_background,
                    control: ShellChildRuntime::Native(NativeChildRuntime {
                        child_handle: child_handle.clone(),
                        _child_thread: None,
                        provider: tracker_provider,
                        api_backend: tracker_backend,
                        native_agent_protocol,
                        receipt_sink,
                        active_message_telemetry: ctx.active_message_telemetry.clone(),
                    }),
                })
                .await
        }
        InitialChildPromptReadiness::AttemptCompleted(outcome) => {
            drop(receipt_sink);
            completed_before_ack = Some(outcome);
            false
        }
        InitialChildPromptReadiness::Cancelled | InitialChildPromptReadiness::TimedOut => {
            drop(receipt_sink);
            false
        }
    };
    if !promoted && completed_before_ack.is_none() {
        super::prompt_turn_receipt::cancel_shell_child_turn(&child_handle.cmd_tx);
        let _ = child_handle.cmd_tx.send(SessionCommand::Shutdown(
            crate::session::ShutdownKind::CancelRunningTurn,
        ));
        let exited = super::child_runtime::await_session_thread_exit(
            &child_thread,
            super::child_runtime::UNPROMOTED_SESSION_EXIT_TIMEOUT,
        )
        .await;
        if exited {
            ctx.workspace_ops
                .end_local_session(child_session_id.0.as_ref());
        }
        let mut result = cancel_pending_shell_child(
            &child_handle.cmd_tx,
            &subagent_id,
            &child_session_id,
            &subagent_meta_dir,
            worktree_path.as_deref(),
            worktree_freshly_created && exited,
            start.elapsed().as_millis() as u64,
            &gcs_upload_ctx,
        )
        .await;
        if admission_timed_out {
            result.cancelled = false;
            result.error = Some("Subagent initial prompt admission timed out".to_string());
            persist_subagent_completion(&subagent_meta_dir, &result, &gcs_upload_ctx);
        }
        return child_run_output(result, completion_data, None);
    }
    let _child_thread = child_thread;
    // Fork delta: agent_swarm children stream provider/rate-limit status to
    // the swarm scheduler once promoted to active.
    if let (Some(status_rx), Some(status_tx)) = (child_status_rx, scheduler_status_tx) {
        spawn_swarm_status_relay(
            status_rx,
            status_tx,
            gateway.clone(),
            ctx.parent_session_id.clone(),
            child_session_id.0.to_string(),
            ctx.parent_cmd_tx.clone(),
        );
    }
    spawn_progress_publisher(
        child_handle.signals_handle.clone(),
        gateway.clone(),
        ctx.parent_session_id.clone(),
        request.id.clone(),
        child_session_id.0.to_string(),
        start,
        cancel_token.clone(),
        goal_tick_cmd_tx(ctx.goal_enabled, ctx.parent_cmd_tx.as_ref()),
    );
    let attempt = match completed_before_ack {
        Some(outcome) => outcome,
        None => attempt.as_mut().await,
    };
    let OneTurnAttemptOutcome {
        mut result,
        trace,
        mut cancellation_may_hide_usage,
    } = attempt;
    let OneTurnTraceCapture {
        before_copy_rx,
        mut child_prompt_id,
        turn_started_at,
        mut turn_token_totals,
    } = trace;
    let admission = if promoted && !reporter.finalizing().await {
        AdmissionSettlement::Uncertain
    } else {
        AdmissionSettlement::Settled
    };
    let settlement = receipt_drain.settle(admission).await;
    let mut final_receipt = None;
    let mut final_receipt_telemetry = None;
    if let Some(FinalPromptTurnReceipt {
        prompt_id,
        outcome,
        telemetry,
    }) = settlement.final_receipt
    {
        child_prompt_id = prompt_id;
        final_receipt_telemetry = telemetry;
        if let PromptTurnReceiptOutcome::Settled(receipt) = outcome {
            final_receipt = Some(*receipt);
        }
    }
    if let Some(Ok(Ok(crate::session::commands::PromptTurnOk {
        turn_snapshot: Some(snapshot),
        ..
    }))) = final_receipt.as_ref()
    {
        turn_token_totals = Some((
            snapshot.turn_input_tokens,
            snapshot.turn_cached_input_tokens,
            snapshot.turn_output_tokens,
        ));
    }
    let final_text = if final_receipt.is_some() {
        child_actor_query(
            "trailing_assistant_report",
            child_handle
                .chat_state_handle
                .get_trailing_assistant_report(),
            None,
        )
        .await
        .unwrap_or_default()
    } else {
        result.output.to_string()
    };
    let reduced = reduce_prompt_turn_settlement(PromptTurnSettlementInput {
        result,
        disposition: settlement.disposition,
        final_receipt,
        final_text,
        was_cancelled: cancel_token.is_cancelled(),
    });
    result = reduced.result;
    cancellation_may_hide_usage |= reduced.cancellation_may_hide_usage;
    crate::session::telemetry::record_settlement(
        final_receipt_telemetry,
        reduced.settlement_status,
        !ctx.auth_manager
            .current_or_expired()
            .is_some_and(|auth| auth.is_zdr_team()),
    )
    .await;
    let (tool_calls, turns) = signals_snapshot_counts(&child_handle).await;
    result.tool_calls = tool_calls;
    result.turns = turns;
    result.duration_ms = start.elapsed().as_millis() as u64;
    if let Some(trace_gcs_config) = gcs_upload_ctx.upload_method.as_ref().map(|method| {
        crate::session::repo_changes::TraceExportConfig {
            bucket_url: gcs_upload_ctx.bucket_url.clone(),
            service_account_key: None,
            prefix_dir: None,
            gcs_prefix: Some(format!("{}/turn_0", child_session_id.0)),
            absolute_paths: false,
            archive_name_override: None,
            upload_method: method.clone(),
        }
    }) {
        let (copy_tx, session_copy_rx) = tokio::sync::oneshot::channel();
        let _ = child_handle.cmd_tx.send(SessionCommand::CopyFile {
            respond_to: copy_tx,
        });
        let turn_messages: Option<xai_chat_state::TurnCapture> = {
            let (tx, rx) = tokio::sync::oneshot::channel();
            if child_handle
                .cmd_tx
                .send(SessionCommand::TakeTurnMessages { respond_to: tx })
                .is_ok()
            {
                rx.await.ok().flatten()
            } else {
                None
            }
        };
        let streaming_partial = crate::upload::turn::take_streaming_partial(
            &child_handle.cmd_tx,
            child_prompt_id.clone(),
            result.success,
            gcs_upload_ctx.model_id.clone(),
        )
        .await
        .map(|mut cap| {
            cap.reason = Some(if result.cancelled {
                "subagent_cancel".to_string()
            } else {
                "subagent_non_completed".to_string()
            });
            cap
        });
        let mut permission_events = Vec::new();
        while let Ok(event) = permission_rx.try_recv() {
            permission_events.push(event);
        }
        let trace_ctx = PromptTraceContext {
            gcs_config: trace_gcs_config,
            session_info: child_handle.info.clone(),
            turn_number: 0,
            session_handle: child_handle.clone(),
            session_registry_enabled: false,
            upload_queue: None,
            artifact_tracker: crate::upload::manifest::new_artifact_tracker(),
            auth_manager: ctx.auth_manager.clone(),
        };
        let session_dir = crate::session::persistence::session_dir(&child_handle.info);
        if let Ok(prompt_bytes) = std::fs::read(session_dir.join("system_prompt.txt")) {
            let gcs_path = format!("{}/system_prompt.txt", child_session_id.0);
            crate::upload::trace::upload_trace_artifact(
                &trace_ctx,
                &prompt_bytes,
                &gcs_path,
                "text/plain",
                "system_prompt",
            )
            .await;
        }
        if let Ok(ctx_bytes) = std::fs::read(session_dir.join("prompt_context.json")) {
            let gcs_path = format!("{}/prompt_context.json", child_session_id.0);
            crate::upload::trace::upload_trace_artifact(
                &trace_ctx,
                &ctx_bytes,
                &gcs_path,
                "application/json",
                "prompt_context",
            )
            .await;
        }
        upload_session_state(
            &trace_ctx,
            "before",
            before_copy_rx,
            crate::upload::turn::UploadWait::Confirm,
        )
        .await;
        let subagent_auth = ctx.auth_manager.current();
        let metadata = PromptMetadata {
            schema_version: GCS_SCHEMA_VERSION.to_string(),
            session_id: child_session_id.0.to_string(),
            turn_number: 0,
            request_id: child_prompt_id.clone(),
            turn_started_at: turn_started_at.clone(),
            repo_root: None,
            remote_url: None,
            user_id: subagent_auth.as_ref().map(|a| a.user_id.clone()),
            user_email: subagent_auth.as_ref().and_then(|a| a.email.clone()),
            team_id: subagent_auth.as_ref().and_then(|a| a.team_id.clone()),
            client_source: Some("subagent".to_string()),
            client_version: ctx.sampling_config.client_version.clone(),
            model: gcs_upload_ctx.model_id.clone().unwrap_or_default(),
            reasoning_effort: child_handle
                .reasoning_effort
                .map(|e| e.as_str().to_string()),
            experiment_id: None,
            host_os: std::env::consts::OS.to_string(),
            host_arch: std::env::consts::ARCH.to_string(),
            prompt_has_image: Some(false),
            prompt_was_truncated: Some(false),
            prompt_verbatim: Some(true),
            cwd: Some(child_handle.info.cwd.clone()),
            agent_type: Some(request.subagent_type.clone()),
            shell_version: Some(xai_grok_version::version().to_string()),
            workspace_type: None,
            sandbox: local_sandbox_telemetry(),
        };
        upload_metadata(&trace_ctx, metadata).await;
        let resolved_model = child_handle
            .get_model_metadata()
            .await
            .resolved_model_id
            .or_else(|| gcs_upload_ctx.model_id.clone());
        let turn_result_meta = TurnResultMetadata {
            schema_version: "1",
            request_id: child_prompt_id,
            completed: result.success,
            stop_reason: None,
            total_tokens: None,
            input_tokens: turn_token_totals.map(|t| t.0),
            cached_input_tokens: turn_token_totals.map(|t| t.1),
            output_tokens: turn_token_totals.map(|t| t.2),
            error: result.error.clone(),
            finished_at: chrono::Utc::now().to_rfc3339(),
            signals: None,
            turn_delta: None,
            start_prompt_mode: Some(crate::session::plan_mode::PromptMode::Agent.to_string()),
            end_prompt_mode: Some(crate::session::plan_mode::PromptMode::Agent.to_string()),
            resolved_model,
            subagents_spawned: vec![],
        };
        upload_turn_result(
            &trace_ctx,
            &turn_result_meta,
            crate::upload::turn::UploadWait::Confirm,
        )
        .await;
        match complete_prompt_trace(
            trace_ctx,
            permission_events,
            session_copy_rx,
            turn_messages,
            streaming_partial,
            crate::upload::turn::UploadWait::Confirm,
        )
        .await
        {
            Ok(_) => {
                tracing::debug!(
                    subagent_id = %request.id,
                    child_session_id = %child_session_id.0,
                    "Subagent trace artifacts uploaded"
                );
            }
            Err(e) => {
                tracing::warn!(
                    subagent_id = %request.id,
                    error = %e,
                    "Subagent trace upload failed (non-fatal)"
                );
            }
        }
    }
    let final_status = result.status().to_string();
    let snapshot_dispose_enabled = ctx.resolve_subagent_worktree_snapshot_enabled();
    let telemetry_tokens = if result.tool_calls > 0 || result.success {
        child_actor_query(
            "total_tokens",
            child_handle.chat_state_handle.get_total_tokens(),
            0,
        )
        .await
    } else {
        0
    };
    completion_data.telemetry_tokens = telemetry_tokens;
    let fold_acked = capture_and_fold_one_turn_usage(
        &mut result,
        OneTurnUsageInput {
            child_handle: &child_handle,
            task_budget_usage: task_output_budget.as_ref().map(|budget| budget.usage()),
            cancellation_may_hide_usage,
            parent_cmd_tx: ctx.parent_cmd_tx.as_ref(),
            parent_prompt_id: request.parent_prompt_id.as_deref(),
        },
    )
    .await;
    if !fold_acked {
        tracing::warn!(
            subagent_id = %request.id,
            parent_prompt_id = ?request.parent_prompt_id,
            "subagent usage not applied; parent bill marked incomplete"
        );
        let sticky_prompt = request.parent_prompt_id.clone();
        let marked_by_parent = if let Some(cmd_tx) = ctx.parent_cmd_tx.as_ref() {
            let (respond_to, ack) = tokio::sync::oneshot::channel();
            if cmd_tx
                .send(
                    crate::session::commands::SessionCommand::MarkSubagentUsageNotApplied {
                        parent_prompt_id: sticky_prompt.clone(),
                        respond_to,
                    },
                )
                .is_ok()
            {
                tokio::time::timeout(std::time::Duration::from_secs(30), ack)
                    .await
                    .is_ok_and(|result| result.is_ok())
            } else {
                false
            }
        } else {
            false
        };
        if !marked_by_parent && let Some(pid) = sticky_prompt {
            let (respond_to, ack) = tokio::sync::oneshot::channel();
            if ctx
                .subagent_event_tx
                .send(SubagentEvent::MarkUsageNotApplied(
                    SubagentMarkUsageNotAppliedRequest {
                        parent_session_id: ctx.parent_session_id.clone(),
                        prompt_id: pid,
                        respond_to,
                    },
                ))
                .is_ok()
            {
                let _ = tokio::time::timeout(std::time::Duration::from_secs(30), ack).await;
            }
        }
    }
    completion_data.set_persisted_output_dir(persist_subagent_output(&subagent_meta_dir, &result));
    persist_subagent_completion(&subagent_meta_dir, &result, &gcs_upload_ctx);
    let outcome = if result.success {
        xai_grok_telemetry::events::Outcome::Completed
    } else if result.cancelled {
        xai_grok_telemetry::events::Outcome::Cancelled
    } else {
        xai_grok_telemetry::events::Outcome::Error
    };
    xai_grok_telemetry::session_ctx::log_event(xai_grok_telemetry::events::SubagentCompleted {
        subagent_id: request.id.clone(),
        parent_session_id: request.parent_session_id.clone(),
        owner: telemetry_owner_kind(&request),
        workflow_run_id: request.owner.workflow_run_id().map(str::to_string),
        outcome,
        queue_wait_ms: queued_for.map(|queued| queued.as_millis() as u64),
        spawn_prepare_ms: Some(spawn_prepare_ms),
        session_bootstrap_ms: Some(session_bootstrap_ms),
        agent_build_ms: None,
        tool_setup_ms: None,
        ready_to_first_turn_ms: Some(ready_to_first_turn_ms),
        duration_ms: result.duration_ms,
        tool_calls: result.tool_calls,
        tokens_used: if telemetry_tokens > 0 {
            Some(telemetry_tokens)
        } else {
            None
        },
    });
    match (
        &ctx.parent_terminal_backend,
        &ctx.parent_notification_handle,
    ) {
        (Some(parent_tb), Some(parent_notif_handle)) => {
            if !request.surface_completion {
                let tasks = match tokio::time::timeout(
                    std::time::Duration::from_secs(30),
                    parent_tb.list_tasks(),
                )
                .await
                {
                    Ok(tasks) => tasks,
                    Err(_) => {
                        completion_data.background_delivery_error =
                            Some("timed out listing child background tasks".to_owned());
                        Vec::new()
                    }
                };
                let reparented_task_ids: Vec<String> = tasks
                    .into_iter()
                    .filter(|t| {
                        !t.completed && t.owner_session_id.as_deref() == Some(&*child_session_id.0)
                    })
                    .map(|t| t.task_id)
                    .collect();
                if !reparented_task_ids.is_empty()
                    && let Some(cmd_tx) = ctx.parent_cmd_tx.as_ref()
                {
                    let _ = cmd_tx.send(SessionCommand::RecordGoalTurnTaskIds {
                        task_ids: reparented_task_ids,
                    });
                }
            }
            let parent_backend_weak = std::sync::Arc::downgrade(parent_tb);
            // Keep the child outstanding until every still-live task has been
            // registered with the parent client. This scope is independent of
            // whichever parent turn happens to be active at child completion.
            let delivery_scope = xai_grok_tools::notification::BackgroundDeliveryScope::new();
            let scoped_parent =
                parent_notif_handle.with_delivery_scope(Some(delivery_scope.clone()));
            let reparent = tokio::time::timeout(
                std::time::Duration::from_secs(30),
                parent_tb.reparent_notifications(
                    &child_session_id.0,
                    &ctx.parent_session_id,
                    scoped_parent,
                    parent_backend_weak,
                ),
            )
            .await;
            match reparent {
                Ok(Ok(())) => {}
                Ok(Err(error)) => completion_data.background_delivery_error = Some(error),
                Err(_) => {
                    completion_data.background_delivery_error =
                        Some("timed out reparenting child background tasks".to_owned());
                }
            }
            if let Err(error) = delivery_scope
                .wait_bounded(std::time::Duration::from_secs(30))
                .await
            {
                tracing::error!(subagent_id = %request.id, %error, "could not deliver reparented task starts");
                // Carry uncertainty on completion, so it cannot race behind
                // that event and cause a successful headless exit.
                completion_data.background_delivery_error = Some(error);
            }
        }
        (Some(_), None) | (None, Some(_)) => {
            tracing::warn!(
                child_session_id = %child_session_id.0,
                parent_session_id = %ctx.parent_session_id,
                has_terminal_backend = ctx.parent_terminal_backend.is_some(),
                has_notification_handle = ctx.parent_notification_handle.is_some(),
                "skipping reparent_notifications: parent_terminal_backend and \
                 parent_notification_handle must both be Some"
            );
        }
        (None, None) => {}
    }
    let _ = child_handle.cmd_tx.send(SessionCommand::Shutdown(
        crate::session::ShutdownKind::Graceful,
    ));
    let child_exited = super::child_runtime::await_session_thread_exit(
        &_child_thread,
        super::child_runtime::UNPROMOTED_SESSION_EXIT_TIMEOUT,
    )
    .await;
    if child_exited {
        ctx.workspace_ops
            .end_local_session(child_session_id.0.as_ref());
    }
    let mut disposed_snapshot_ref: Option<String> = None;
    let mut worktree_removed = false;
    if let Some(ref wt_path) = worktree_path {
        if snapshot_dispose_enabled && child_exited {
            let ref_name = format!("refs/open-grok/subagents/{}", request.id);
            let source_repo = resolve_subagent_source_repo(&ctx);
            match crate::session::worktree::snapshot_subagent_worktree(
                wt_path,
                &source_repo,
                &ref_name,
            )
            .await
            {
                Ok(snapshot_ref) => {
                    let persisted = update_subagent_meta_snapshot_ref(
                        &subagent_meta_dir,
                        &snapshot_ref,
                        &final_status,
                    );
                    if persisted {
                        disposed_snapshot_ref = Some(snapshot_ref);
                        match crate::session::worktree::remove_subagent_worktree(wt_path).await {
                            Ok(()) => {
                                worktree_removed = true;
                                tracing::info!(
                                    subagent_id = %request.id,
                                    worktree_path = %wt_path.display(),
                                    "snapshotted and removed subagent worktree"
                                );
                            }
                            Err(e) => {
                                tracing::warn!(
                                    subagent_id = %request.id,
                                    worktree_path = %wt_path.display(),
                                    error = %e,
                                    "snapshotted subagent worktree but removal failed; ref persisted for resume"
                                )
                            }
                        }
                    } else {
                        tracing::warn!(
                            subagent_id = %request.id,
                            worktree_path = %wt_path.display(),
                            "snapshot_ref not persisted; preserving worktree for resume"
                        );
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        subagent_id = %request.id,
                        worktree_path = %wt_path.display(),
                        error = %e,
                        "Failed to snapshot subagent worktree; preserving for review"
                    );
                }
            }
        } else {
            tracing::info!(
                subagent_id = %request.id,
                worktree_path = %wt_path.display(),
                "Worktree preserved for review"
            );
        }
    }
    if worktree_removed {
        result.worktree_path = None;
    }
    let success = result.success && !result.cancelled;
    let preview = crate::util::truncate(&result.output, 200);
    let level_fn = if success {
        xai_grok_telemetry::unified_log::info
    } else {
        xai_grok_telemetry::unified_log::error
    };
    level_fn(
        if success {
            "subagent completed"
        } else {
            "subagent failed"
        },
        None,
        Some(serde_json::json!({
            "subagent_id": &request.id,
            "subagent_type": &request.subagent_type,
            "effective_model": tracker_model_id,
            "success": success,
            "cancelled": result.cancelled,
            "duration_ms": result.duration_ms,
            "turns": result.turns,
            "tool_calls": result.tool_calls,
            "output_preview": preview,
            "error": &result.error,
        })),
    );
    child_run_output(result, completion_data, disposed_snapshot_ref)
}

#[cfg(test)]
mod child_provider_boundary_tests {
    use super::*;
    use crate::session::persistence::{PersistenceMsg, ProviderBoundary};
    use xai_grok_sampling_types::ModelProvider;

    #[tokio::test]
    async fn denying_child_waits_for_durable_parent_boundary() {
        let boundary = ProviderBoundary::default();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let admission = admit_child_provider(ModelProvider::Codex, &boundary, Some(&tx));
        tokio::pin!(admission);
        let respond_to = tokio::select! {
            message = rx.recv() => match message.unwrap() {
                PersistenceMsg::CloseXaiExportAndAck { respond_to } => respond_to,
                other => panic!("unexpected persistence message: {other:?}"),
            },
            result = &mut admission => panic!("child admitted before durable acknowledgement: {result:?}"),
        };
        assert!(!boundary.allows_xai_export());
        assert!(matches!(
            futures::poll!(&mut admission),
            std::task::Poll::Pending
        ));
        respond_to.send(Ok(())).unwrap();
        assert!(admission.await.is_ok());
    }

    #[tokio::test]
    async fn denying_child_fails_when_parent_boundary_cannot_be_persisted() {
        let no_sink = ProviderBoundary::default();
        assert!(
            admit_child_provider(ModelProvider::Codex, &no_sink, None)
                .await
                .is_err()
        );
        assert!(!no_sink.allows_xai_export());

        let (closed_tx, closed_rx) = mpsc::unbounded_channel();
        drop(closed_rx);
        let closed = ProviderBoundary::default();
        assert!(
            admit_child_provider(ModelProvider::Codex, &closed, Some(&closed_tx))
                .await
                .is_err()
        );
        assert!(!closed.allows_xai_export());

        for drop_ack in [false, true] {
            let boundary = ProviderBoundary::default();
            let (tx, mut rx) = mpsc::unbounded_channel();
            let writer = async {
                let PersistenceMsg::CloseXaiExportAndAck { respond_to } = rx.recv().await.unwrap()
                else {
                    panic!("expected boundary acknowledgement request");
                };
                if !drop_ack {
                    respond_to
                        .send(Err(std::io::Error::other("disk failure")))
                        .unwrap();
                }
            };
            let (_, result) = tokio::join!(
                writer,
                admit_child_provider(ModelProvider::Codex, &boundary, Some(&tx))
            );
            assert!(result.is_err());
            assert!(!boundary.allows_xai_export());
        }
    }

    #[tokio::test]
    async fn xai_child_does_not_require_a_parent_boundary_write() {
        let boundary = ProviderBoundary::default();
        assert!(
            admit_child_provider(ModelProvider::Xai, &boundary, None)
                .await
                .is_ok()
        );
        assert!(boundary.allows_xai_export());
    }

    #[tokio::test]
    async fn ephemeral_parent_closes_memory_gate_without_a_disk_writer() {
        let boundary = crate::session::persistence::PersistenceHandle::noop().provider_boundary;
        assert!(boundary.is_ephemeral());
        assert!(
            admit_child_provider(ModelProvider::Codex, &boundary, None)
                .await
                .is_ok()
        );
        assert!(!boundary.allows_xai_export());
    }
}

#[cfg(test)]
mod child_tool_policy_tests {
    use super::*;

    #[test]
    fn orchestrated_children_are_flat_even_when_ordinary_nesting_is_enabled() {
        let mut ordinary = xai_grok_agent::config::AgentDefinition::codex();
        assert!(child_has_spawn_tools(&ordinary));
        apply_resolved_child_tool_policy(&mut ordinary, None, 1, 2, false, false, "ordinary");
        assert!(
            child_has_spawn_tools(&ordinary),
            "ordinary child may retain spawn tools below configured max depth"
        );

        let mut swarm = xai_grok_agent::config::AgentDefinition::codex();
        apply_resolved_child_tool_policy(&mut swarm, None, 1, 2, true, false, "swarm");
        assert!(
            !child_has_spawn_tools(&swarm),
            "swarm child must remain flat regardless of configured max depth"
        );

        let mut workflow = xai_grok_agent::config::AgentDefinition::codex();
        apply_resolved_child_tool_policy(&mut workflow, None, 1, 2, false, true, "workflow");
        assert!(
            !child_has_spawn_tools(&workflow),
            "workflow child must remain flat regardless of configured max depth"
        );
        assert!(!child_multi_agent_policy_enabled(&swarm, true));
        assert!(!child_multi_agent_policy_enabled(&workflow, true));
        assert!(child_multi_agent_policy_enabled(&ordinary, true));
    }

    #[test]
    fn reasoning_effort_must_be_accepted_by_effective_model() {
        assert_eq!(
            validate_subagent_reasoning_effort(Some("high"), "model", |effort| {
                effort == ReasoningEffort::High
            })
            .unwrap(),
            Some(ReasoningEffort::High)
        );
        assert!(
            validate_subagent_reasoning_effort(Some("ultra"), "model", |_| false)
                .unwrap_err()
                .contains("does not accept")
        );
        assert!(
            validate_subagent_reasoning_effort(Some("invalid"), "model", |_| true)
                .unwrap_err()
                .contains("Invalid subagent reasoning_effort")
        );
    }

    #[tokio::test]
    async fn worktree_cleanup_guard_removes_owned_dir_unless_disarmed() {
        xai_test_utils::require_git!();
        use xai_test_utils::git::{git_commit_all, init_git_repo};
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        init_git_repo(&repo);
        std::fs::write(repo.join("tracked.txt"), "original").unwrap();
        git_commit_all(&repo, "initial");

        let make_wt = |name: &str| {
            let wt = dir.path().join(name);
            xai_fast_worktree::WorktreeBuilder::new(&repo, &wt)
                .standalone(true)
                .worktree_kind(xai_fast_worktree::WorktreeKind::Subagent)
                .session_id(name)
                .create()
                .unwrap();
            wt
        };

        let leaked = make_wt("leaked-wt");
        let mut guard = SubagentWorktreeCleanupGuard::new(Some(leaked.clone()));
        guard.cleanup_now().await;
        assert!(!leaked.exists(), "cleanup_now must remove the worktree dir");

        let kept = make_wt("kept-wt");
        let mut disarmed = SubagentWorktreeCleanupGuard::new(Some(kept.clone()));
        disarmed.disarm();
        drop(disarmed);
        assert!(
            kept.exists(),
            "disarmed guard must preserve the worktree dir"
        );

        // Verify Drop backstop cleans up asynchronously if not disarmed.
        let dropped_wt = make_wt("dropped-wt");
        {
            let _guard = SubagentWorktreeCleanupGuard::new(Some(dropped_wt.clone()));
        }
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while dropped_wt.exists() && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(
            !dropped_wt.exists(),
            "dropping armed SubagentWorktreeCleanupGuard must remove leaked worktree"
        );
    }
}

/// RAII cleanup guard for newly created or rehydrated subagent git worktrees.
///
/// Guarantees that early-return validation/setup errors, future cancellation,
/// or panics before child spawn completes never leak a worktree directory or
/// `.git/worktrees/*` registration.
struct SubagentWorktreeCleanupGuard {
    path: Option<PathBuf>,
}

impl SubagentWorktreeCleanupGuard {
    fn new(path: Option<PathBuf>) -> Self {
        Self { path }
    }

    fn disarm(&mut self) {
        self.path = None;
    }

    async fn cleanup_now(&mut self) {
        if let Some(path) = self.path.take() {
            Self::remove_owned_worktree(path).await;
        }
    }

    async fn remove_owned_worktree(path: PathBuf) {
        let req = xai_grok_workspace::worktree::RemoveWorktreeRequest {
            worktree_path: Some(path.to_string_lossy().into_owned()),
            id_or_path: None,
            force: true,
            dry_run: false,
        };
        if xai_grok_workspace::worktree::remove_worktree(
            &req,
            &xai_grok_workspace::worktree::BackgroundCopyContext::new(),
        )
        .await
        .is_ok()
        {
            return;
        }
        let fallback_path = path.clone();
        match tokio::task::spawn_blocking(move || {
            xai_fast_worktree::remove_worktree(&fallback_path)
        })
        .await
        {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                tracing::warn!(
                    worktree_path = %path.display(),
                    error = %e,
                    "failed to clean up subagent worktree on early spawn error"
                );
            }
            Err(e) => {
                tracing::warn!(
                    worktree_path = %path.display(),
                    error = %e,
                    "subagent worktree cleanup task failed"
                );
            }
        }
    }
}

impl Drop for SubagentWorktreeCleanupGuard {
    fn drop(&mut self) {
        let Some(path) = self.path.take() else {
            return;
        };
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(Self::remove_owned_worktree(path));
        } else {
            let _ = xai_fast_worktree::remove_worktree(&path);
        }
    }
}
