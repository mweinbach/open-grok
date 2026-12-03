//! Async task-result application: routes task results into state.
use super::auth::{
    ensure_login_method, handle_auth_complete, handle_auth_url_ready,
    handle_codex_session_resume_complete, handle_codex_startup_complete,
    handle_mcp_auth_trigger_done, handle_mcp_setup_submit_done,
};
use super::billing::{
    PAYWALL_AUTO_CHECK_TIMEOUT, apply_auto_topup, handle_billing_fetched,
    handle_check_subscription_complete, handle_credit_limit_recheck_complete,
    handle_gate_refreshed, handle_gate_verify_timeout, handle_usage_fetched,
};
use super::cta::{
    handle_cta_plugin_install_done, handle_cta_plugin_reload_done,
    handle_plugin_cta_catalog_loaded, handle_plugin_cta_debounce_expired,
    handle_plugin_cta_mcps_loaded,
};
use super::ctx::{
    SwitchCause, find_agent_by_session_id, get_active_agent_mut, show_welcome, switch_to_agent,
};
use super::notes::{handle_btw_response, handle_memory_note_saved};
use super::prompt::{
    defer_to_open_reload_window, handle_compact_complete, handle_memory_command_complete,
    handle_prompt_response, handle_suggestion_debounce_expired,
};
use super::queue::push_and_page_flip;
use super::rewind::{
    dispatch_rewind_success, handle_rewind_execute_failed, handle_rewind_points_failed,
    handle_rewind_points_loaded,
};
use super::router::{dispatch, dispatch_action_result};
use super::session::foreign::{
    handle_foreign_sessions_scanned, handle_session_list_failed, handle_session_list_loaded,
};
use super::session::fork::{
    handle_fork_session_failed, handle_fork_session_ready, handle_worktree_forked,
};
use super::session::lifecycle::{
    dispatch_exit_session, handle_session_created, handle_session_failed,
    handle_switch_model_complete, handle_worktree_session_created, handle_worktree_session_failed,
};
use super::session::load::{
    handle_card_detail_loaded, handle_codex_session_load_auth_required, handle_deep_search_results,
    handle_session_load_failed, handle_session_loaded, handle_session_restore_failed,
    handle_session_restored, handle_session_search_debounce_expired, remove_session_from_pickers,
};
use super::session::modal::remove_agent_and_cleanup;
use super::session::picker_routing::PickerRequest;
use super::settings::ui::{apply_setting_rollback, refresh_open_settings_modals};
use super::status::{
    handle_coding_data_sharing_failed, handle_coding_data_sharing_updated,
    handle_context_info_complete, handle_session_cache_result, handle_session_usage_result,
    scrub_error_for_toast, toast_persist_failure, usage_modal_state_mut,
};
use super::transcript::{
    handle_hooks_list_loaded, handle_marketplace_list_loaded, handle_marketplace_updates_available,
    handle_mcp_toggle_done, handle_plugins_list_loaded, handle_skills_toggle_done,
};
use super::turn::{clear_pending_kill, handle_bg_task_killed};
use crate::app::acp_handler::task_view_by_session_id;
use crate::app::actions::{
    ClipboardPasteCompletion, ClipboardPasteContext, ClipboardPasteFailure, ClipboardPasteTarget,
    DoctorFixTarget, DoctorPlanningOutcome, Effect, ProbedAttachment, SubagentKillOutcome,
    TaskResult,
};
use crate::app::agent::AgentId;
use crate::app::agent_view::AgentDeferredSend;
use crate::app::app_view::{ActiveView, AppView, AuthState, PrimaryProvider};
use crate::app::dispatch::settings;
use crate::scrollback::block::RenderBlock;
use crate::scrollback::blocks::MemoryCommandKind;
use agent_client_protocol as acp;
pub(super) fn unregister_session_effect(session_id: Option<acp::SessionId>) -> Vec<Effect> {
    session_id
        .map(|sid| Effect::UnregisterActiveSession { session_id: sid })
        .into_iter()
        .collect()
}
pub(super) fn unregister_all_active_sessions(app: &AppView) -> Vec<Effect> {
    app.agents
        .values()
        .filter_map(|a| {
            a.session
                .session_id
                .as_ref()
                .map(|sid| Effect::UnregisterActiveSession {
                    session_id: sid.clone(),
                })
        })
        .collect()
}

fn push_codex_auth_result(
    app: &mut AppView,
    agent_id: Option<crate::app::agent::AgentId>,
    message: String,
) {
    if let Some(agent_id) = agent_id
        && let Some(agent) = app.agents.get_mut(&agent_id)
    {
        agent.scrollback.push_block(RenderBlock::system(message));
    } else {
        app.show_toast(&message);
    }
}

/// Apply the catalog returned synchronously with independent Codex login. A
/// successful live refresh normally broadcasts the same state, but the
/// cached/embedded fallback path deliberately has no broadcast of its own.
fn apply_codex_login_models(app: &mut AppView, model_state: acp::SessionModelState) -> Vec<Effect> {
    let new_models = crate::acp::model_state::ModelState::from(Some(model_state));
    let shell_fallback_current = new_models.current.clone();
    let mut app_models = new_models.clone();
    if let ActiveView::Agent(id) = app.active_view
        && let Some(agent) = app.agents.get(&id)
        && let Some(agent_model) = agent.session.models.current.as_ref()
        && app_models.available.contains_key(agent_model)
    {
        app_models.current = Some(agent_model.clone());
    }
    app.models = app_models;
    for agent in app.agents.values_mut() {
        agent
            .session
            .models
            .update_catalog(new_models.available.clone(), shell_fallback_current.clone());
    }
    app.sync_primary_provider_from_active_agent()
}

pub(super) const X11_PRIMARY_PASTE_HINT: &str = "Try Shift+Insert to paste selected text";
fn show_clipboard_toast(target: &ClipboardPasteTarget, message: &str, app: &mut AppView) {
    match target {
        ClipboardPasteTarget::AgentPrompt { agent_id, .. } => {
            if let Some(agent) = app.agents.get_mut(agent_id) {
                agent.show_toast(message);
            }
        }
        ClipboardPasteTarget::DashboardDispatch | ClipboardPasteTarget::DashboardPeek { .. } => {
            if let Some(dashboard) = app.dashboard.as_mut() {
                dashboard.error_toast = Some(message.to_owned());
            }
        }
    }
}
pub(super) fn maybe_show_x11_primary_paste_hint(
    eligible: bool,
    completion: ClipboardPasteCompletion,
    target: &ClipboardPasteTarget,
    app: &mut AppView,
) {
    if !eligible || completion != ClipboardPasteCompletion::FullMiss {
        return;
    }
    show_clipboard_toast(target, X11_PRIMARY_PASTE_HINT, app);
}
/// Whether a completed clipboard probe should fall through to the `grok wrap`
/// host-image request. A clean `FullMiss` always qualifies; a remote read
/// *error* (`AttachmentRead`) also qualifies because inside `grok wrap` the
/// authoritative pasteboard is the local host's, not the (absent) remote one, so
/// the error is recoverable over the wrap OSC path. Every other failure
/// (`TextRead`, `TargetInsertion`, `AlreadyReported`) is a real dead end and
/// must keep toasting. The request itself still self-gates on
/// `osc52_sink_active()`, so this is inert outside `grok wrap`.
pub(super) fn wrap_host_image_request_eligible(completion: ClipboardPasteCompletion) -> bool {
    matches!(
        completion,
        ClipboardPasteCompletion::FullMiss
            | ClipboardPasteCompletion::Failed(ClipboardPasteFailure::AttachmentRead)
    )
}
pub(super) fn show_clipboard_failure(
    target: &ClipboardPasteTarget,
    failure: ClipboardPasteFailure,
    app: &mut AppView,
) {
    let message = match failure {
        ClipboardPasteFailure::AlreadyReported => return,
        ClipboardPasteFailure::TextRead => "Couldn't read clipboard text",
        ClipboardPasteFailure::AttachmentRead => "Couldn't read clipboard contents",
        ClipboardPasteFailure::TargetInsertion => "Couldn't paste clipboard contents",
    };
    show_clipboard_toast(target, message, app);
}
fn apply_clipboard_paste_result(
    ctx: ClipboardPasteContext,
    image: ProbedAttachment,
    file_urls: Option<String>,
    app: &mut AppView,
) -> ClipboardPasteCompletion {
    match ctx.target.clone() {
        ClipboardPasteTarget::AgentPrompt { agent_id, .. } => {
            app.agents
                .get_mut(&agent_id)
                .map_or(ClipboardPasteCompletion::Dropped, |agent| {
                    let completion =
                        agent.complete_clipboard_attachment_paste(ctx, image, file_urls);
                    if !matches!(completion, ClipboardPasteCompletion::Dropped) {
                        agent.refresh_deferred_paste_identity();
                    }
                    completion
                })
        }
        ClipboardPasteTarget::DashboardDispatch | ClipboardPasteTarget::DashboardPeek { .. } => app
            .dashboard
            .as_mut()
            .map_or(ClipboardPasteCompletion::Dropped, |dashboard| {
                dashboard.complete_clipboard_attachment_paste(ctx, image, file_urls)
            }),
    }
}
fn drain_clipboard_target(target: &ClipboardPasteTarget, app: &mut AppView) -> Vec<Effect> {
    match target {
        ClipboardPasteTarget::AgentPrompt { agent_id, .. } => {
            let is_active = app.active_view == ActiveView::Agent(*agent_id);
            let blocked_by_app = app.reconnect_pending || app.esc_owned_before_agent();
            let Some(agent) = app.agents.get_mut(agent_id) else {
                return vec![];
            };
            let prompt_send = matches!(
                agent.deferred_send,
                Some(AgentDeferredSend::SendPrompt | AgentDeferredSend::Interject)
            );
            if prompt_send && agent.paste_probe_in_flight == 0 {
                if !agent.deferred_paste_matches() {
                    agent.cancel_stale_deferred_paste();
                    return std::mem::take(&mut agent.pending_effects);
                }
                let blocked = !is_active
                    || blocked_by_app
                    || agent.load_failed
                    || agent.active_subagent.is_some()
                    || agent.active_modal.is_some()
                    || agent.extensions_modal.is_some()
                    || agent.agents_modal.is_some()
                    || agent.question_view.is_some()
                    || agent.feedback_modal.is_some()
                    || agent.elicitation_view.is_some()
                    || agent.plan_approval_view.is_some()
                    || agent.cancel_turn_view.is_some()
                    || agent.rewind_state.is_some()
                    || !matches!(
                        agent.prompt_mode,
                        crate::app::agent_view::PromptMode::Normal
                    );
                if blocked {
                    if !agent.deferred_paste_hold_reported {
                        agent.scrollback.push_block(RenderBlock::system(
                            "Submitted prompt is waiting for its original session to be available.",
                        ));
                        agent.deferred_paste_hold_reported = true;
                    }
                    return std::mem::take(&mut agent.pending_effects);
                }
            }
            let resend = agent.take_deferred_send_after_paste();
            let action = resend
                .filter(|kind| is_active || matches!(kind, AgentDeferredSend::Stash))
                .and_then(|kind| agent.resume_deferred_send(kind));
            let mut effects = std::mem::take(&mut agent.pending_effects);
            if let Some(action) = action {
                effects.extend(dispatch(action, app));
            }
            effects
        }
        ClipboardPasteTarget::DashboardDispatch | ClipboardPasteTarget::DashboardPeek { .. } => {
            let blocked_by_app = app.reconnect_pending || app.esc_owned_before_agent();
            let Some(dashboard) = app.dashboard.as_mut() else {
                return vec![];
            };
            let mut effects = std::mem::take(&mut dashboard.pending_effects);
            let blocked = !matches!(app.active_view, ActiveView::AgentDashboard)
                || blocked_by_app
                || dashboard.settings_modal.is_some()
                || dashboard.shortcuts_modal.is_some()
                || dashboard.location_picker.is_some()
                || dashboard.worktree_dialog.is_some()
                || dashboard.usage_modal.is_some()
                || dashboard.rename.is_some()
                || dashboard.search_mode;
            if blocked
                && dashboard.paste_probe_in_flight == 0
                && (dashboard.deferred_dispatch_send.is_some()
                    || dashboard.deferred_peek_send.is_some())
                && !dashboard.deferred_paste_hold_reported
            {
                dashboard.set_error_toast(
                    "Submitted prompt is waiting for the dashboard to be available",
                );
                dashboard.deferred_paste_hold_reported = true;
            }
            if !blocked {
                let resends = dashboard.take_deferred_sends_after_paste();
                for action in resends {
                    effects.extend(dispatch(action, app));
                }
            }
            effects
        }
    }
}

/// Retry a paste-dependent submission after its original surface becomes
/// available again. The normal dispatcher retains all send gates.
pub(in crate::app) fn resume_focused_deferred_paste(app: &mut AppView) -> Vec<Effect> {
    let target = match app.active_view {
        ActiveView::Agent(id)
            if app.agents.get(&id).is_some_and(|agent| {
                agent.paste_probe_in_flight == 0
                    && matches!(
                        agent.deferred_send,
                        Some(AgentDeferredSend::SendPrompt | AgentDeferredSend::Interject)
                    )
            }) =>
        {
            ClipboardPasteTarget::AgentPrompt {
                agent_id: id,
                binding_epoch: app.agents[&id].session_binding_epoch,
                images_dir: None,
                feedback_tool_call_id: None,
            }
        }
        ActiveView::AgentDashboard
            if app.dashboard.as_ref().is_some_and(|dashboard| {
                dashboard.paste_probe_in_flight == 0
                    && (dashboard.deferred_dispatch_send.is_some()
                        || dashboard.deferred_peek_send.is_some())
            }) =>
        {
            ClipboardPasteTarget::DashboardDispatch
        }
        _ => return vec![],
    };
    drain_clipboard_target(&target, app)
}

fn settings_modal_is_open(app: &AppView) -> bool {
    use crate::views::modal::ActiveModal;
    app.dashboard
        .as_ref()
        .is_some_and(|dashboard| dashboard.settings_modal.is_some())
        || app.agents.values().any(|agent| {
            matches!(
                agent.active_modal,
                Some(ActiveModal::Settings { .. } | ActiveModal::ResetSettingsConfirm { .. })
            )
        })
}

fn apply_catalog_to_sessions(app: &mut AppView, model_state: acp::SessionModelState) {
    let new_models = crate::acp::model_state::ModelState::from(Some(model_state));
    let fallback_current = new_models.current.clone();
    let mut app_models = new_models.clone();
    if let ActiveView::Agent(agent_id) = app.active_view
        && let Some(current) = app
            .agents
            .get(&agent_id)
            .and_then(|agent| agent.session.models.current.as_ref())
        && app_models.available.contains_key(current)
    {
        app_models.current = Some(current.clone());
    }
    app.models = app_models;
    for agent in app.agents.values_mut() {
        agent
            .session
            .models
            .update_catalog(new_models.available.clone(), fallback_current.clone());
    }
}

fn capture_kimi_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models) == Some(PrimaryProvider::Kimi)
        {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_kimi_rebind_agents.extend(targets);
}

fn pending_kimi_model(
    models: &crate::acp::model_state::ModelState,
    endpoint: xai_grok_shell::kimi_models::KimiApiEndpoint,
) -> Option<acp::ModelId> {
    let is_kimi = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::Kimi)
    };
    let exact = |slug: &str| {
        let id = acp::ModelId::new(slug);
        (models.available.contains_key(&id) && is_kimi(&id)).then_some(id)
    };
    let is_code_slug =
        |id: &acp::ModelId| xai_grok_shell::kimi_models::is_code_model_slug(id.0.as_ref());
    // Prefer keeping the session on a same-service Kimi model. Fall back to the
    // service's preferred embedded slugs, then any remaining Kimi entry in the
    // rebuilt partition (Platform and Code catalogs do not share slugs).
    let preferred: &[&str] = match endpoint {
        xai_grok_shell::kimi_models::KimiApiEndpoint::Code => &[
            "k3.1-pro",
            "k3.1-pro-highspeed",
            "k3",
            "k3-256k",
            "kimi-for-coding",
            "kimi-for-coding-highspeed",
        ],
        xai_grok_shell::kimi_models::KimiApiEndpoint::Platform => {
            &["kimi-k3.1-pro", "kimi-k3.1-pro-highspeed", "kimi-k3"]
        }
    };
    let keep_current = models.current.clone().filter(|id| {
        is_kimi(id)
            && models.available.contains_key(id)
            && match endpoint {
                xai_grok_shell::kimi_models::KimiApiEndpoint::Code => is_code_slug(id),
                xai_grok_shell::kimi_models::KimiApiEndpoint::Platform => !is_code_slug(id),
            }
    });
    keep_current
        .or_else(|| preferred.iter().find_map(|slug| exact(slug)))
        .or_else(|| {
            models
                .available
                .keys()
                .find(|id| {
                    is_kimi(id)
                        && match endpoint {
                            xai_grok_shell::kimi_models::KimiApiEndpoint::Code => is_code_slug(id),
                            xai_grok_shell::kimi_models::KimiApiEndpoint::Platform => {
                                !is_code_slug(id)
                            }
                        }
                })
                .cloned()
        })
}

fn rebind_pending_kimi_sessions(
    app: &mut AppView,
    endpoint: xai_grok_shell::kimi_models::KimiApiEndpoint,
    generation: u64,
) -> Vec<Effect> {
    let mut effects = Vec::new();
    let targets = app
        .pending_kimi_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending {
            completed.push(agent_id);
            continue;
        }
        if agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            // Creation/load may already be racing the runtime update. Keep the
            // hold and retry from the session-ready result once it has an ID.
            continue;
        };
        let Some(model_id) = pending_kimi_model(&agent.session.models, endpoint) else {
            tracing::warn!(?agent_id, %endpoint, "Kimi sampler rebind has no matching model");
            agent.scrollback.push_block(RenderBlock::system(format!(
                "No {} model is available for this session; queued prompts are paused. Adjust the model allowlist or switch this tab to another provider.",
                kimi_endpoint_label(endpoint),
            )));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();

        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindKimiModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            effective_endpoint: endpoint,
        });
    }
    for agent_id in completed {
        app.pending_kimi_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_kimi_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.kimi_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::Kimi)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_kimi_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_kimi_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        let endpoint = app.kimi_effective_endpoint;
        let generation = app.kimi_active_operation_generation;
        effects.extend(rebind_pending_kimi_sessions(app, endpoint, generation));
    }
    effects
}

fn mark_runtime_pending_perplexity_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    if !app.perplexity_web_search_update_pending {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_kimi = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::Kimi)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::Kimi),
    );
    if is_kimi && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_perplexity_rebuild_agents.insert(agent_id);
    }
}

fn finish_perplexity_web_search_update(app: &mut AppView) -> Vec<Effect> {
    let agent_ids = app
        .pending_perplexity_rebuild_agents
        .drain()
        .collect::<Vec<_>>();
    let mut effects = Vec::new();
    for agent_id in agent_ids {
        if app.pending_kimi_rebind_agents.contains(&agent_id) {
            continue;
        }
        if let Some(agent) = app.agents.get_mut(&agent_id) {
            agent.session.provider_rebind_pending = false;
            effects.extend(crate::app::dispatch::maybe_drain_queue_and_note_peek(
                app, agent_id,
            ));
        }
    }
    effects
}

fn reconcile_pending_perplexity_session_after_model_switch(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
) -> Vec<Effect> {
    if !app.perplexity_web_search_update_pending {
        return vec![];
    }
    let is_kimi = app.agents.get(&agent_id).is_some_and(|agent| {
        PrimaryProvider::for_current_model(&agent.session.models) == Some(PrimaryProvider::Kimi)
    });
    if is_kimi {
        if let Some(agent) = app.agents.get_mut(&agent_id) {
            agent.session.provider_rebind_pending = true;
            app.pending_perplexity_rebuild_agents.insert(agent_id);
        }
        return vec![];
    }

    app.pending_perplexity_rebuild_agents.remove(&agent_id);
    if app.pending_kimi_rebind_agents.contains(&agent_id) {
        return vec![];
    }
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        return vec![];
    };
    agent.session.provider_rebind_pending = false;
    crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id)
}

fn mark_runtime_pending_kimi_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    // A load/create response can race the completion of a Kimi runtime
    // mutation. The shell may have captured the old sampler before the
    // mutation completed even though the pager observes this result after the
    // global pending flag was cleared. Once this process has performed a Kimi
    // mutation, conservatively rebind every subsequently-ready Kimi session.
    if !app.kimi_runtime_update_pending && app.kimi_active_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_kimi = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::Kimi)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::Kimi),
    );
    if incoming.is_some() && !is_kimi {
        app.cancel_pending_kimi_rebind(agent_id);
        return;
    }
    if is_kimi && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_kimi_rebind_agents.insert(agent_id);
    }
}

fn finish_kimi_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_kimi_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
    }
}

fn handle_kimi_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    effective_endpoint: xai_grok_shell::kimi_models::KimiApiEndpoint,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_kimi_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_kimi_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_kimi_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_kimi_sessions(
            app,
            app.kimi_effective_endpoint,
            app.kimi_active_operation_generation,
        );
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        // An authoritative local/remote switch canceled this automatic
        // refresh while its ACP request was in flight. The shell may have
        // accepted the late Kimi request, so reconcile it back to the model
        // the pager now considers current before releasing the queue.
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        }
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        // This is a reconciliation-only hold: the automatic Kimi operation no
        // longer owns the tab, so keep it out of `pending_kimi_rebind_agents`.
        // If the corrective switch fails, queue draining must remain blocked
        // because the late Kimi request may now own the shell sampler.
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;

    if generation != app.kimi_active_operation_generation
        || effective_endpoint != app.kimi_effective_endpoint
    {
        // The shell accepted (or rejected) an obsolete rebind. Keep the
        // provider hold and immediately reconcile to the latest catalog.
        return rebind_pending_kimi_sessions(
            app,
            app.kimi_effective_endpoint,
            app.kimi_active_operation_generation,
        );
    }

    match result {
        Ok(()) => {
            // This is a sampler refresh, not a user preference change. Update
            // only the live session mirror: never overwrite models.default or
            // user_model_preference for background tabs.
            agent.session.models.set_current(model_id, effort);
        }
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the Kimi session after its service changed; queued prompts are paused. Update the selected Kimi key or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected Kimi model".to_owned()
                    }
                },
            )));
            // Fail closed: the old sampler may still hold the previous
            // service/key. A later Kimi settings operation retries; an
            // explicit switch to a non-Kimi provider cancels this hold.
            return vec![];
        }
    }
    finish_kimi_rebind(app, agent_id);

    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn capture_fireworks_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models)
            == Some(PrimaryProvider::Fireworks)
        {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_fireworks_rebind_agents.extend(targets);
}

fn pending_fireworks_model(models: &crate::acp::model_state::ModelState) -> Option<acp::ModelId> {
    let is_fireworks = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::Fireworks)
    };
    models
        .current
        .clone()
        .filter(|id| is_fireworks(id))
        .or_else(|| models.available.keys().find(|id| is_fireworks(id)).cloned())
}

fn rebind_pending_fireworks_sessions(app: &mut AppView, generation: u64) -> Vec<Effect> {
    let mut effects = Vec::new();
    let targets = app
        .pending_fireworks_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending {
            completed.push(agent_id);
            continue;
        }
        if agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            // Creation/load may already be racing the runtime update. Keep the
            // hold and retry from the session-ready result once it has an ID.
            continue;
        };
        let Some(model_id) = pending_fireworks_model(&agent.session.models) else {
            tracing::warn!(?agent_id, "Fireworks sampler rebind has no matching model");
            agent.scrollback.push_block(RenderBlock::system(
                "No Fireworks AI model is available for this session; queued prompts are paused. Adjust the model allowlist or switch this tab to another provider.".to_owned(),
            ));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();

        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindFireworksModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        });
    }
    for agent_id in completed {
        app.pending_fireworks_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_fireworks_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.fireworks_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::Fireworks)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_fireworks_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_fireworks_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        let generation = app.fireworks_operation_generation;
        effects.extend(rebind_pending_fireworks_sessions(app, generation));
    }
    effects
}

fn mark_runtime_pending_fireworks_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    // A load/create response can race the completion of a Fireworks runtime
    // mutation. The shell may have captured the old sampler before the
    // mutation completed even though the pager observes this result after the
    // global pending flag was cleared. Once this process has performed a
    // Fireworks mutation, conservatively rebind every subsequently-ready
    // Fireworks session.
    if !app.fireworks_runtime_update_pending && app.fireworks_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_fireworks = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::Fireworks)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::Fireworks),
    );
    if incoming.is_some() && !is_fireworks {
        app.cancel_pending_fireworks_rebind(agent_id);
        return;
    }
    if is_fireworks && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_fireworks_rebind_agents.insert(agent_id);
    }
}

fn finish_fireworks_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_fireworks_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
    }
}

fn handle_fireworks_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_fireworks_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_fireworks_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_fireworks_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_fireworks_sessions(app, app.fireworks_operation_generation);
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        // An authoritative local/remote switch canceled this automatic
        // refresh while its ACP request was in flight. The shell may have
        // accepted the late Fireworks request, so reconcile it back to the
        // model the pager now considers current before releasing the queue.
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        }
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        // Reconciliation-only hold: the automatic Fireworks operation no
        // longer owns the tab, so keep it out of
        // `pending_fireworks_rebind_agents`. If the corrective switch fails,
        // queue draining must remain blocked because the late Fireworks
        // request may now own the shell sampler.
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;

    if generation != app.fireworks_operation_generation {
        // The shell accepted (or rejected) an obsolete rebind. Keep the
        // provider hold and immediately reconcile to the latest catalog.
        return rebind_pending_fireworks_sessions(app, app.fireworks_operation_generation);
    }

    match result {
        Ok(()) => {
            // This is a sampler refresh, not a user preference change. Update
            // only the live session mirror: never overwrite models.default or
            // user_model_preference for background tabs.
            agent.session.models.set_current(model_id, effort);
        }
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the Fireworks AI session after its credential changed; queued prompts are paused. Update the Fireworks AI key or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected Fireworks AI model"
                            .to_owned()
                    }
                },
            )));
            // Fail closed: the old sampler may still hold the previous key. A
            // later Fireworks settings operation retries; an explicit switch
            // to another provider cancels this hold.
            return vec![];
        }
    }
    finish_fireworks_rebind(app, agent_id);

    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn capture_deepseek_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models)
            == Some(PrimaryProvider::DeepSeek)
        {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_deepseek_rebind_agents.extend(targets);
}

fn pending_deepseek_model(models: &crate::acp::model_state::ModelState) -> Option<acp::ModelId> {
    let is_deepseek = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::DeepSeek)
    };
    models
        .current
        .clone()
        .filter(|id| is_deepseek(id))
        .or_else(|| models.available.keys().find(|id| is_deepseek(id)).cloned())
}

fn rebind_pending_deepseek_sessions(app: &mut AppView, generation: u64) -> Vec<Effect> {
    let mut effects = Vec::new();
    let targets = app
        .pending_deepseek_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending {
            completed.push(agent_id);
            continue;
        }
        if agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            continue;
        };
        let Some(model_id) = pending_deepseek_model(&agent.session.models) else {
            tracing::warn!(?agent_id, "DeepSeek sampler rebind has no matching model");
            agent.scrollback.push_block(RenderBlock::system(
                "No DeepSeek model is available for this session; queued prompts are paused. Adjust the model allowlist or switch this tab to another provider.".to_owned(),
            ));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();
        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindDeepSeekModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        });
    }
    for agent_id in completed {
        app.pending_deepseek_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_deepseek_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.deepseek_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::DeepSeek)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_deepseek_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_deepseek_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        effects.extend(rebind_pending_deepseek_sessions(
            app,
            app.deepseek_operation_generation,
        ));
    }
    effects
}

fn mark_runtime_pending_deepseek_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    if !app.deepseek_runtime_update_pending && app.deepseek_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_deepseek = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::DeepSeek)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::DeepSeek),
    );
    if incoming.is_some() && !is_deepseek {
        app.cancel_pending_deepseek_rebind(agent_id);
        return;
    }
    if is_deepseek && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_deepseek_rebind_agents.insert(agent_id);
    }
}

fn finish_deepseek_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_deepseek_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
    }
}

fn handle_deepseek_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_deepseek_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_deepseek_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_deepseek_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_deepseek_sessions(app, app.deepseek_operation_generation);
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        }
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;
    if generation != app.deepseek_operation_generation {
        return rebind_pending_deepseek_sessions(app, app.deepseek_operation_generation);
    }
    match result {
        Ok(()) => agent.session.models.set_current(model_id, effort),
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the DeepSeek session after its credential changed; queued prompts are paused. Update the DeepSeek key or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected DeepSeek model"
                            .to_owned()
                    }
                },
            )));
            return vec![];
        }
    }
    finish_deepseek_rebind(app, agent_id);
    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn capture_meta_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models) == Some(PrimaryProvider::Meta)
        {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_meta_rebind_agents.extend(targets);
}

fn pending_meta_model(models: &crate::acp::model_state::ModelState) -> Option<acp::ModelId> {
    let is_meta = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::Meta)
    };
    models
        .current
        .clone()
        .filter(|id| is_meta(id))
        .or_else(|| models.available.keys().find(|id| is_meta(id)).cloned())
}

fn rebind_pending_meta_sessions(app: &mut AppView, generation: u64) -> Vec<Effect> {
    let mut effects = Vec::new();
    let targets = app
        .pending_meta_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending {
            completed.push(agent_id);
            continue;
        }
        if agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            continue;
        };
        let Some(model_id) = pending_meta_model(&agent.session.models) else {
            tracing::warn!(?agent_id, "Meta sampler rebind has no matching model");
            agent.scrollback.push_block(RenderBlock::system(
                "No Meta model is available for this session; queued prompts are paused. Adjust the model allowlist or switch this tab to another provider.".to_owned(),
            ));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();
        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindMetaModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        });
    }
    for agent_id in completed {
        app.pending_meta_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_meta_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.meta_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::Meta)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_meta_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_meta_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        effects.extend(rebind_pending_meta_sessions(
            app,
            app.meta_operation_generation,
        ));
    }
    effects
}

fn mark_runtime_pending_meta_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    if !app.meta_runtime_update_pending && app.meta_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_meta = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::Meta)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::Meta),
    );
    if incoming.is_some() && !is_meta {
        app.cancel_pending_meta_rebind(agent_id);
        return;
    }
    if is_meta && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_meta_rebind_agents.insert(agent_id);
    }
}

fn finish_meta_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_meta_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
    }
}

fn handle_meta_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_meta_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_meta_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_meta_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_meta_sessions(app, app.meta_operation_generation);
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        }
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;
    if generation != app.meta_operation_generation {
        return rebind_pending_meta_sessions(app, app.meta_operation_generation);
    }
    match result {
        Ok(()) => agent.session.models.set_current(model_id, effort),
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the Meta session after its credential changed; queued prompts are paused. Update the Meta key or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected Meta model".to_owned()
                    }
                },
            )));
            return vec![];
        }
    }
    finish_meta_rebind(app, agent_id);
    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn capture_wafer_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models) == Some(PrimaryProvider::Wafer)
        {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_wafer_rebind_agents.extend(targets);
}

fn pending_wafer_model(models: &crate::acp::model_state::ModelState) -> Option<acp::ModelId> {
    let is_wafer = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::Wafer)
    };
    models
        .current
        .clone()
        .filter(|id| is_wafer(id))
        .or_else(|| models.available.keys().find(|id| is_wafer(id)).cloned())
}

fn rebind_pending_wafer_sessions(app: &mut AppView, generation: u64) -> Vec<Effect> {
    let targets = app
        .pending_wafer_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut effects = Vec::new();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending || agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            continue;
        };
        let Some(model_id) = pending_wafer_model(&agent.session.models) else {
            agent.scrollback.push_block(RenderBlock::system(
                "No Wafer AI model is available for this session; queued prompts are paused. Adjust the model allowlist or switch this tab to another provider.".to_owned(),
            ));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();
        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindWaferModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        });
    }
    for agent_id in completed {
        app.pending_wafer_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_wafer_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.wafer_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::Wafer)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_wafer_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_wafer_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        effects.extend(rebind_pending_wafer_sessions(
            app,
            app.wafer_operation_generation,
        ));
    }
    effects
}

fn mark_runtime_pending_wafer_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    if !app.wafer_runtime_update_pending && app.wafer_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_wafer = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::Wafer)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::Wafer),
    );
    if incoming.is_some() && !is_wafer {
        app.cancel_pending_wafer_rebind(agent_id);
    } else if is_wafer && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_wafer_rebind_agents.insert(agent_id);
    }
}

fn finish_wafer_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_wafer_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
        agent.session.model_switch_pending = false;
    }
}

fn handle_wafer_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_wafer_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_wafer_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_wafer_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_wafer_sessions(app, app.wafer_operation_generation);
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        }
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;
    if generation != app.wafer_operation_generation {
        return rebind_pending_wafer_sessions(app, app.wafer_operation_generation);
    }
    match result {
        Ok(()) => agent.session.models.set_current(model_id, effort),
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the Wafer AI session after its credential changed; queued prompts are paused. Update the Wafer key or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected Wafer model".to_owned()
                    }
                },
            )));
            return vec![];
        }
    }
    finish_wafer_rebind(app, agent_id);
    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn capture_zai_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models) == Some(PrimaryProvider::Zai) {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_zai_rebind_agents.extend(targets);
}

fn pending_zai_model(models: &crate::acp::model_state::ModelState) -> Option<acp::ModelId> {
    let is_zai = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::Zai)
    };
    models
        .current
        .clone()
        .filter(|id| is_zai(id))
        .or_else(|| models.available.keys().find(|id| is_zai(id)).cloned())
}

fn rebind_pending_zai_sessions(app: &mut AppView, generation: u64) -> Vec<Effect> {
    let targets = app
        .pending_zai_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut effects = Vec::new();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending || agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            continue;
        };
        let Some(model_id) = pending_zai_model(&agent.session.models) else {
            agent.scrollback.push_block(RenderBlock::system(
                "No Z AI model is available for this session; queued prompts are paused. Adjust the model allowlist or switch this tab to another provider.".to_owned(),
            ));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();
        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindZaiModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        });
    }
    for agent_id in completed {
        app.pending_zai_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_zai_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.zai_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::Zai)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_zai_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_zai_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        effects.extend(rebind_pending_zai_sessions(
            app,
            app.zai_operation_generation,
        ));
    }
    effects
}

fn mark_runtime_pending_zai_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    if !app.zai_runtime_update_pending && app.zai_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_zai = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::Zai)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::Zai),
    );
    if incoming.is_some() && !is_zai {
        app.cancel_pending_zai_rebind(agent_id);
    } else if is_zai && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_zai_rebind_agents.insert(agent_id);
    }
}

fn finish_zai_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_zai_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
        agent.session.model_switch_pending = false;
    }
}

fn capture_runinfra_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models)
            == Some(PrimaryProvider::Runinfra)
        {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_runinfra_rebind_agents.extend(targets);
}

fn pending_runinfra_model(models: &crate::acp::model_state::ModelState) -> Option<acp::ModelId> {
    let is_runinfra = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::Runinfra)
    };
    models
        .current
        .clone()
        .filter(|id| is_runinfra(id))
        .or_else(|| models.available.keys().find(|id| is_runinfra(id)).cloned())
}

fn rebind_pending_runinfra_sessions(app: &mut AppView, generation: u64) -> Vec<Effect> {
    let targets = app
        .pending_runinfra_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut effects = Vec::new();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending || agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            continue;
        };
        let Some(model_id) = pending_runinfra_model(&agent.session.models) else {
            agent.scrollback.push_block(RenderBlock::system(
                "No RunInfra model is available for this session; queued prompts are paused. Adjust the model allowlist or switch this tab to another provider.".to_owned(),
            ));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();
        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindRuninfraModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        });
    }
    for agent_id in completed {
        app.pending_runinfra_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_runinfra_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.runinfra_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::Runinfra)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_runinfra_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_runinfra_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        effects.extend(rebind_pending_runinfra_sessions(
            app,
            app.runinfra_operation_generation,
        ));
    }
    effects
}

fn mark_runtime_pending_runinfra_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    if !app.runinfra_runtime_update_pending && app.runinfra_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_runinfra = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::Runinfra)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::Runinfra),
    );
    if incoming.is_some() && !is_runinfra {
        app.cancel_pending_runinfra_rebind(agent_id);
    } else if is_runinfra && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_runinfra_rebind_agents.insert(agent_id);
    }
}

fn finish_runinfra_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_runinfra_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
        agent.session.model_switch_pending = false;
    }
}

fn handle_runinfra_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_runinfra_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_runinfra_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_runinfra_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_runinfra_sessions(app, app.runinfra_operation_generation);
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;
    if generation != app.runinfra_operation_generation {
        return rebind_pending_runinfra_sessions(app, app.runinfra_operation_generation);
    }
    match result {
        Ok(()) => agent.session.models.set_current(model_id, effort),
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the RunInfra session after its credential changed; queued prompts are paused. Update the RunInfra key or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected RunInfra model".to_owned()
                    }
                },
            )));
            return vec![];
        }
    }
    finish_runinfra_rebind(app, agent_id);
    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn capture_gemini_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models)
            == Some(PrimaryProvider::Gemini)
        {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_gemini_rebind_agents.extend(targets);
}

fn pending_gemini_model(models: &crate::acp::model_state::ModelState) -> Option<acp::ModelId> {
    let is_gemini = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::Gemini)
    };
    models
        .current
        .clone()
        .filter(|id| is_gemini(id))
        .or_else(|| models.available.keys().find(|id| is_gemini(id)).cloned())
}

fn rebind_pending_gemini_sessions(app: &mut AppView, generation: u64) -> Vec<Effect> {
    let targets = app
        .pending_gemini_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut effects = Vec::new();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending || agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            continue;
        };
        let Some(model_id) = pending_gemini_model(&agent.session.models) else {
            agent.scrollback.push_block(RenderBlock::system(
                "No Google Gemini model is available for this session; queued prompts are paused. Adjust the model allowlist or switch this tab to another provider.".to_owned(),
            ));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();
        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindGeminiModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        });
    }
    for agent_id in completed {
        app.pending_gemini_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_gemini_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.gemini_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::Gemini)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_gemini_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_gemini_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        effects.extend(rebind_pending_gemini_sessions(
            app,
            app.gemini_operation_generation,
        ));
    }
    effects
}

fn mark_runtime_pending_gemini_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    if !app.gemini_runtime_update_pending && app.gemini_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_gemini = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::Gemini)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::Gemini),
    );
    if incoming.is_some() && !is_gemini {
        app.cancel_pending_gemini_rebind(agent_id);
    } else if is_gemini && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_gemini_rebind_agents.insert(agent_id);
    }
}

fn finish_gemini_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_gemini_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
        agent.session.model_switch_pending = false;
    }
}

fn handle_gemini_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_gemini_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_gemini_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_gemini_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_gemini_sessions(app, app.gemini_operation_generation);
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;
    if generation != app.gemini_operation_generation {
        return rebind_pending_gemini_sessions(app, app.gemini_operation_generation);
    }
    match result {
        Ok(()) => agent.session.models.set_current(model_id, effort),
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the Google Gemini session after its credential changed; queued prompts are paused. Update the Google Gemini key or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected Google Gemini model".to_owned()
                    }
                },
            )));
            return vec![];
        }
    }
    finish_gemini_rebind(app, agent_id);
    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn handle_zai_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_zai_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_zai_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_zai_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_zai_sessions(app, app.zai_operation_generation);
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;
    if generation != app.zai_operation_generation {
        return rebind_pending_zai_sessions(app, app.zai_operation_generation);
    }
    match result {
        Ok(()) => agent.session.models.set_current(model_id, effort),
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the Z AI session after its credential changed; queued prompts are paused. Update the Z AI key or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected Z AI model".to_owned()
                    }
                },
            )));
            return vec![];
        }
    }
    finish_zai_rebind(app, agent_id);
    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn capture_opencode_go_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models)
            == Some(PrimaryProvider::OpenCodeGo)
        {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_opencode_go_rebind_agents.extend(targets);
}

fn pending_opencode_go_model(models: &crate::acp::model_state::ModelState) -> Option<acp::ModelId> {
    let is_opencode_go = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::OpenCodeGo)
    };
    models
        .current
        .clone()
        .filter(|id| models.available.contains_key(id) && is_opencode_go(id))
        .or_else(|| {
            models
                .available
                .keys()
                .find(|id| is_opencode_go(id))
                .cloned()
        })
}

fn rebind_pending_opencode_go_sessions(app: &mut AppView, generation: u64) -> Vec<Effect> {
    let mut effects = Vec::new();
    let targets = app
        .pending_opencode_go_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending {
            completed.push(agent_id);
            continue;
        }
        if agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            continue;
        };
        let Some(model_id) = pending_opencode_go_model(&agent.session.models) else {
            tracing::warn!(?agent_id, "OpenCode Go sampler rebind has no enabled model");
            agent.scrollback.push_block(RenderBlock::system(
                "No enabled OpenCode Go model is available for this session; queued prompts are paused. Enable a model or switch this tab to another provider.".to_owned(),
            ));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();

        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindOpenCodeGoModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        });
    }
    for agent_id in completed {
        app.pending_opencode_go_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_opencode_go_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.opencode_go_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::OpenCodeGo)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_opencode_go_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_opencode_go_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        effects.extend(rebind_pending_opencode_go_sessions(
            app,
            app.opencode_go_operation_generation,
        ));
    }
    effects
}

fn mark_runtime_pending_opencode_go_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    if !app.opencode_go_runtime_update_pending && app.opencode_go_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_opencode_go = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::OpenCodeGo)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::OpenCodeGo),
    );
    if incoming.is_some() && !is_opencode_go {
        app.cancel_pending_opencode_go_rebind(agent_id);
        return;
    }
    if is_opencode_go && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_opencode_go_rebind_agents.insert(agent_id);
    }
}

fn finish_opencode_go_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_opencode_go_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
    }
}

fn handle_opencode_go_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_opencode_go_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_opencode_go_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_opencode_go_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_opencode_go_sessions(app, app.opencode_go_operation_generation);
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        }
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;

    if generation != app.opencode_go_operation_generation {
        return rebind_pending_opencode_go_sessions(app, app.opencode_go_operation_generation);
    }

    match result {
        Ok(()) => agent.session.models.set_current(model_id, effort),
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the OpenCode Go session after its settings changed; queued prompts are paused. Update the OpenCode Go key or enabled models, or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected OpenCode Go model"
                            .to_owned()
                    }
                },
            )));
            return vec![];
        }
    }
    finish_opencode_go_rebind(app, agent_id);

    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn opencode_go_credential_configured() -> bool {
    xai_grok_shell::opencode_go_models::environment_api_key_is_configured()
        || super::settings::disk_cache::cached_provider_api_key_stored(
            xai_grok_shell::sampling::types::ModelProvider::OpenCodeGo,
        )
}

fn capture_openrouter_sessions_created_during_update(app: &mut AppView) {
    let mut targets = Vec::new();
    for (&agent_id, agent) in &mut app.agents {
        if PrimaryProvider::for_current_model(&agent.session.models)
            == Some(PrimaryProvider::OpenRouter)
        {
            agent.session.provider_rebind_pending = true;
            targets.push(agent_id);
        }
    }
    app.pending_openrouter_rebind_agents.extend(targets);
}

fn pending_openrouter_model(models: &crate::acp::model_state::ModelState) -> Option<acp::ModelId> {
    let is_openrouter = |model_id: &acp::ModelId| {
        PrimaryProvider::for_model(models, model_id) == Some(PrimaryProvider::OpenRouter)
    };
    models
        .current
        .clone()
        .filter(|id| models.available.contains_key(id) && is_openrouter(id))
        .or_else(|| {
            models
                .available
                .keys()
                .find(|id| is_openrouter(id))
                .cloned()
        })
}

fn rebind_pending_openrouter_sessions(app: &mut AppView, generation: u64) -> Vec<Effect> {
    let mut effects = Vec::new();
    let targets = app
        .pending_openrouter_rebind_agents
        .iter()
        .copied()
        .collect::<Vec<_>>();
    let mut completed = Vec::new();
    for agent_id in targets {
        let Some(agent) = app.agents.get_mut(&agent_id) else {
            completed.push(agent_id);
            continue;
        };
        if !agent.session.provider_rebind_pending {
            completed.push(agent_id);
            continue;
        }
        if agent.session.model_switch_pending {
            continue;
        }
        let Some(session_id) = agent.session.session_id.clone() else {
            continue;
        };
        let Some(model_id) = pending_openrouter_model(&agent.session.models) else {
            tracing::warn!(?agent_id, "OpenRouter sampler rebind has no enabled model");
            agent.scrollback.push_block(RenderBlock::system(
                "No enabled OpenRouter model is available for this session; queued prompts are paused. Enable a model or switch this tab to another provider.".to_owned(),
            ));
            continue;
        };
        let effort = (agent.session.models.current.as_ref() == Some(&model_id))
            .then_some(agent.session.models.reasoning_effort)
            .flatten();

        agent.session.model_switch_pending = true;
        effects.push(Effect::RebindOpenRouterModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        });
    }
    for agent_id in completed {
        app.pending_openrouter_rebind_agents.remove(&agent_id);
    }
    effects
}

fn after_openrouter_session_ready(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    mut effects: Vec<Effect>,
) -> Vec<Effect> {
    if app.openrouter_runtime_update_pending {
        if let Some(agent) = app.agents.get_mut(&agent_id)
            && PrimaryProvider::for_current_model(&agent.session.models)
                == Some(PrimaryProvider::OpenRouter)
        {
            agent.session.provider_rebind_pending = true;
            app.pending_openrouter_rebind_agents.insert(agent_id);
        }
        return effects;
    }
    if app.pending_openrouter_rebind_agents.contains(&agent_id)
        && app.agents.get(&agent_id).is_some_and(|agent| {
            agent.session.provider_rebind_pending && !agent.session.model_switch_pending
        })
    {
        effects.extend(rebind_pending_openrouter_sessions(
            app,
            app.openrouter_operation_generation,
        ));
    }
    effects
}

fn mark_runtime_pending_openrouter_session(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    incoming_models: Option<&acp::SessionModelState>,
) {
    if !app.openrouter_runtime_update_pending && app.openrouter_operation_generation == 0 {
        return;
    }
    let incoming = incoming_models
        .cloned()
        .map(|models| crate::acp::model_state::ModelState::from(Some(models)));
    let is_openrouter = incoming.as_ref().map_or_else(
        || {
            app.agents.get(&agent_id).is_some_and(|agent| {
                PrimaryProvider::for_current_model(&agent.session.models)
                    == Some(PrimaryProvider::OpenRouter)
            })
        },
        |models| PrimaryProvider::for_current_model(models) == Some(PrimaryProvider::OpenRouter),
    );
    if incoming.is_some() && !is_openrouter {
        app.cancel_pending_openrouter_rebind(agent_id);
        return;
    }
    if is_openrouter && let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = true;
        app.pending_openrouter_rebind_agents.insert(agent_id);
    }
}

fn finish_openrouter_rebind(app: &mut AppView, agent_id: crate::app::agent::AgentId) {
    app.pending_openrouter_rebind_agents.remove(&agent_id);
    if let Some(agent) = app.agents.get_mut(&agent_id) {
        agent.session.provider_rebind_pending = false;
    }
}

fn handle_openrouter_model_rebind_complete(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    model_id: acp::ModelId,
    effort: Option<xai_grok_shell::sampling::types::ReasoningEffort>,
    generation: u64,
    result: Result<(), crate::app::actions::SwitchModelError>,
) -> Vec<Effect> {
    let still_owned = app.pending_openrouter_rebind_agents.contains(&agent_id);
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        app.pending_openrouter_rebind_agents.remove(&agent_id);
        return vec![];
    };
    if agent.session.session_id.as_ref() != Some(&session_id) {
        if !agent.session.provider_rebind_pending {
            app.pending_openrouter_rebind_agents.remove(&agent_id);
            return vec![];
        }
        if agent.session.model_switch_pending {
            return vec![];
        }
        return rebind_pending_openrouter_sessions(app, app.openrouter_operation_generation);
    }
    if !still_owned || !agent.session.provider_rebind_pending {
        agent.session.model_switch_pending = false;
        let Some(target_model) = agent.session.models.current.clone() else {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        };
        if target_model == model_id {
            return crate::app::dispatch::maybe_drain_queue(agent, &mut app.pending_image_notices)
                .effects;
        }
        let Some(current_session_id) = agent.session.session_id.clone() else {
            agent.session.provider_rebind_pending = true;
            return vec![];
        };
        let target_effort = agent.session.models.reasoning_effort;
        agent.session.provider_rebind_pending = true;
        agent.session.model_switch_pending = true;
        return vec![Effect::SwitchModel {
            agent_id,
            session_id: current_session_id,
            model_id: target_model,
            effort: target_effort,
            service_tier: None,
            prev_model_id: None,
        }];
    }
    agent.session.model_switch_pending = false;

    if generation != app.openrouter_operation_generation {
        return rebind_pending_openrouter_sessions(app, app.openrouter_operation_generation);
    }

    match result {
        Ok(()) => agent.session.models.set_current(model_id, effort),
        Err(error) => {
            agent.scrollback.push_block(RenderBlock::system(format!(
                "Couldn't refresh the OpenRouter session after its settings changed; queued prompts are paused. Update the OpenRouter key or enabled models, or switch this tab to another provider. ({})",
                match error {
                    crate::app::actions::SwitchModelError::Other(message) => {
                        scrub_error_for_toast(&message)
                    }
                    crate::app::actions::SwitchModelError::IncompatibleAgent { .. } => {
                        "the current agent is incompatible with the selected OpenRouter model"
                            .to_owned()
                    }
                },
            )));
            return vec![];
        }
    }
    finish_openrouter_rebind(app, agent_id);

    let mut effects = crate::app::dispatch::maybe_drain_queue_and_note_peek(app, agent_id);
    if matches!(app.active_view, ActiveView::Agent(active) if active == agent_id) {
        effects.extend(app.sync_primary_provider_from_active_agent());
    }
    effects
}

fn openrouter_credential_configured() -> bool {
    xai_grok_shell::openrouter_models::environment_api_key_is_configured()
        || super::settings::disk_cache::cached_provider_api_key_stored(
            xai_grok_shell::sampling::types::ModelProvider::OpenRouter,
        )
}

fn fireworks_credential_configured() -> bool {
    xai_grok_shell::fireworks_models::environment_api_key_is_configured()
        || super::settings::disk_cache::cached_provider_api_key_stored(
            xai_grok_shell::sampling::types::ModelProvider::Fireworks,
        )
}

fn deepseek_credential_configured() -> bool {
    xai_grok_shell::deepseek_models::environment_api_key_is_configured()
        || super::settings::disk_cache::cached_provider_api_key_stored(
            xai_grok_shell::sampling::types::ModelProvider::DeepSeek,
        )
}

fn meta_credential_configured() -> bool {
    xai_grok_shell::meta_models::environment_api_key_is_configured()
        || super::settings::disk_cache::cached_provider_api_key_stored(
            xai_grok_shell::sampling::types::ModelProvider::Meta,
        )
}

fn wafer_credential_configured() -> bool {
    xai_grok_shell::wafer_models::environment_api_key_is_configured()
        || super::settings::disk_cache::cached_provider_api_key_stored(
            xai_grok_shell::sampling::types::ModelProvider::Wafer,
        )
}

fn zai_credential_configured() -> bool {
    xai_grok_shell::zai_models::environment_api_key_is_configured()
        || super::settings::disk_cache::cached_provider_api_key_stored(
            xai_grok_shell::sampling::types::ModelProvider::Zai,
        )
}

fn runinfra_credential_configured() -> bool {
    xai_grok_shell::runinfra_models::environment_api_key_is_configured()
        || super::settings::disk_cache::cached_provider_api_key_stored(
            xai_grok_shell::sampling::types::ModelProvider::Runinfra,
        )
}

fn gemini_credential_configured() -> bool {
    xai_grok_shell::gemini_models::environment_api_key_is_configured()
        || super::settings::disk_cache::cached_provider_api_key_stored(
            xai_grok_shell::sampling::types::ModelProvider::Gemini,
        )
}

fn kimi_endpoint_label(endpoint: xai_grok_shell::kimi_models::KimiApiEndpoint) -> &'static str {
    match endpoint {
        xai_grok_shell::kimi_models::KimiApiEndpoint::Platform => "Kimi Platform",
        xai_grok_shell::kimi_models::KimiApiEndpoint::Code => "Kimi Code",
    }
}

fn kimi_credential_configured(endpoint: xai_grok_shell::kimi_models::KimiApiEndpoint) -> bool {
    xai_grok_shell::kimi_models::environment_api_key_is_configured(endpoint)
        || super::settings::disk_cache::cached_kimi_api_key_stored(endpoint)
}

fn handle_swarm_prompt_setup_failed(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    prompt_id: String,
    text: String,
    error: String,
    pending_rollback_enabled: Option<bool>,
) -> Vec<Effect> {
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        return vec![];
    };
    if agent.session.current_prompt_id.as_deref() != Some(prompt_id.as_str()) {
        tracing::debug!(
            agent = ?agent_id,
            prompt_id,
            current_prompt_id = ?agent.session.current_prompt_id,
            "Ignoring stale swarm prompt setup failure"
        );
        return vec![];
    }

    if let Some(enabled) = pending_rollback_enabled {
        agent.pending_swarm_mode_rollback = Some(enabled);
    }

    if let Some(stashed) = agent.session.in_flight_prompt.take() {
        let cursor = stashed.text.len();
        agent.prompt.set_text(&stashed.text);
        agent.prompt.restore_chip_elements(&stashed.chip_elements);
        agent.prompt.set_images(stashed.images);
        agent.prompt.set_cursor(cursor);
        agent.scrollback.remove_entry(stashed.scrollback_entry);
    } else {
        let cursor = text.len();
        agent.prompt.set_text(&text);
        agent.prompt.set_cursor(cursor);
    }

    agent.session.finish_turn(&mut agent.scrollback);
    agent.mark_turn_finished(crate::app::cancel_latency::TurnEnd::Aborted);
    agent.activity_started_at = None;
    agent.last_activity = None;
    agent.show_toast(&format!("Swarm setup failed — prompt restored: {error}"));
    vec![]
}

pub(crate) fn current_doctor_target(
    app: &AppView,
    target: &DoctorFixTarget,
) -> Option<DoctorFixTarget> {
    let agent = app.agents.get(&target.agent_id)?;
    if agent.session.cwd != target.cwd {
        return None;
    }
    match (&target.session_id, &agent.session.session_id) {
        (Some(expected), Some(current))
            if expected == current
                && target.session_binding_epoch == agent.session_binding_epoch =>
        {
            Some(target.clone())
        }
        (None, Some(current))
            if agent.session_binding_epoch == target.session_binding_epoch.wrapping_add(1) =>
        {
            Some(DoctorFixTarget {
                session_id: Some(current.clone()),
                session_binding_epoch: agent.session_binding_epoch,
                ..target.clone()
            })
        }
        (None, None) if target.session_binding_epoch == agent.session_binding_epoch => {
            Some(target.clone())
        }
        _ => None,
    }
}
pub(crate) fn deliver_doctor_message(app: &mut AppView, preferred: AgentId, message: String) {
    let destination = app
        .agents
        .contains_key(&preferred)
        .then_some(preferred)
        .or_else(|| match app.active_view {
            ActiveView::Agent(id) if app.agents.contains_key(&id) => Some(id),
            _ => app.agents.keys().next().copied(),
        });
    if let Some(destination) = destination
        && let Some(agent) = app.agents.get_mut(&destination)
    {
        agent.scrollback.push_block(RenderBlock::system(message));
        return;
    }
    app.startup_warnings.push(crate::startup::StartupWarning {
        severity: crate::startup::WarningSeverity::Info,
        message,
        action: None,
    });
}
/// Handle a completed async task result.
pub(super) fn dispatch_task_result(result: TaskResult, app: &mut AppView) -> Vec<Effect> {
    use xai_grok_tools::types::SessionMode;
    let (result, applied_mode) = match result {
        TaskResult::StartupSessionModeCompleted {
            agent_id,
            session_id,
            binding_epoch,
            mode,
            result,
        } => {
            if !app.agents.get(&agent_id).is_some_and(|agent| {
                agent.session_binding_epoch == binding_epoch
                    && agent
                        .pending_session_id
                        .as_ref()
                        .is_none_or(|id| id == &session_id)
                    && agent
                        .session
                        .session_id
                        .as_ref()
                        .is_none_or(|id| id == &session_id)
            }) {
                // The tab closed or rebound while the mode RPC was in flight.
                // Its stale success and failure must both leave the new binding alone.
                return vec![];
            }
            if matches!(*result, TaskResult::SessionLoadFailed { .. })
                && let Some(agent) = app.agents.get_mut(&agent_id)
            {
                agent.session_starting_since = None;
                agent.mcp_init_progress = None;
                agent.session_new_phase = None;
                agent.pending_session_id = None;
            }
            (*result, Some(mode))
        }
        result => (result, None),
    };
    // Neither ordinary sends nor queued startup prompts can run until the
    // normal session-ready handler binds the new ID or finishes load replay.
    if let TaskResult::SessionCreated {
        agent_id,
        session_id,
        ..
    }
    | TaskResult::WorktreeSessionCreated {
        agent_id,
        session_id,
        ..
    }
    | TaskResult::SessionLoaded {
        agent_id,
        session_id,
        ..
    } = &result
        && let Some(agent) = app.agents.get_mut(agent_id)
    {
        let desired = agent
            .deferred_session_mode
            .as_ref()
            .unwrap_or(&SessionMode::Default);
        if applied_mode
            .as_ref()
            .map_or(desired.is_plan(), |applied| applied != desired)
        {
            // A mode choice made while the first request is pending wins.
            return vec![Effect::SetStartupSessionMode {
                agent_id: *agent_id,
                session_id: session_id.clone(),
                binding_epoch: agent.session_binding_epoch,
                mode: desired.clone(),
                ready: Box::new(result),
            }];
        }
        if let Some(mode) = applied_mode {
            agent.plan_mode_active = mode.is_plan();
            agent.session_mode = mode;
            agent.plan_mode_pending = None;
            agent.deferred_session_mode = None;
        }
    }
    if result.ends_startup() {
        app.finish_startup(xai_grok_telemetry::startup::StartupOutcome::Ok);
    }
    if !matches!(
        &result,
        TaskResult::WorkspaceMembersUpserted { .. }
            | TaskResult::WorkspaceMembersUpsertTaskFailed { .. }
    ) {
        crate::app::workspace_sync::request(app);
    }
    match result {
        TaskResult::StartupSessionModeCompleted { .. } => {
            unreachable!("unwrapped startup mode result")
        }
        TaskResult::ActiveSessionRegistrationWarning {
            session_id,
            message,
        } => {
            if let Some(agent) = find_agent_by_session_id(&mut app.agents, &session_id.0) {
                agent.scrollback.push_block(RenderBlock::system(message));
            } else {
                app.show_toast(&message);
            }
            vec![]
        }
        TaskResult::PerplexityWebSearchUpdated {
            enabled,
            api_key_configured,
            generation,
            error,
            reconciled,
        } => {
            if generation != app.perplexity_web_search_generation {
                return vec![];
            }
            app.perplexity_web_search_enabled = enabled;
            app.perplexity_web_search_update_pending = !reconciled;
            super::settings::disk_cache::set_cached_perplexity_api_key_stored(api_key_configured);
            super::settings::ui::refresh_open_settings_modals(app);
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not update Perplexity web search: {}{}",
                    scrub_error_for_toast(&error),
                    if reconciled {
                        ""
                    } else {
                        "; queued Kimi prompts remain paused"
                    }
                ));
            } else {
                app.show_toast(&format!(
                    "✓ Perplexity web search: {}; API key {}",
                    if enabled { "on" } else { "off" },
                    if api_key_configured {
                        "configured"
                    } else {
                        "required"
                    }
                ));
            }
            if reconciled {
                finish_perplexity_web_search_update(app)
            } else {
                vec![]
            }
        }
        TaskResult::KimiApiKeyUpdated {
            endpoint,
            effective_endpoint,
            generation,
            configured,
            active,
            warning,
            error,
            models,
            stale,
        } => {
            if stale || (active && generation != app.kimi_active_operation_generation) {
                return vec![];
            }
            if active {
                capture_kimi_sessions_created_during_update(app);
            }
            let storage_succeeded = error.is_none();
            if storage_succeeded {
                super::settings::disk_cache::set_cached_kimi_api_key_stored(endpoint, configured);
            }
            super::settings::ui::refresh_open_settings_modals(app);
            let credential_status = match endpoint {
                xai_grok_shell::kimi_models::KimiApiEndpoint::Platform => {
                    super::settings::ui::kimi_api_key_status()
                }
                xai_grok_shell::kimi_models::KimiApiEndpoint::Code => {
                    super::settings::ui::kimi_code_api_key_status()
                }
            };
            let label = kimi_endpoint_label(endpoint);
            let runtime_apply_unconfirmed = active && warning.is_some() && models.is_none();
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not {} {label} API key: {}{}",
                    if configured { "save" } else { "remove" },
                    scrub_error_for_toast(&error),
                    if active {
                        "; queued Kimi prompts remain paused"
                    } else {
                        ""
                    },
                ));
            } else {
                let message = if configured {
                    if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                        format!(
                            "✓ {label} API key saved to UI storage; environment key remains active"
                        )
                    } else if warning.is_some() || !active {
                        format!("✓ {label} API key saved")
                    } else {
                        format!("✓ {label} API key saved; models refreshed")
                    }
                } else if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                    format!("✓ UI-stored {label} API key cleared; environment key remains active")
                } else {
                    format!("✓ UI-stored {label} API key cleared")
                };
                if let Some(warning) = warning {
                    let operation = if configured
                        || credential_status == crate::settings::SecretStatus::EnvironmentOverride
                    {
                        "model query"
                    } else {
                        "catalog clear"
                    };
                    app.show_toast(&format!(
                        "{message}; {operation} warning: {}{}",
                        scrub_error_for_toast(&warning),
                        if runtime_apply_unconfirmed {
                            "; queued Kimi prompts remain paused"
                        } else {
                            ""
                        },
                    ));
                } else {
                    app.show_toast(&message);
                }
            }

            if !storage_succeeded {
                // A prior serialized endpoint operation may already have
                // changed the runtime before this credential write failed.
                // Keep active Kimi tabs fail-closed until retry/cancellation.
                return vec![];
            }
            if !active {
                return vec![];
            }
            if runtime_apply_unconfirmed {
                // No ACP catalog means the runtime apply itself was not
                // confirmed (as opposed to a Platform `/models` warning,
                // which still returns the rebuilt fallback catalog). Keep the
                // old sampler fail-closed until a retry can reconcile it.
                return vec![];
            }

            app.kimi_effective_endpoint = effective_endpoint;
            app.kimi_confirmed_endpoint =
                xai_grok_shell::kimi_models::KimiApiEndpoint::from_canonical(
                    &app.kimi_api_endpoint,
                )
                .unwrap_or_default();
            app.kimi_runtime_update_pending = false;
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
                super::settings::ui::refresh_open_settings_modals(app);
            }
            if !configured && !kimi_credential_configured(effective_endpoint) {
                app.show_toast(&format!(
                    "✓ {} API key {}; API key required and queued Kimi prompts remain paused",
                    kimi_endpoint_label(endpoint),
                    if configured { "saved" } else { "cleared" },
                ));
                return vec![];
            }

            // A loaded Kimi session owns a sampler whose credential was
            // resolved when the session was created. Re-selecting the same
            // model rebuilds that sampler immediately after a save or clear,
            // so callers never have to restart the pager for the credential
            // change to take effect.
            rebind_pending_kimi_sessions(app, effective_endpoint, generation)
        }
        TaskResult::KimiApiEndpointUpdated {
            endpoint,
            previous,
            effective_endpoint,
            generation,
            credential_configured,
            warning,
            error,
            models,
            stale,
        } => {
            if stale || generation != app.kimi_active_operation_generation {
                return vec![];
            }
            capture_kimi_sessions_created_during_update(app);
            if let Some(error) = error {
                super::settings::setters::set_kimi_api_endpoint_inner(app, previous);
                // `previous` is read from durable config inside the serialized
                // effect, so it may be newer than the pager's last completion.
                // Adopt it as the rollback anchor; otherwise selecting that
                // same value cannot retry the still-fail-closed live apply.
                app.kimi_confirmed_endpoint = previous;
                super::settings::ui::refresh_open_settings_modals(app);
                super::settings::ui::restart_failed_kimi_provider_login(app);
                app.show_toast(&format!(
                    "✗ Could not switch Kimi service: {}; queued Kimi prompts remain paused",
                    scrub_error_for_toast(&error),
                ));
                return vec![];
            }

            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
            }
            super::settings::setters::set_kimi_api_endpoint_inner(app, endpoint);
            app.kimi_effective_endpoint = effective_endpoint;
            app.kimi_confirmed_endpoint = endpoint;
            app.kimi_runtime_update_pending = false;
            super::settings::ui::refresh_open_settings_modals(app);
            let message = format!("✓ Kimi service: {}", kimi_endpoint_label(endpoint));
            if let Some(warning) = warning {
                app.show_toast(&format!(
                    "{message}; model refresh warning: {}",
                    scrub_error_for_toast(&warning),
                ));
            } else {
                app.show_toast(&format!(
                    "{message}; {}",
                    if credential_configured {
                        "models refreshed"
                    } else {
                        "API key required"
                    }
                ));
            }
            if !credential_configured {
                return vec![];
            }
            rebind_pending_kimi_sessions(app, effective_endpoint, generation)
        }
        TaskResult::SessionCreated {
            agent_id,
            session_id,
            models: new_models,
            scheduler_background_loops,
        } => {
            mark_runtime_pending_kimi_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_fireworks_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_deepseek_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_meta_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_opencode_go_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_openrouter_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_wafer_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_zai_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_runinfra_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_gemini_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_perplexity_session(app, agent_id, new_models.as_ref());
            let effects = handle_session_created(
                app,
                agent_id,
                session_id,
                new_models,
                scheduler_background_loops,
            );
            let effects = after_kimi_session_ready(app, agent_id, effects);
            let effects = after_fireworks_session_ready(app, agent_id, effects);
            let effects = after_deepseek_session_ready(app, agent_id, effects);
            let effects = after_meta_session_ready(app, agent_id, effects);
            let effects = after_opencode_go_session_ready(app, agent_id, effects);
            let effects = after_openrouter_session_ready(app, agent_id, effects);
            let effects = after_wafer_session_ready(app, agent_id, effects);
            let effects = after_zai_session_ready(app, agent_id, effects);
            {
                let effects = after_runinfra_session_ready(app, agent_id, effects);
                after_gemini_session_ready(app, agent_id, effects)
            }
        }
        TaskResult::SessionFailed {
            agent_id,
            error,
            timed_out,
        } => handle_session_failed(app, agent_id, error, timed_out),
        TaskResult::WorktreeSessionCreated {
            agent_id,
            session_id,
            worktree_path,
            session_cwd,
            models: new_models,
            scheduler_background_loops,
        } => {
            mark_runtime_pending_kimi_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_fireworks_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_deepseek_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_meta_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_opencode_go_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_openrouter_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_wafer_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_zai_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_runinfra_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_gemini_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_perplexity_session(app, agent_id, new_models.as_ref());
            let effects = handle_worktree_session_created(
                app,
                agent_id,
                session_id,
                worktree_path,
                session_cwd,
                new_models,
                scheduler_background_loops,
            );
            let effects = after_kimi_session_ready(app, agent_id, effects);
            let effects = after_fireworks_session_ready(app, agent_id, effects);
            let effects = after_deepseek_session_ready(app, agent_id, effects);
            let effects = after_meta_session_ready(app, agent_id, effects);
            let effects = after_opencode_go_session_ready(app, agent_id, effects);
            let effects = after_openrouter_session_ready(app, agent_id, effects);
            let effects = after_wafer_session_ready(app, agent_id, effects);
            let effects = after_zai_session_ready(app, agent_id, effects);
            {
                let effects = after_runinfra_session_ready(app, agent_id, effects);
                after_gemini_session_ready(app, agent_id, effects)
            }
        }
        TaskResult::WorktreeForked {
            agent_id,
            session_id,
            worktree_path,
            session_cwd,
            code_restored,
            restore_summary,
            restore_degree,
            resume_session_id,
        } => handle_worktree_forked(
            app,
            agent_id,
            session_id,
            worktree_path,
            session_cwd,
            code_restored,
            restore_summary,
            restore_degree,
            resume_session_id,
        ),
        TaskResult::WorktreeSessionFailed {
            agent_id,
            error,
            orphaned_worktree_root,
            timed_out,
        } => {
            handle_worktree_session_failed(app, agent_id, error, orphaned_worktree_root, timed_out)
        }
        TaskResult::ForkSessionReady {
            agent_id,
            new_session_id,
            cwd,
            parent_session_id,
        } => handle_fork_session_ready(app, agent_id, new_session_id, cwd, parent_session_id),
        TaskResult::ForkSessionFailed { agent_id, error } => {
            handle_fork_session_failed(app, agent_id, error)
        }
        TaskResult::BillingFetched {
            agent_id,
            balance,
            silent,
            subscription_tier,
            autotopup,
            nonce,
        } => handle_billing_fetched(
            app,
            agent_id,
            balance,
            silent,
            subscription_tier,
            autotopup,
            nonce,
        ),
        TaskResult::UsageFetched {
            agent_id,
            xai,
            codex,
        } => handle_usage_fetched(app, agent_id, xai, codex),
        TaskResult::BillingError {
            agent_id,
            error,
            silent,
            nonce,
        } => {
            let show_error = app.uses_xai_access_controls() && !silent;
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if let Some(state) = usage_modal_state_mut(agent)
                    && state.fetch_nonce == nonce
                {
                    state.billing_loading = false;
                    state.billing_error = Some(error.clone());
                }
                if show_error {
                    agent.scrollback.push_block(RenderBlock::System(
                        crate::scrollback::blocks::SystemMessageBlock::new(format!(
                            "Billing error: {error}"
                        )),
                    ));
                }
            }
            vec![]
        }
        TaskResult::AppBillingFetched { balance, autotopup } => {
            if app.uses_xai_access_controls() {
                app.credit_balance = balance;
                apply_auto_topup(&mut app.auto_topup, &autotopup);
            }
            vec![]
        }
        TaskResult::GateRefreshed { settings } => handle_gate_refreshed(app, settings),
        TaskResult::SessionLoaded {
            agent_id,
            session_id,
            models: new_models,
            code_restored,
            restore_summary,
            restore_degree,
            running_prompt_id,
            scheduler_background_loops,
        } => {
            mark_runtime_pending_kimi_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_fireworks_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_deepseek_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_meta_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_opencode_go_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_openrouter_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_wafer_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_zai_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_runinfra_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_gemini_session(app, agent_id, new_models.as_ref());
            mark_runtime_pending_perplexity_session(app, agent_id, new_models.as_ref());
            let effects = handle_session_loaded(
                app,
                agent_id,
                session_id,
                new_models,
                code_restored,
                restore_summary,
                restore_degree,
                running_prompt_id,
                scheduler_background_loops,
            );
            let effects = after_kimi_session_ready(app, agent_id, effects);
            let effects = after_fireworks_session_ready(app, agent_id, effects);
            let effects = after_deepseek_session_ready(app, agent_id, effects);
            let effects = after_meta_session_ready(app, agent_id, effects);
            let effects = after_opencode_go_session_ready(app, agent_id, effects);
            let effects = after_openrouter_session_ready(app, agent_id, effects);
            let effects = after_wafer_session_ready(app, agent_id, effects);
            let effects = after_zai_session_ready(app, agent_id, effects);
            {
                let effects = after_runinfra_session_ready(app, agent_id, effects);
                after_gemini_session_ready(app, agent_id, effects)
            }
        }
        TaskResult::SessionMetaFromDisk {
            agent_id,
            title,
            last_turn_summary,
            last_turn_summary_gen,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if let Some((raw, is_manual)) = title
                    && let Some(t) =
                        xai_grok_shell::session::persistence::sanitize_and_cap_title(&raw)
                {
                    if is_manual && agent.display_name.is_none() {
                        agent.display_name = Some(t.clone());
                    }
                    if agent.generated_session_title.is_none() {
                        agent.generated_session_title = Some(t);
                    }
                }
                if agent.last_turn_summary_gen == last_turn_summary_gen
                    && agent.last_turn_summary.is_none()
                {
                    agent.last_turn_summary = last_turn_summary;
                }
            }
            vec![]
        }
        TaskResult::SessionLoadFailed {
            agent_id,
            session_id,
            error,
        } => handle_session_load_failed(app, agent_id, session_id, error),
        TaskResult::CodexSessionLoadAuthRequired {
            agent_id,
            session_id,
        } => handle_codex_session_load_auth_required(app, agent_id, session_id),
        TaskResult::SessionListLoaded {
            cursor,
            next_cursor,
            host,
            generation,
            sessions,
            partial,
            scope,
            seq,
            query,
        } => handle_session_list_loaded(
            app,
            PickerRequest {
                host,
                generation,
                seq,
            },
            sessions,
            partial,
            scope,
            query,
            cursor,
            next_cursor,
        ),
        TaskResult::ForeignSessionsScanned { entries, seq } => {
            handle_foreign_sessions_scanned(app, entries, seq)
        }
        TaskResult::ForeignResumeCwdCanonicalized {
            requested_cwd,
            canonical_cwd,
            launch_token,
        } => {
            let accepted_cwd = canonical_cwd.clone();
            if app.accept_foreign_resume_canonical_cwd(launch_token, &requested_cwd, canonical_cwd)
                && let Some(canonical_cwd) = accepted_cwd
            {
                vec![Effect::DetectForeignResumeHint {
                    canonical_cwd,
                    compat: app.foreign_session_compat,
                    grok_home: xai_grok_tools::util::grok_home::grok_home(),
                    launch_token,
                }]
            } else {
                vec![]
            }
        }
        TaskResult::ForeignResumeHintDetected {
            canonical_cwd,
            launch_token,
            hint,
        } => {
            app.apply_foreign_resume_detection(launch_token, &canonical_cwd, hint);
            vec![]
        }
        TaskResult::SessionListFailed {
            cursor,
            host,
            generation,
            error,
            seq,
            query,
        } => handle_session_list_failed(
            app,
            PickerRequest {
                host,
                generation,
                seq,
            },
            error,
            query,
            cursor,
        ),
        TaskResult::SessionSearchDebounceExpired {
            host,
            generation,
            query,
            seq,
        } => handle_session_search_debounce_expired(
            app,
            PickerRequest {
                host,
                generation,
                seq,
            },
            query,
        ),
        TaskResult::RosterLoaded { sessions } => {
            app.leader_roster = sessions;
            app.dashboard_sessions_loading = false;
            vec![]
        }
        TaskResult::RosterFailed { error } => {
            tracing::debug!(error = %error, "leader roster fetch failed");
            app.dashboard_sessions_loading = false;
            vec![]
        }
        TaskResult::DashboardSessionsLoaded { sessions } => {
            app.dashboard_local_sessions = sessions;
            app.dashboard_sessions_loading = false;
            vec![]
        }
        TaskResult::WorkspaceSnapshotLoaded { store, snapshot } => {
            app.workspace_writes_disabled = !matches!(
                store.schema_state(),
                xai_grok_dashboard_store::SchemaState::Current
            );
            app.workspace_store = Some(store);
            app.workspace_snapshot = Some(snapshot);
            app.workspace_store_loading = false;
            app.workspace_write_in_flight = false;
            app.workspace_retry_metadata.clear();
            app.workspace_failed_metadata.clear();
            app.dashboard_sessions_loading = false;
            vec![]
        }
        TaskResult::WorkspaceSnapshotFailed { error } => {
            tracing::warn!(error = %error, "dashboard workspace load failed");
            app.workspace_store_loading = false;
            app.workspace_write_in_flight = false;
            app.dashboard_sessions_loading = false;
            app.show_toast(&format!("Could not load dashboard workspace: {error}"));
            vec![]
        }
        TaskResult::WorkspaceMembersUpserted {
            store,
            snapshot,
            failures,
            attempted,
        } => {
            app.workspace_writes_disabled = !matches!(
                store.schema_state(),
                xai_grok_dashboard_store::SchemaState::Current
            );
            app.workspace_write_in_flight = false;
            let snapshot = match snapshot {
                Ok(snapshot) => snapshot,
                Err(error) => {
                    let db_path = store.path().to_path_buf();
                    tracing::warn!(error = %error, "workspace snapshot after write failed");
                    app.workspace_store = None;
                    app.workspace_store_loading = true;
                    app.workspace_sync_requested = true;
                    app.show_toast("Dashboard workspace changed; refreshing");
                    return vec![Effect::LoadWorkspaceSnapshot { db_path }];
                }
            };
            app.workspace_store = Some(store);
            app.workspace_snapshot = Some(snapshot);
            let failed_ids: std::collections::HashSet<_> = failures
                .iter()
                .map(|failure| failure.session_id.clone())
                .collect();
            for member in &attempted {
                if !failed_ids.contains(member.key.session_id.as_ref()) {
                    app.workspace_retry_metadata.remove(&member.key.session_id);
                    app.workspace_failed_metadata.remove(&member.key.session_id);
                }
            }
            if !failures.is_empty() {
                let failure = &failures[0];
                tracing::warn!(
                    failed = failures.len(),
                    session_id = failure.session_id,
                    error = failure.error,
                    "dashboard workspace sync partially failed"
                );
                app.show_toast(&format!(
                    "Could not sync {} dashboard session{}",
                    failures.len(),
                    if failures.len() == 1 { "" } else { "s" }
                ));
            }
            if app.workspace_writes_disabled {
                app.workspace_sync_requested = false;
                app.show_toast("Dashboard workspace is read-only in this Open Grok version");
            } else {
                let mut request_retry = false;
                for member in attempted {
                    let Some(failure) = failures
                        .iter()
                        .find(|failure| failure.session_id == member.key.session_id.as_ref())
                    else {
                        continue;
                    };
                    let already_retried = app
                        .workspace_retry_metadata
                        .get(&member.key.session_id)
                        .is_some_and(|metadata| metadata == &member.metadata);
                    if failure.retryable && !already_retried {
                        app.workspace_retry_metadata
                            .insert(member.key.session_id.clone(), member.metadata.clone());
                        app.workspace_failed_metadata.remove(&member.key.session_id);
                        request_retry = true;
                    } else {
                        app.workspace_retry_metadata.remove(&member.key.session_id);
                        app.workspace_failed_metadata
                            .insert(member.key.session_id, member.metadata);
                    }
                }
                if request_retry {
                    app.workspace_sync_requested = true;
                }
            }
            vec![]
        }
        TaskResult::WorkspaceMembersUpsertTaskFailed { db_path, error } => {
            tracing::error!(error = %error, "dashboard workspace writer failed");
            app.workspace_store = None;
            app.workspace_write_in_flight = false;
            app.workspace_store_loading = true;
            app.show_toast("Dashboard workspace writer failed; reopening");
            vec![Effect::LoadWorkspaceSnapshot { db_path }]
        }
        TaskResult::CardDetailLoaded {
            host,
            generation,
            source,
            session_id,
            seq,
            detail,
        } => handle_card_detail_loaded(
            app,
            PickerRequest {
                host,
                generation,
                seq,
            },
            source,
            session_id,
            detail,
        ),
        TaskResult::SessionRestored {
            agent_id,
            local_session_id,
        } => {
            mark_runtime_pending_kimi_session(app, agent_id, None);
            mark_runtime_pending_fireworks_session(app, agent_id, None);
            mark_runtime_pending_deepseek_session(app, agent_id, None);
            mark_runtime_pending_meta_session(app, agent_id, None);
            mark_runtime_pending_opencode_go_session(app, agent_id, None);
            mark_runtime_pending_openrouter_session(app, agent_id, None);
            mark_runtime_pending_wafer_session(app, agent_id, None);
            mark_runtime_pending_zai_session(app, agent_id, None);
            mark_runtime_pending_runinfra_session(app, agent_id, None);
            mark_runtime_pending_gemini_session(app, agent_id, None);
            let effects = handle_session_restored(app, agent_id, local_session_id);
            let effects = after_kimi_session_ready(app, agent_id, effects);
            let effects = after_fireworks_session_ready(app, agent_id, effects);
            let effects = after_deepseek_session_ready(app, agent_id, effects);
            let effects = after_meta_session_ready(app, agent_id, effects);
            let effects = after_opencode_go_session_ready(app, agent_id, effects);
            let effects = after_openrouter_session_ready(app, agent_id, effects);
            let effects = after_wafer_session_ready(app, agent_id, effects);
            let effects = after_zai_session_ready(app, agent_id, effects);
            {
                let effects = after_runinfra_session_ready(app, agent_id, effects);
                after_gemini_session_ready(app, agent_id, effects)
            }
        }
        TaskResult::SessionRestoreFailed { agent_id, error } => {
            handle_session_restore_failed(app, agent_id, error)
        }
        TaskResult::SessionRestoreProgress { agent_id, message } => {
            if let Some(agent) = app.agents.get_mut(&agent_id)
                && !defer_to_open_reload_window(agent, agent_id, "SessionRestoreProgress")
            {
                agent.scrollback.push_block(RenderBlock::system(message));
            }
            vec![]
        }
        TaskResult::PromptResponse {
            agent_id,
            result,
            http_status,
            prompt_id,
        } => handle_prompt_response(app, agent_id, result, http_status, prompt_id),
        TaskResult::SwarmPromptSetupFailed {
            agent_id,
            prompt_id,
            text,
            error,
            pending_rollback_enabled,
        } => handle_swarm_prompt_setup_failed(
            app,
            agent_id,
            prompt_id,
            text,
            error,
            pending_rollback_enabled,
        ),
        TaskResult::SendPromptNowFailed {
            agent_id,
            session_id,
            prompt_id,
            error,
            blocks,
        } => {
            let sid = session_id.0.to_string();
            super::queue::retire_optimistic_echo(
                &mut app.optimistic_prompt_echoes,
                &mut app.shared_prompt_queues,
                &sid,
                &prompt_id,
            );
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                agent.shared_queue.retain(|e| e.id != prompt_id);
                agent.note_queue_echo_retired(&prompt_id);
                if agent.expect_send_now_cancel.as_deref() == Some(prompt_id.as_str())
                    || agent.follow_without_jump_prompt_id.as_deref() == Some(prompt_id.as_str())
                {
                    agent.clear_send_now_expectation();
                }
                agent.retire_send_now_painted_block(&prompt_id);
                let text = blocks
                    .iter()
                    .find_map(|b| match b {
                        acp::ContentBlock::Text(t) => Some(t.text.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                let id = agent.session.next_queue_id;
                agent.session.next_queue_id += 1;
                agent
                    .session
                    .pending_prompts
                    .push_front(crate::app::agent::QueuedPrompt {
                        wire_blocks: Some(blocks),
                        ..crate::app::agent::QueuedPrompt::plain(
                            id,
                            &text,
                            crate::app::agent::QueueEntryKind::Prompt,
                        )
                    });
                agent.show_toast(&format!("Send now failed — requeued: {error}"));
            }
            vec![]
        }
        TaskResult::PreferredModelPersisted { result } => {
            if let Err(err) = result
                && let Some(agent) = get_active_agent_mut(app)
            {
                agent.scrollback.push_block(RenderBlock::system(format!(
                    "Couldn't save preferred model: {err} (still active for this session)"
                )));
            }
            vec![]
        }
        TaskResult::CancelComplete => {
            tracing::trace!("Cancel notification sent successfully");
            vec![]
        }
        TaskResult::KillSubagentComplete {
            session_id,
            subagent_id,
            outcome,
        } => {
            if let SubagentKillOutcome::NothingLive { status } = outcome {
                let status = status.as_deref().unwrap_or("cancelled");
                crate::app::acp_handler::finalize_killed_subagent(
                    app,
                    &session_id,
                    &subagent_id,
                    status,
                );
            }
            vec![]
        }
        TaskResult::CompactComplete { agent_id, result } => {
            handle_compact_complete(app, agent_id, result)
        }
        TaskResult::MemoryFlushComplete { agent_id, result } => handle_memory_command_complete(
            app,
            agent_id,
            MemoryCommandKind::Flush,
            result.map(|r| (r.summary(), r.succeeded())),
        ),
        TaskResult::MemoryDreamComplete { agent_id, result } => handle_memory_command_complete(
            app,
            agent_id,
            MemoryCommandKind::Dream,
            result.map(|r| (r.summary(), r.succeeded())),
        ),
        TaskResult::ModelWindowSwitchComplete {
            agent_id,
            request_id,
            session_id,
            model_id,
            source_model_id,
            effort,
            window,
            result,
        } => {
            let Some(agent) = app.agents.get_mut(&agent_id) else {
                return vec![];
            };
            if agent.session.session_id.as_ref() != Some(&session_id)
                || agent.session.pending_context_switch.as_ref()
                    != Some(&(session_id.clone(), model_id.clone(), window, request_id))
                || !agent.session.model_switch_pending
            {
                return vec![];
            }
            agent.session.pending_context_switch = None;
            if agent.session.models.current != source_model_id {
                agent.session.model_switch_pending = false;
                return crate::app::dispatch::maybe_drain_queue(
                    agent,
                    &mut app.pending_image_notices,
                )
                .effects;
            }
            let success = result.is_ok();
            if success {
                agent.session.models.context_window_selection = Some(window.get());
            }
            let effects = dispatch_task_result(
                TaskResult::SwitchModelComplete {
                    agent_id,
                    session_id: None,
                    request_id: 0,
                    model_id: model_id.clone(),
                    effort,
                    service_tier: None,
                    result,
                    prev_model_id: None,
                },
                app,
            );
            if success
                && let Some(agent) = app.agents.get_mut(&agent_id)
                && agent.session.session_id.as_ref() == Some(&session_id)
                && agent.session.models.current.as_ref() == Some(&model_id)
            {
                agent.refresh_context_total();
                agent.scrollback.push_block(RenderBlock::system(format!(
                    "Context window set to {}",
                    crate::slash::commands::context_window::format_window(window.get())
                )));
            }
            effects
        }
        TaskResult::ContextWindowComplete {
            agent_id,
            request_id,
            session_id,
            model_id,
            effort,
            window,
            result,
        } => {
            let Some(agent) = app.agents.get_mut(&agent_id) else {
                return vec![];
            };
            if agent.session.session_id.as_ref() != Some(&session_id)
                || agent.session.pending_context_switch.as_ref()
                    != Some(&(session_id.clone(), model_id.clone(), window, request_id))
                || !agent.session.model_switch_pending
            {
                return vec![];
            }
            agent.session.pending_context_switch = None;
            if agent.session.models.current.as_ref() != Some(&model_id) {
                // A remote provider switch became authoritative while the request was in flight.
                // Never overwrite that selection; release only this request's hold.
                agent.session.model_switch_pending = false;
                return crate::app::dispatch::maybe_drain_queue(
                    agent,
                    &mut app.pending_image_notices,
                )
                .effects;
            }
            if result.is_ok() {
                let changed = agent.session.models.get_context_window() != Some(window.get());
                agent.session.models.context_window_selection = Some(window.get());
                agent.refresh_context_total();
                if changed {
                    agent.scrollback.push_block(RenderBlock::system(format!(
                        "Context window set to {}",
                        crate::slash::commands::context_window::format_window(window.get())
                    )));
                }
            }
            dispatch_task_result(
                TaskResult::SwitchModelComplete {
                    agent_id,
                    session_id: None,
                    request_id: 0,
                    model_id,
                    effort,
                    service_tier: None,
                    result,
                    prev_model_id: None,
                },
                app,
            )
        }
        TaskResult::SwitchModelComplete {
            agent_id,
            session_id,
            request_id,
            model_id,
            effort,
            service_tier,
            result,
            prev_model_id,
        } => {
            if request_id != 0 {
                let Some(ref sid) = session_id else {
                    return vec![];
                };
                let session_matches = app
                    .agents
                    .get(&agent_id)
                    .is_some_and(|agent| agent.session.session_id.as_ref() == Some(sid));
                if !session_matches
                    || !crate::app::effects::is_latest_model_switch_generation(sid, request_id)
                {
                    tracing::info!(
                        target: "model_switch",
                        ?agent_id,
                        request_id,
                        "ignoring stale SwitchModelComplete; newer switch or session superseded it"
                    );
                    return vec![];
                }
            }
            let switch_succeeded = result.is_ok();
            let target_provider = app
                .agents
                .get(&agent_id)
                .and_then(|agent| PrimaryProvider::for_model(&agent.session.models, &model_id));
            // A hold owned by the Fireworks pending set is released on leaving
            // Fireworks; every other hold (Kimi set, or a reconciliation-only
            // session flag) keeps the pre-Fireworks rule: released on leaving
            // Kimi.
            let held_by_fireworks = app.pending_fireworks_rebind_agents.contains(&agent_id);
            let held_by_deepseek = app.pending_deepseek_rebind_agents.contains(&agent_id);
            let held_by_meta = app.pending_meta_rebind_agents.contains(&agent_id);
            let held_by_opencode_go = app.pending_opencode_go_rebind_agents.contains(&agent_id);
            let held_by_openrouter = app.pending_openrouter_rebind_agents.contains(&agent_id);
            let held_by_wafer = app.pending_wafer_rebind_agents.contains(&agent_id);
            let held_by_zai = app.pending_zai_rebind_agents.contains(&agent_id);
            let held_by_runinfra = app.pending_runinfra_rebind_agents.contains(&agent_id);
            let held_by_gemini = app.pending_gemini_rebind_agents.contains(&agent_id);
            let left_kimi = switch_succeeded
                && !held_by_fireworks
                && !held_by_deepseek
                && !held_by_meta
                && !held_by_opencode_go
                && !held_by_openrouter
                && !held_by_wafer
                && !held_by_zai
                && !held_by_runinfra
                && !held_by_gemini
                && target_provider != Some(PrimaryProvider::Kimi);
            if left_kimi {
                app.cancel_pending_kimi_rebind(agent_id);
            }
            let left_fireworks = switch_succeeded
                && held_by_fireworks
                && target_provider != Some(PrimaryProvider::Fireworks);
            if left_fireworks {
                app.cancel_pending_fireworks_rebind(agent_id);
            }
            let left_deepseek = switch_succeeded
                && held_by_deepseek
                && target_provider != Some(PrimaryProvider::DeepSeek);
            if left_deepseek {
                app.cancel_pending_deepseek_rebind(agent_id);
            }
            let left_meta =
                switch_succeeded && held_by_meta && target_provider != Some(PrimaryProvider::Meta);
            if left_meta {
                app.cancel_pending_meta_rebind(agent_id);
            }
            let left_opencode_go = switch_succeeded
                && held_by_opencode_go
                && target_provider != Some(PrimaryProvider::OpenCodeGo);
            if left_opencode_go {
                app.cancel_pending_opencode_go_rebind(agent_id);
            }
            let left_openrouter = switch_succeeded
                && held_by_openrouter
                && target_provider != Some(PrimaryProvider::OpenRouter);
            if left_openrouter {
                app.cancel_pending_openrouter_rebind(agent_id);
            }
            let left_wafer = switch_succeeded
                && held_by_wafer
                && target_provider != Some(PrimaryProvider::Wafer);
            if left_wafer {
                app.cancel_pending_wafer_rebind(agent_id);
            }
            let left_zai =
                switch_succeeded && held_by_zai && target_provider != Some(PrimaryProvider::Zai);
            if left_zai {
                app.cancel_pending_zai_rebind(agent_id);
            }
            let left_runinfra = switch_succeeded
                && held_by_runinfra
                && target_provider != Some(PrimaryProvider::Runinfra);
            if left_runinfra {
                app.cancel_pending_runinfra_rebind(agent_id);
            }
            let left_gemini = switch_succeeded
                && held_by_gemini
                && target_provider != Some(PrimaryProvider::Gemini);
            if left_gemini {
                app.cancel_pending_gemini_rebind(agent_id);
            }
            let mut effects = handle_switch_model_complete(
                app,
                agent_id,
                model_id,
                effort,
                service_tier,
                result,
                prev_model_id,
            );
            if switch_succeeded {
                effects.extend(reconcile_pending_perplexity_session_after_model_switch(
                    app, agent_id,
                ));
            }
            if app.pending_kimi_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_kimi_sessions(
                    app,
                    app.kimi_effective_endpoint,
                    app.kimi_active_operation_generation,
                ));
            }
            if app.pending_fireworks_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_fireworks_sessions(
                    app,
                    app.fireworks_operation_generation,
                ));
            }
            if app.pending_deepseek_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_deepseek_sessions(
                    app,
                    app.deepseek_operation_generation,
                ));
            }
            if app.pending_meta_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_meta_sessions(
                    app,
                    app.meta_operation_generation,
                ));
            }
            if app.pending_opencode_go_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_opencode_go_sessions(
                    app,
                    app.opencode_go_operation_generation,
                ));
            }
            if app.pending_openrouter_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_openrouter_sessions(
                    app,
                    app.openrouter_operation_generation,
                ));
            }
            if app.pending_wafer_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_wafer_sessions(
                    app,
                    app.wafer_operation_generation,
                ));
            }
            if app.pending_zai_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_zai_sessions(
                    app,
                    app.zai_operation_generation,
                ));
            }
            if app.pending_runinfra_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_runinfra_sessions(
                    app,
                    app.runinfra_operation_generation,
                ));
            }
            if app.pending_gemini_rebind_agents.contains(&agent_id)
                && app.agents.get(&agent_id).is_some_and(|agent| {
                    agent.session.provider_rebind_pending && !agent.session.model_switch_pending
                })
            {
                effects.extend(rebind_pending_gemini_sessions(
                    app,
                    app.gemini_operation_generation,
                ));
            }
            effects
        }
        TaskResult::KimiModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            effective_endpoint,
            result,
        } => handle_kimi_model_rebind_complete(
            app,
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            effective_endpoint,
            result,
        ),
        TaskResult::FireworksApiKeyUpdated {
            configured,
            generation,
            stale,
            warning,
            error,
            models,
        } => {
            if stale || generation != app.fireworks_operation_generation {
                return vec![];
            }
            capture_fireworks_sessions_created_during_update(app);
            let storage_succeeded = error.is_none();
            if storage_succeeded {
                super::settings::disk_cache::set_cached_provider_api_key_stored(
                    xai_grok_shell::sampling::types::ModelProvider::Fireworks,
                    configured,
                );
            }
            super::settings::ui::refresh_open_settings_modals(app);
            let credential_status = super::settings::ui::fireworks_api_key_status();
            let runtime_apply_unconfirmed = warning.is_some() && models.is_none();
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not {} Fireworks AI API key: {}; queued Fireworks prompts remain paused",
                    if configured { "save" } else { "remove" },
                    scrub_error_for_toast(&error),
                ));
            } else {
                let message = if configured {
                    if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                        "✓ Fireworks AI API key saved to UI storage; environment key remains active"
                            .to_owned()
                    } else if warning.is_some() {
                        "✓ Fireworks AI API key saved".to_owned()
                    } else {
                        "✓ Fireworks AI API key saved; models refreshed".to_owned()
                    }
                } else if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                    "✓ UI-stored Fireworks AI API key cleared; environment key remains active"
                        .to_owned()
                } else {
                    "✓ UI-stored Fireworks AI API key cleared".to_owned()
                };
                if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "{message}; model query warning: {}{}",
                        scrub_error_for_toast(&warning),
                        if runtime_apply_unconfirmed {
                            "; queued Fireworks prompts remain paused"
                        } else {
                            ""
                        },
                    ));
                } else {
                    app.show_toast(&message);
                }
            }

            if !storage_succeeded {
                // Keep active Fireworks tabs fail-closed until retry.
                return vec![];
            }
            if runtime_apply_unconfirmed {
                // No ACP catalog means the runtime apply itself was not
                // confirmed. Keep the old sampler fail-closed until a retry
                // can reconcile it.
                return vec![];
            }

            app.fireworks_runtime_update_pending = false;
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
                super::settings::ui::refresh_open_settings_modals(app);
            }
            if !fireworks_credential_configured() {
                app.show_toast(&format!(
                    "✓ Fireworks AI API key {}; API key required and queued Fireworks prompts remain paused",
                    if configured { "saved" } else { "cleared" },
                ));
                return vec![];
            }

            // A loaded Fireworks session owns a sampler whose credential was
            // resolved when the session was created. Re-selecting the same
            // model rebuilds that sampler immediately after a save or clear,
            // so callers never have to restart the pager for the credential
            // change to take effect.
            rebind_pending_fireworks_sessions(app, generation)
        }
        TaskResult::FireworksModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            result,
        } => handle_fireworks_model_rebind_complete(
            app, agent_id, session_id, model_id, effort, generation, result,
        ),
        TaskResult::DeepSeekApiKeyUpdated {
            configured,
            generation,
            stale,
            warning,
            error,
            models,
        } => {
            if stale || generation != app.deepseek_operation_generation {
                return vec![];
            }
            capture_deepseek_sessions_created_during_update(app);
            let storage_succeeded = error.is_none();
            if storage_succeeded {
                super::settings::disk_cache::set_cached_provider_api_key_stored(
                    xai_grok_shell::sampling::types::ModelProvider::DeepSeek,
                    configured,
                );
            }
            super::settings::ui::refresh_open_settings_modals(app);
            let credential_status = super::settings::ui::deepseek_api_key_status();
            let runtime_apply_unconfirmed = warning.is_some() && models.is_none();
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not {} DeepSeek API key: {}; queued DeepSeek prompts remain paused",
                    if configured { "save" } else { "remove" },
                    scrub_error_for_toast(&error),
                ));
            } else {
                let message = if configured {
                    if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                        "✓ DeepSeek API key saved to UI storage; environment key remains active"
                            .to_owned()
                    } else if warning.is_some() {
                        "✓ DeepSeek API key saved".to_owned()
                    } else {
                        "✓ DeepSeek API key saved; models refreshed".to_owned()
                    }
                } else if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                    "✓ UI-stored DeepSeek API key cleared; environment key remains active"
                        .to_owned()
                } else {
                    "✓ UI-stored DeepSeek API key cleared".to_owned()
                };
                if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "{message}; model query warning: {}{}",
                        scrub_error_for_toast(&warning),
                        if runtime_apply_unconfirmed {
                            "; queued DeepSeek prompts remain paused"
                        } else {
                            ""
                        },
                    ));
                } else {
                    app.show_toast(&message);
                }
            }
            if !storage_succeeded || runtime_apply_unconfirmed {
                return vec![];
            }
            app.deepseek_runtime_update_pending = false;
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
                super::settings::ui::refresh_open_settings_modals(app);
            }
            if !deepseek_credential_configured() {
                app.show_toast(&format!(
                    "✓ DeepSeek API key {}; API key required and queued DeepSeek prompts remain paused",
                    if configured { "saved" } else { "cleared" },
                ));
                return vec![];
            }
            rebind_pending_deepseek_sessions(app, generation)
        }
        TaskResult::DeepSeekModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            result,
        } => handle_deepseek_model_rebind_complete(
            app, agent_id, session_id, model_id, effort, generation, result,
        ),
        TaskResult::MetaApiKeyUpdated {
            configured,
            generation,
            stale,
            warning,
            error,
            models,
        } => {
            if stale || generation != app.meta_operation_generation {
                return vec![];
            }
            capture_meta_sessions_created_during_update(app);
            let storage_succeeded = error.is_none();
            if storage_succeeded {
                super::settings::disk_cache::set_cached_provider_api_key_stored(
                    xai_grok_shell::sampling::types::ModelProvider::Meta,
                    configured,
                );
            }
            super::settings::ui::refresh_open_settings_modals(app);
            let credential_status = super::settings::ui::meta_api_key_status();
            let runtime_apply_unconfirmed = warning.is_some() && models.is_none();
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not {} Meta API key: {}; queued Meta prompts remain paused",
                    if configured { "save" } else { "remove" },
                    scrub_error_for_toast(&error),
                ));
            } else {
                let message = if configured {
                    if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                        "✓ Meta API key saved to UI storage; environment key remains active"
                            .to_owned()
                    } else if warning.is_some() {
                        "✓ Meta API key saved".to_owned()
                    } else {
                        "✓ Meta API key saved; models refreshed".to_owned()
                    }
                } else if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                    "✓ UI-stored Meta API key cleared; environment key remains active".to_owned()
                } else {
                    "✓ UI-stored Meta API key cleared".to_owned()
                };
                if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "{message}; model query warning: {}{}",
                        scrub_error_for_toast(&warning),
                        if runtime_apply_unconfirmed {
                            "; queued Meta prompts remain paused"
                        } else {
                            ""
                        },
                    ));
                } else {
                    app.show_toast(&message);
                }
            }
            if !storage_succeeded || runtime_apply_unconfirmed {
                return vec![];
            }
            app.meta_runtime_update_pending = false;
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
                super::settings::ui::refresh_open_settings_modals(app);
            }
            if !meta_credential_configured() {
                app.show_toast(&format!(
                    "✓ Meta API key {}; API key required and queued Meta prompts remain paused",
                    if configured { "saved" } else { "cleared" },
                ));
                return vec![];
            }
            rebind_pending_meta_sessions(app, generation)
        }
        TaskResult::MetaModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            result,
        } => handle_meta_model_rebind_complete(
            app, agent_id, session_id, model_id, effort, generation, result,
        ),
        TaskResult::WaferApiKeyUpdated {
            configured,
            generation,
            stale,
            warning,
            error,
            models,
        } => {
            if stale || generation != app.wafer_operation_generation {
                return vec![];
            }
            capture_wafer_sessions_created_during_update(app);
            let storage_succeeded = error.is_none();
            if storage_succeeded {
                super::settings::disk_cache::set_cached_provider_api_key_stored(
                    xai_grok_shell::sampling::types::ModelProvider::Wafer,
                    configured,
                );
            }
            super::settings::ui::refresh_open_settings_modals(app);
            let credential_status = super::settings::ui::wafer_api_key_status();
            let runtime_apply_unconfirmed = warning.is_some() && models.is_none();
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not {} Wafer AI API key: {}; queued Wafer prompts remain paused",
                    if configured { "save" } else { "remove" },
                    scrub_error_for_toast(&error),
                ));
            } else {
                let message = if configured {
                    if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                        "✓ Wafer AI API key saved to UI storage; environment key remains active"
                            .to_owned()
                    } else if warning.is_some() {
                        "✓ Wafer AI API key saved".to_owned()
                    } else {
                        "✓ Wafer AI API key saved; models refreshed".to_owned()
                    }
                } else if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                    "✓ UI-stored Wafer AI API key cleared; environment key remains active"
                        .to_owned()
                } else {
                    "✓ UI-stored Wafer AI API key cleared".to_owned()
                };
                if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "{message}; model query warning: {}{}",
                        scrub_error_for_toast(&warning),
                        if runtime_apply_unconfirmed {
                            "; queued Wafer prompts remain paused"
                        } else {
                            ""
                        },
                    ));
                } else {
                    app.show_toast(&message);
                }
            }
            if !storage_succeeded || runtime_apply_unconfirmed {
                return vec![];
            }
            app.wafer_runtime_update_pending = false;
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
                super::settings::ui::refresh_open_settings_modals(app);
            }
            if !wafer_credential_configured() {
                app.show_toast(&format!(
                    "✓ Wafer AI API key {}; API key required and queued Wafer prompts remain paused",
                    if configured { "saved" } else { "cleared" },
                ));
                return vec![];
            }
            rebind_pending_wafer_sessions(app, generation)
        }
        TaskResult::WaferModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            result,
        } => handle_wafer_model_rebind_complete(
            app, agent_id, session_id, model_id, effort, generation, result,
        ),
        TaskResult::ZaiApiKeyUpdated {
            configured,
            generation,
            stale,
            warning,
            error,
            models,
        } => {
            if stale || generation != app.zai_operation_generation {
                return vec![];
            }
            capture_zai_sessions_created_during_update(app);
            let storage_succeeded = error.is_none();
            if storage_succeeded {
                super::settings::disk_cache::set_cached_provider_api_key_stored(
                    xai_grok_shell::sampling::types::ModelProvider::Zai,
                    configured,
                );
            }
            super::settings::ui::refresh_open_settings_modals(app);
            let credential_status = super::settings::ui::zai_api_key_status();
            let runtime_apply_unconfirmed = warning.is_some() && models.is_none();
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not {} Z AI API key: {}; queued Z AI prompts remain paused",
                    if configured { "save" } else { "remove" },
                    scrub_error_for_toast(&error),
                ));
            } else {
                let message = if configured {
                    if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                        "✓ Z AI API key saved to UI storage; environment key remains active"
                            .to_owned()
                    } else if warning.is_some() {
                        "✓ Z AI API key saved".to_owned()
                    } else {
                        "✓ Z AI API key saved; models refreshed".to_owned()
                    }
                } else if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                    "✓ UI-stored Z AI API key cleared; environment key remains active".to_owned()
                } else {
                    "✓ UI-stored Z AI API key cleared".to_owned()
                };
                if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "{message}; model query warning: {}{}",
                        scrub_error_for_toast(&warning),
                        if runtime_apply_unconfirmed {
                            "; queued Z AI prompts remain paused"
                        } else {
                            ""
                        },
                    ));
                } else {
                    app.show_toast(&message);
                }
            }
            if !storage_succeeded || runtime_apply_unconfirmed {
                return vec![];
            }
            app.zai_runtime_update_pending = false;
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
                super::settings::ui::refresh_open_settings_modals(app);
            }
            let mut effects = Vec::new();
            if settings_modal_is_open(app) {
                effects.push(crate::app::actions::Effect::QueryCustomModels {
                    generation: super::settings::setters::current_custom_models_generation(),
                });
            }
            if !zai_credential_configured() {
                app.show_toast(&format!(
                    "✓ Z AI API key {}; API key required and queued Z AI prompts remain paused",
                    if configured { "saved" } else { "cleared" },
                ));
                return effects;
            }
            effects.extend(rebind_pending_zai_sessions(app, generation));
            effects
        }
        TaskResult::ZaiModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            result,
        } => handle_zai_model_rebind_complete(
            app, agent_id, session_id, model_id, effort, generation, result,
        ),
        TaskResult::RuninfraApiKeyUpdated {
            configured,
            generation,
            stale,
            warning,
            error,
            models,
        } => {
            if stale || generation != app.runinfra_operation_generation {
                return vec![];
            }
            capture_runinfra_sessions_created_during_update(app);
            let storage_succeeded = error.is_none();
            if storage_succeeded {
                super::settings::disk_cache::set_cached_provider_api_key_stored(
                    xai_grok_shell::sampling::types::ModelProvider::Runinfra,
                    configured,
                );
            }
            super::settings::ui::refresh_open_settings_modals(app);
            let credential_status = super::settings::ui::runinfra_api_key_status();
            let runtime_apply_unconfirmed = warning.is_some() && models.is_none();
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not {} RunInfra API key: {}; queued RunInfra prompts remain paused",
                    if configured { "save" } else { "remove" },
                    scrub_error_for_toast(&error),
                ));
            } else {
                let message = if configured {
                    if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                        "✓ RunInfra API key saved to UI storage; environment key remains active"
                            .to_owned()
                    } else if warning.is_some() {
                        "✓ RunInfra API key saved".to_owned()
                    } else {
                        "✓ RunInfra API key saved; models refreshed".to_owned()
                    }
                } else if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                    "✓ UI-stored RunInfra API key cleared; environment key remains active"
                        .to_owned()
                } else {
                    "✓ UI-stored RunInfra API key cleared".to_owned()
                };
                if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "{message}; model query warning: {}{}",
                        scrub_error_for_toast(&warning),
                        if runtime_apply_unconfirmed {
                            "; queued RunInfra prompts remain paused"
                        } else {
                            ""
                        },
                    ));
                } else {
                    app.show_toast(&message);
                }
            }
            if !storage_succeeded || runtime_apply_unconfirmed {
                return vec![];
            }
            app.runinfra_runtime_update_pending = false;
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
                super::settings::ui::refresh_open_settings_modals(app);
            }
            let mut effects = Vec::new();
            if settings_modal_is_open(app) {
                effects.push(crate::app::actions::Effect::QueryCustomModels {
                    generation: super::settings::setters::current_custom_models_generation(),
                });
            }
            if !runinfra_credential_configured() {
                app.show_toast(&format!(
                    "✓ RunInfra API key {}; API key required and queued RunInfra prompts remain paused",
                    if configured { "saved" } else { "cleared" },
                ));
                return effects;
            }
            effects.extend(rebind_pending_runinfra_sessions(app, generation));
            effects
        }
        TaskResult::RuninfraModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            result,
        } => handle_runinfra_model_rebind_complete(
            app, agent_id, session_id, model_id, effort, generation, result,
        ),
        TaskResult::GeminiApiKeyUpdated {
            configured,
            generation,
            stale,
            warning,
            error,
            models,
        } => {
            if stale || generation != app.gemini_operation_generation {
                return vec![];
            }
            capture_gemini_sessions_created_during_update(app);
            let storage_succeeded = error.is_none();
            if storage_succeeded {
                super::settings::disk_cache::set_cached_provider_api_key_stored(
                    xai_grok_shell::sampling::types::ModelProvider::Gemini,
                    configured,
                );
            }
            super::settings::ui::refresh_open_settings_modals(app);
            let credential_status = super::settings::ui::gemini_api_key_status();
            let runtime_apply_unconfirmed = warning.is_some() && models.is_none();
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not {} Google Gemini API key: {}; queued Google Gemini prompts remain paused",
                    if configured { "save" } else { "remove" },
                    scrub_error_for_toast(&error),
                ));
            } else {
                let message = if configured {
                    if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                        "✓ Google Gemini API key saved to UI storage; environment key remains active"
                            .to_owned()
                    } else if warning.is_some() {
                        "✓ Google Gemini API key saved".to_owned()
                    } else {
                        "✓ Google Gemini API key saved; models refreshed".to_owned()
                    }
                } else if credential_status == crate::settings::SecretStatus::EnvironmentOverride {
                    "✓ UI-stored Google Gemini API key cleared; environment key remains active"
                        .to_owned()
                } else {
                    "✓ UI-stored Google Gemini API key cleared".to_owned()
                };
                if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "{message}; model query warning: {}{}",
                        scrub_error_for_toast(&warning),
                        if runtime_apply_unconfirmed {
                            "; queued Google Gemini prompts remain paused"
                        } else {
                            ""
                        },
                    ));
                } else {
                    app.show_toast(&message);
                }
            }
            if !storage_succeeded || runtime_apply_unconfirmed {
                return vec![];
            }
            app.gemini_runtime_update_pending = false;
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
                super::settings::ui::refresh_open_settings_modals(app);
            }
            let mut effects = Vec::new();
            if settings_modal_is_open(app) {
                effects.push(crate::app::actions::Effect::QueryCustomModels {
                    generation: super::settings::setters::current_custom_models_generation(),
                });
            }
            if !gemini_credential_configured() {
                app.show_toast(&format!(
                    "✓ Google Gemini API key {}; API key required and queued Google Gemini prompts remain paused",
                    if configured { "saved" } else { "cleared" },
                ));
                return effects;
            }
            effects.extend(rebind_pending_gemini_sessions(app, generation));
            effects
        }
        TaskResult::GeminiModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            result,
        } => handle_gemini_model_rebind_complete(
            app, agent_id, session_id, model_id, effort, generation, result,
        ),
        TaskResult::CustomModelsUpdated {
            generation,
            stale,
            warning,
            error,
            models,
            custom_models,
        } => {
            // A custom-provider wizard save rides this lane. Resolve it before
            // the shared staleness guard: the wizard matches its own save
            // generation exactly, so a newer unrelated mutation must not strand
            // the wizard on the checklist waiting for a result that already
            // arrived.
            super::custom_provider::note_custom_provider_save(app, generation, &error, &warning);
            if stale || generation < super::settings::setters::current_custom_models_generation() {
                return vec![];
            }
            if error.is_none() {
                crate::settings::store_cached_custom_models(custom_models.clone());
                super::settings::setters::apply_custom_models_list(app, custom_models);
            }
            let catalog_applied = models.is_some();
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
            }
            super::settings::ui::refresh_open_settings_modals(app);
            if let Some(error) = error {
                app.show_toast(&format!(
                    "✗ Could not update custom models: {}",
                    scrub_error_for_toast(&error),
                ));
            } else if catalog_applied {
                if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "✓ Custom models updated; warning: {}",
                        scrub_error_for_toast(&warning),
                    ));
                } else {
                    app.show_toast("✓ Custom models updated");
                }
            } else if let Some(warning) = warning {
                app.show_toast(&format!(
                    "Custom models list warning: {}",
                    scrub_error_for_toast(&warning),
                ));
            }
            vec![]
        }
        TaskResult::CustomProviderDiscovered {
            generation,
            error,
            response,
        } => super::custom_provider::handle_custom_provider_discovered(
            app, generation, &error, &response,
        ),
        TaskResult::OpenCodeGoModelsUpdated {
            configured,
            mutation,
            generation,
            stale,
            warning,
            error,
            models,
            catalog,
            enabled_models,
        } => {
            if stale || generation != app.opencode_go_operation_generation {
                return vec![];
            }
            if mutation {
                capture_opencode_go_sessions_created_during_update(app);
            }
            let operation_succeeded = error.is_none();
            let runtime_apply_unconfirmed = mutation && warning.is_some() && models.is_none();

            if operation_succeeded && models.is_some() {
                app.opencode_go_models = catalog;
                app.opencode_go_enabled_models = enabled_models;
            }
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
            }
            if operation_succeeded && let Some(stored) = configured {
                super::settings::disk_cache::set_cached_provider_api_key_stored(
                    xai_grok_shell::sampling::types::ModelProvider::OpenCodeGo,
                    stored,
                );
            }
            super::settings::ui::refresh_open_settings_modals(app);

            if !mutation {
                if let Some(error) = error {
                    app.show_toast(&format!(
                        "Could not query OpenCode Go models: {}",
                        scrub_error_for_toast(&error),
                    ));
                } else if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "OpenCode Go model query warning: {}",
                        scrub_error_for_toast(&warning),
                    ));
                }
                return vec![];
            }

            if let Some(error) = error {
                let operation = if configured.is_some() {
                    "update OpenCode Go API key"
                } else {
                    "update enabled OpenCode Go models"
                };
                app.show_toast(&format!(
                    "✗ Could not {operation}: {}; queued OpenCode Go prompts remain paused",
                    scrub_error_for_toast(&error),
                ));
                return vec![];
            }

            let message = match configured {
                Some(true) => {
                    if super::settings::ui::opencode_go_api_key_status()
                        == crate::settings::SecretStatus::EnvironmentOverride
                    {
                        "✓ OpenCode Go API key saved to UI storage; environment key remains active"
                            .to_owned()
                    } else if warning.is_some() {
                        "✓ OpenCode Go API key saved".to_owned()
                    } else {
                        "✓ OpenCode Go API key saved; models queried".to_owned()
                    }
                }
                Some(false) => {
                    if super::settings::ui::opencode_go_api_key_status()
                        == crate::settings::SecretStatus::EnvironmentOverride
                    {
                        "✓ UI-stored OpenCode Go API key cleared; environment key remains active"
                            .to_owned()
                    } else {
                        "✓ UI-stored OpenCode Go API key cleared".to_owned()
                    }
                }
                None => "✓ OpenCode Go enabled models updated".to_owned(),
            };
            if let Some(warning) = warning {
                app.show_toast(&format!(
                    "{message}; model query warning: {}{}",
                    scrub_error_for_toast(&warning),
                    if runtime_apply_unconfirmed {
                        "; queued OpenCode Go prompts remain paused"
                    } else {
                        ""
                    },
                ));
            } else {
                app.show_toast(&message);
            }

            if !operation_succeeded || runtime_apply_unconfirmed {
                return vec![];
            }
            app.opencode_go_runtime_update_pending = false;
            if !opencode_go_credential_configured() {
                app.show_toast(
                    "OpenCode Go API key required; queued OpenCode Go prompts remain paused",
                );
                return vec![];
            }
            rebind_pending_opencode_go_sessions(app, generation)
        }
        TaskResult::OpenCodeGoModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            result,
        } => handle_opencode_go_model_rebind_complete(
            app, agent_id, session_id, model_id, effort, generation, result,
        ),
        TaskResult::OpenRouterModelsUpdated {
            configured,
            mutation,
            generation,
            stale,
            warning,
            error,
            models,
            catalog,
            enabled_models,
        } => {
            if stale || generation != app.openrouter_operation_generation {
                return vec![];
            }
            if mutation {
                capture_openrouter_sessions_created_during_update(app);
            }
            let operation_succeeded = error.is_none();
            let runtime_apply_unconfirmed = mutation && warning.is_some() && models.is_none();

            if operation_succeeded && models.is_some() {
                app.openrouter_models = catalog;
                app.openrouter_enabled_models = enabled_models;
            }
            if let Some(models) = models {
                apply_catalog_to_sessions(app, models);
            }
            if operation_succeeded && let Some(stored) = configured {
                super::settings::disk_cache::set_cached_provider_api_key_stored(
                    xai_grok_shell::sampling::types::ModelProvider::OpenRouter,
                    stored,
                );
            }
            super::settings::ui::refresh_open_settings_modals(app);

            if !mutation {
                if let Some(error) = error {
                    app.show_toast(&format!(
                        "Could not query OpenRouter models: {}",
                        scrub_error_for_toast(&error),
                    ));
                } else if let Some(warning) = warning {
                    app.show_toast(&format!(
                        "OpenRouter model query warning: {}",
                        scrub_error_for_toast(&warning),
                    ));
                }
                return vec![];
            }

            if let Some(error) = error {
                let operation = if configured.is_some() {
                    "update OpenRouter API key"
                } else {
                    "update enabled OpenRouter models"
                };
                app.show_toast(&format!(
                    "✗ Could not {operation}: {}; queued OpenRouter prompts remain paused",
                    scrub_error_for_toast(&error),
                ));
                return vec![];
            }

            let message = match configured {
                Some(true) => {
                    if super::settings::ui::openrouter_api_key_status()
                        == crate::settings::SecretStatus::EnvironmentOverride
                    {
                        "✓ OpenRouter API key saved to UI storage; environment key remains active"
                            .to_owned()
                    } else if warning.is_some() {
                        "✓ OpenRouter API key saved".to_owned()
                    } else {
                        "✓ OpenRouter API key saved; models queried".to_owned()
                    }
                }
                Some(false) => {
                    if super::settings::ui::openrouter_api_key_status()
                        == crate::settings::SecretStatus::EnvironmentOverride
                    {
                        "✓ UI-stored OpenRouter API key cleared; environment key remains active"
                            .to_owned()
                    } else {
                        "✓ UI-stored OpenRouter API key cleared".to_owned()
                    }
                }
                None => "✓ OpenRouter enabled models updated".to_owned(),
            };
            if let Some(warning) = warning {
                app.show_toast(&format!(
                    "{message}; model query warning: {}{}",
                    scrub_error_for_toast(&warning),
                    if runtime_apply_unconfirmed {
                        "; queued OpenRouter prompts remain paused"
                    } else {
                        ""
                    },
                ));
            } else {
                app.show_toast(&message);
            }

            if !operation_succeeded || runtime_apply_unconfirmed {
                return vec![];
            }
            app.openrouter_runtime_update_pending = false;
            if !openrouter_credential_configured() {
                app.show_toast(
                    "OpenRouter API key required; queued OpenRouter prompts remain paused",
                );
                return vec![];
            }
            rebind_pending_openrouter_sessions(app, generation)
        }
        TaskResult::OpenRouterModelRebindComplete {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            result,
        } => handle_openrouter_model_rebind_complete(
            app, agent_id, session_id, model_id, effort, generation, result,
        ),
        TaskResult::BgTaskKilled {
            session_id,
            task_id,
            outcome,
        } => handle_bg_task_killed(app, session_id, task_id, outcome),
        TaskResult::BgTaskKillFailed {
            session_id,
            task_id,
            error,
        } => {
            tracing::warn!(task_id = %task_id, error = %error, "Failed to kill bg task");
            if let Some((session, _)) = task_view_by_session_id(app, &session_id) {
                clear_pending_kill(session, &task_id);
            }
            vec![]
        }
        TaskResult::ChangelogFetched { markdown, entries } => {
            app.changelog_markdown = markdown;
            app.changelog_bullets =
                xai_grok_shell::util::changelog::bullets_from_entries(&entries, 3);
            vec![]
        }
        TaskResult::ClipboardAttachmentProbed {
            ctx,
            image,
            file_urls,
        } => {
            let is_clipboard_key = ctx.source.is_clipboard_key();
            let primary_hint_eligible = is_clipboard_key
                && !app.screen_mode.is_minimal()
                && crate::clipboard::x11_primary_guidance_available();
            let target = ctx.target.clone();
            let wrap_text = if is_clipboard_key {
                ctx.source.text().map(str::to_owned)
            } else {
                None
            };
            let completion = apply_clipboard_paste_result(ctx, image, file_urls, app);
            let should_request_wrap_host_image = wrap_host_image_request_eligible(completion)
                && is_clipboard_key
                && wrap_host_image_sink_active()
                && !wrap_text.as_deref().is_some_and(|t| !t.trim().is_empty());
            let mut effects = drain_clipboard_target(&target, app);
            if should_request_wrap_host_image {
                // Defer the private OSC write on `stderr` to `app/effects/` so
                // dispatch stays pure (no direct terminal/stderr I/O).
                effects.push(Effect::RequestWrapHostClipboardImage {
                    target,
                    primary_hint_eligible,
                    completion,
                });
            } else {
                maybe_show_x11_primary_paste_hint(primary_hint_eligible, completion, &target, app);
                if let ClipboardPasteCompletion::Failed(failure) = completion {
                    show_clipboard_failure(&target, failure, app);
                }
            }
            effects
        }
        TaskResult::PromptImagePreviewPrepared => vec![],
        TaskResult::DoctorFixPlanned { target, result } => {
            let Some(target) = current_doctor_target(app, &target) else {
                deliver_doctor_message(
                    app,
                    target.agent_id,
                    "This fix was cancelled because the session changed. Run `/doctor fix` again."
                        .to_owned(),
                );
                return vec![];
            };
            match result {
                Ok(DoctorPlanningOutcome::Listing(listing)) => {
                    deliver_doctor_message(app, target.agent_id, listing);
                }
                Ok(DoctorPlanningOutcome::Plan(plan)) => {
                    super::prompt::open_doctor_fix_question(app, target, plan);
                }
                Ok(DoctorPlanningOutcome::RunLocally(command)) => {
                    deliver_doctor_message(
                        app,
                        target.agent_id,
                        format!(
                            "This fix configures your local computer, not this SSH session.\nOn your local computer, run: {command}"
                        ),
                    );
                }
                Err(error) => deliver_doctor_message(
                    app,
                    target.agent_id,
                    if error.starts_with("Could not prepare the fix:") {
                        error
                    } else {
                        format!("Could not prepare the fix: {error}")
                    },
                ),
            }
            vec![]
        }
        TaskResult::DoctorFixApplied { target, result } => {
            let message = match result {
                Ok(outcome) => crate::diagnostics::format_fix_success(&outcome),
                Err(error) if error.starts_with("Could not apply the fix:") => error,
                Err(error) => format!("Could not apply the fix: {error}"),
            };
            deliver_doctor_message(app, target.agent_id, message);
            vec![]
        }
        TaskResult::AnnouncementsHiddenPersisted { result } => {
            if let Err(e) = result {
                tracing::warn!("Failed to persist announcements hidden state: {}", e);
            }
            vec![]
        }
        TaskResult::PromptHistoryLoaded { agent_id, prompts } => {
            use xai_grok_tools::implementations::skills::skill::extract_skill_display_text;
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                agent.session.prompt_history_loading = false;
                let fetched: Vec<String> = prompts
                    .into_iter()
                    .map(|p| extract_skill_display_text(&p).unwrap_or(p))
                    .collect();
                let local: std::collections::HashSet<String> = agent
                    .session
                    .prompt_history
                    .iter()
                    .flat_map(|p| {
                        let t = p.trim();
                        [t.to_owned(), t.strip_prefix("! ").unwrap_or(t).to_owned()]
                    })
                    .collect();
                let local_entries = agent.session.prompt_history.len();
                let fetched_entries = fetched.len();
                agent
                    .session
                    .prompt_history
                    .extend(fetched.into_iter().filter(|p| !local.contains(p.trim())));
                agent
                    .session
                    .prompt_history
                    .truncate(crate::app::agent::PROMPT_HISTORY_CAP);
                tracing::info!(
                    history.local_entries = local_entries,
                    history.fetched_entries = fetched_entries,
                    history.merged_entries = agent.session.prompt_history.len(),
                    "history.fetch_merged"
                );
                if agent.prompt.history_search.is_active() {
                    let history = agent.combined_prompt_history();
                    agent.prompt.history_search.refresh_items(&history);
                    if !agent.prompt.history_search.is_browse() {
                        let query = agent.prompt.text().to_owned();
                        agent.prompt.history_search.update_query(&query);
                    }
                }
            }
            vec![]
        }
        TaskResult::AuthComplete { request_seq, meta } => {
            handle_auth_complete(app, request_seq, meta)
        }
        TaskResult::AuthFailed { request_seq, error } => {
            if let AuthState::Authenticating {
                request_seq: current_seq,
                ..
            } = &app.auth_state
                && *current_seq == request_seq
            {
                let startup_xai_choice = app.auth_return_view.is_none()
                    && app.primary_provider == crate::app::app_view::PrimaryProvider::Xai
                    && app.startup_provider_selection
                        == Some(crate::app::app_view::PrimaryProvider::Xai);
                if startup_xai_choice {
                    app.clear_xai_access_controls();
                    app.startup_provider_selection = None;
                    app.auth_state = AuthState::ProviderChoice {
                        error: Some(format!("xAI Grok login failed: {error}")),
                    };
                    app.welcome_menu_index = Some(0);
                } else {
                    app.auth_state = AuthState::Pending { error: Some(error) };
                }
                app.auth_code_input.reset();
            }
            vec![]
        }
        TaskResult::AuthUrlReady {
            request_seq,
            auth_url,
            external,
            mode,
        } => handle_auth_url_ready(app, request_seq, auth_url, external, mode),
        TaskResult::AuthCodeSubmitted { .. } => vec![],
        TaskResult::AuthCancelComplete => vec![],
        TaskResult::McpsListLoaded {
            agent_id,
            modal_generation,
            result,
        } => {
            use crate::views::extensions_modal::{ExtensionsTab, TabDataState};
            if let Some(agent) = app.agents.get_mut(&agent_id)
                && let Some(ref mut modal) = agent.extensions_modal
                && modal.matches_generation(modal_generation)
            {
                modal.mcps_data = match result {
                    Ok(response) => TabDataState::Loaded(response),
                    Err(e) => TabDataState::Error(e),
                };
                if modal.active_tab == ExtensionsTab::McpServers
                    && modal.active_mutation_tab.is_none()
                    && (modal.mcps_awaiting_refresh || modal.pending_action.is_some())
                {
                    modal.mcps_awaiting_refresh = false;
                    modal.clear_pending_action_for_tab(ExtensionsTab::McpServers);
                }
            }
            vec![]
        }
        TaskResult::McpAuthTriggerDone {
            agent_id,
            server_name,
            result,
        } => handle_mcp_auth_trigger_done(app, agent_id, server_name, result),
        TaskResult::McpSetupSubmitDone {
            agent_id,
            server_name,
            result,
        } => handle_mcp_setup_submit_done(app, agent_id, server_name, result),
        TaskResult::HooksListLoaded {
            agent_id,
            modal_generation,
            result,
        } => handle_hooks_list_loaded(app, agent_id, modal_generation, result),
        TaskResult::PluginsListLoaded {
            agent_id,
            modal_generation,
            result,
        } => handle_plugins_list_loaded(app, agent_id, modal_generation, result),
        TaskResult::MemoryListLoaded { agent_id, result } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                match result {
                    Ok(_)
                        if !matches!(
                            agent.active_modal,
                            None | Some(crate::views::modal::ActiveModal::MemoryBrowser { .. })
                        ) => {}
                    Ok(listing) => {
                        agent.active_modal =
                            Some(crate::views::modal::ActiveModal::MemoryBrowser {
                                state: Box::new(
                                    crate::views::memory_modal::MemoryModalState::from_listing(
                                        listing,
                                    ),
                                ),
                            });
                    }
                    Err(error) => {
                        agent.scrollback.push_block(RenderBlock::system(error));
                    }
                }
            }
            vec![]
        }
        TaskResult::MemoryToggleResult { agent_id, result } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if let Some(crate::views::modal::ActiveModal::MemoryBrowser { state }) =
                    agent.active_modal.as_mut()
                {
                    state.apply_toggle_result(result);
                } else {
                    let text = match result {
                        Ok(response) => response.message,
                        Err(error) => error,
                    };
                    agent.scrollback.push_block(RenderBlock::system(text));
                }
            }
            vec![]
        }
        TaskResult::MemoryForgetResult {
            agent_id,
            path,
            result,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id)
                && let Some(crate::views::modal::ActiveModal::MemoryBrowser { state }) =
                    agent.active_modal.as_mut()
            {
                state.apply_forget_result(&path, result);
            }
            vec![]
        }
        TaskResult::HooksActionResult { agent_id, result }
        | TaskResult::PluginsActionResult { agent_id, result }
        | TaskResult::MarketplaceActionResult { agent_id, result } => {
            dispatch_action_result(app, agent_id, result)
        }
        TaskResult::CtaPluginInstallDone {
            agent_id,
            plugin_name,
            result,
        } => handle_cta_plugin_install_done(app, agent_id, plugin_name, result),
        TaskResult::CtaPluginReloadDone {
            agent_id,
            plugin_name,
            result,
        } => handle_cta_plugin_reload_done(app, agent_id, plugin_name, result),
        TaskResult::PluginCtaMcpsLoaded {
            agent_id,
            plugin_name,
            result,
        } => handle_plugin_cta_mcps_loaded(app, agent_id, plugin_name, result),
        TaskResult::CtaInstalledDismissTimeout {
            agent_id,
            plugin_name,
        } => {
            use crate::app::agent_view::CtaPhase;
            if let Some(agent) = app.agents.get_mut(&agent_id)
                && let CtaPhase::Installed { name } = &agent.plugin_cta.phase
                && *name == plugin_name
            {
                agent.plugin_cta.phase = CtaPhase::Hidden;
            }
            vec![]
        }
        TaskResult::McpToggleDone { agent_id, result } => {
            handle_mcp_toggle_done(app, agent_id, result)
        }
        TaskResult::MarketplaceUpdatesAvailable { agent_id, updates } => {
            handle_marketplace_updates_available(app, agent_id, updates)
        }
        TaskResult::MarketplaceListLoaded {
            agent_id,
            modal_generation,
            result,
        } => handle_marketplace_list_loaded(app, agent_id, modal_generation, result),
        TaskResult::PluginCtaCatalogLoaded { agent_id, result } => {
            handle_plugin_cta_catalog_loaded(app, agent_id, result)
        }
        TaskResult::SkillsListLoaded {
            agent_id,
            session_id,
            fetch,
            result,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id)
                && agent.session.session_id.as_ref() == Some(&session_id)
                && let Some(ref mut modal) = agent.extensions_modal
                && modal.show_skills_listing(fetch, result)
            {
                modal.clear_pending_action_for_tab(
                    crate::views::extensions_modal::ExtensionsTab::Skills,
                );
            }
            vec![]
        }
        TaskResult::WorkflowsListLoaded {
            agent_id,
            session_id,
            result,
        } => {
            use crate::views::extensions_modal::TabDataState;
            if let Some(agent) = app.agents.get_mut(&agent_id)
                && agent.session.session_id.as_ref() == Some(&session_id)
                && let Some(ref mut modal) = agent.extensions_modal
            {
                modal.workflows_data = match result {
                    Ok(workflows) => TabDataState::Loaded(workflows),
                    Err(e) => TabDataState::Error(e),
                };
            }
            vec![]
        }
        TaskResult::SkillsToggleDone {
            agent_id,
            session_id,
            fetch,
            result,
        } => handle_skills_toggle_done(app, agent_id, session_id, fetch, result),
        TaskResult::ShareSessionComplete {
            agent_id,
            share_url,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                agent
                    .scrollback
                    .push_block(crate::scrollback::block::RenderBlock::system(format!(
                        "Session shared: {share_url}"
                    )));
            }
            vec![]
        }
        TaskResult::ShareSessionFailed { agent_id, error } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                agent
                    .scrollback
                    .push_block(crate::scrollback::block::RenderBlock::system(format!(
                        "Couldn't share session: {error}"
                    )));
            }
            vec![]
        }
        TaskResult::SessionAgentNameResolved {
            agent_id,
            agent_name,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                agent.session_agent_name = agent_name.clone();
                if let Some(modal) = agent.agents_modal.as_mut() {
                    modal.active_agent = agent_name;
                }
            }
            vec![]
        }
        TaskResult::SessionInfoComplete {
            agent_id,
            session_id,
            info,
            text,
            nonce,
        } => {
            let minimal = app.screen_mode.is_minimal();
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if agent.session.session_id.as_ref() != Some(&session_id) {
                    return vec![];
                }
                if let Some(state) = usage_modal_state_mut(agent)
                    && state.fetch_nonce != nonce
                {
                    return vec![];
                }
                agent.session_agent_name = info.data.agent_name.clone();
                if let Some(modal) = agent.agents_modal.as_mut() {
                    modal.active_agent = info.data.agent_name.clone();
                }
                agent.apply_full_context_info(info.data.context);
                if let Some(state) = usage_modal_state_mut(agent) {
                    state.session_text = Some(text);
                    state.session_error = None;
                } else if minimal {
                    push_and_page_flip(
                        &mut agent.scrollback,
                        crate::scrollback::block::RenderBlock::system(text),
                    );
                }
            }
            vec![]
        }
        TaskResult::SessionInfoFailed {
            agent_id,
            session_id,
            error,
            nonce,
        } => {
            let minimal = app.screen_mode.is_minimal();
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if agent.session.session_id.as_ref() != Some(&session_id) {
                    return vec![];
                }
                if let Some(state) = usage_modal_state_mut(agent) {
                    if state.fetch_nonce == nonce {
                        state.session_error = Some(error);
                    }
                } else if minimal {
                    push_and_page_flip(
                        &mut agent.scrollback,
                        crate::scrollback::block::RenderBlock::system(format!(
                            "Couldn't load session info: {error}"
                        )),
                    );
                }
            }
            vec![]
        }
        TaskResult::CodingDataSharingUpdated {
            agent_id,
            opted_in,
            seq,
        } => handle_coding_data_sharing_updated(app, agent_id, opted_in, seq),
        TaskResult::CodingDataSharingFailed {
            agent_id,
            error,
            seq,
        } => handle_coding_data_sharing_failed(app, agent_id, error, seq),
        TaskResult::RenameSessionComplete {
            agent_id,
            title,
            generation,
            binding_epoch,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if agent.session_binding_epoch != binding_epoch {
                    return vec![];
                }
                agent.finish_title_mutation(generation, true);
                if agent.title_mutation_generation != generation {
                    return vec![];
                }
                let safe = crate::views::session_title::sanitize_display_text(&title);
                agent
                    .scrollback
                    .push_block(crate::scrollback::block::RenderBlock::system(format!(
                        "Session renamed to \"{safe}\""
                    )));
            }
            vec![]
        }
        TaskResult::RenameSessionFailed {
            agent_id,
            error,
            generation,
            binding_epoch,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if agent.session_binding_epoch != binding_epoch {
                    return vec![];
                }
                agent.finish_title_mutation(generation, false);
                if agent.title_mutation_generation == generation {
                    agent.title_pending_rename = None;
                }
                agent
                    .scrollback
                    .push_block(crate::scrollback::block::RenderBlock::system(format!(
                        "Couldn't rename session: {error}"
                    )));
            }
            vec![]
        }
        TaskResult::ResetSessionTitleComplete {
            agent_id,
            generation,
            binding_epoch,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if agent.session_binding_epoch != binding_epoch {
                    return vec![];
                }
                agent.finish_title_mutation(generation, true);
                if agent.title_mutation_generation != generation {
                    return vec![];
                }
                agent.title_unpin_committed = false;
                agent
                    .scrollback
                    .push_block(crate::scrollback::block::RenderBlock::system(
                        "Session title reset to auto",
                    ));
            }
            vec![]
        }
        TaskResult::ResetSessionTitleFailed {
            agent_id,
            error,
            previous_display_name: _,
            previous_generated_title: _,
            generation,
            binding_epoch,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if agent.session_binding_epoch != binding_epoch {
                    return vec![];
                }
                let committed =
                    agent.title_mutation_generation == generation && agent.title_unpin_committed;
                agent.finish_title_mutation(generation, committed);
                if committed {
                    agent.title_unpin_committed = false;
                    agent
                        .scrollback
                        .push_block(crate::scrollback::block::RenderBlock::system(
                            "Session title reset to auto",
                        ));
                } else {
                    agent
                        .scrollback
                        .push_block(crate::scrollback::block::RenderBlock::system(format!(
                            "Couldn't reset session title: {error}"
                        )));
                }
            }
            vec![]
        }
        TaskResult::DeleteSessionComplete {
            source,
            session_id,
            after,
        } => {
            use crate::app::actions::AfterSessionDelete;
            remove_session_from_pickers(
                app,
                &source,
                &session_id,
                after != AfterSessionDelete::Stay,
            );
            if after == AfterSessionDelete::Stay {
                app.dashboard_local_sessions
                    .retain(|entry| entry.session_id != session_id);
                app.leader_roster
                    .retain(|entry| entry.session_id != session_id);
                app.show_toast("Session deleted");
                return vec![];
            }
            let sid = acp::SessionId::new(session_id.clone());
            let to_remove: Vec<_> = app
                .agents
                .iter()
                .filter(|(_, agent)| agent.session.session_id.as_ref() == Some(&sid))
                .map(|(id, _)| *id)
                .collect();
            let foreground =
                matches!(app.active_view, ActiveView::Agent(id) if to_remove.contains(&id));
            let roster_row = crate::views::dashboard::DashboardRowId::Roster {
                session_id: session_id.clone(),
            };
            let closed_rows: Vec<_> = to_remove
                .iter()
                .copied()
                .map(crate::views::dashboard::DashboardRowId::TopLevel)
                .chain(std::iter::once(roster_row))
                .collect();
            let selected = app.dashboard.as_ref().and_then(|d| d.selected.clone());
            let neighbor = if after == AfterSessionDelete::Dashboard
                && let Some(sel) = selected.as_ref().filter(|sel| closed_rows.contains(sel))
            {
                super::dashboard::dashboard_neighbor_row(app, sel)
            } else {
                None
            };
            app.dashboard_local_sessions
                .retain(|entry| entry.session_id != session_id);
            app.leader_roster
                .retain(|entry| entry.session_id != session_id);
            let attached_was_removed = app
                .dashboard
                .as_ref()
                .and_then(|d| d.attached_agent)
                .is_some_and(|id| to_remove.contains(&id));
            for id in to_remove {
                remove_agent_and_cleanup(app, id);
            }
            let mut effects = unregister_session_effect(Some(sid));
            if after == AfterSessionDelete::Dashboard {
                if let Some(d) = app.dashboard.as_mut() {
                    d.delete_confirm = None;
                    if attached_was_removed {
                        d.close_popup();
                    }
                    let selected_closed = d
                        .selected
                        .as_ref()
                        .is_some_and(|sel| closed_rows.contains(sel));
                    match (selected_closed, neighbor) {
                        (true, Some(n)) => d.focus_row(n),
                        (true, None) => d.focus_new_agent_button(),
                        _ => {}
                    }
                }
                if foreground {
                    super::dashboard::ensure_dashboard_state(app);
                    app.active_view = ActiveView::AgentDashboard;
                }
            } else if foreground && after == AfterSessionDelete::Welcome {
                effects.extend(dispatch_exit_session(app));
            }
            app.show_toast("Session deleted");
            effects
        }
        TaskResult::DeleteSessionFailed {
            source,
            session_id,
            error,
        } => {
            tracing::warn!(source, session_id = %session_id, error = %error, "session delete failed");
            app.show_toast(&format!("Couldn't delete session: {error}"));
            vec![]
        }
        TaskResult::ContextInfoComplete {
            agent_id,
            session_id,
            info,
            nonce,
        } => handle_context_info_complete(app, agent_id, &session_id, info, nonce),
        TaskResult::ContextInfoFailed {
            agent_id,
            session_id,
            error,
            nonce,
        } => {
            let minimal = app.screen_mode.is_minimal();
            let Some(agent) = app.agents.get_mut(&agent_id) else {
                return vec![];
            };
            if agent.session.session_id.as_ref() != Some(&session_id) {
                return vec![];
            }
            if let Some(state) = usage_modal_state_mut(agent) {
                if state.fetch_nonce == nonce {
                    state.context_error = Some(error);
                }
            } else if minimal {
                push_and_page_flip(
                    &mut agent.scrollback,
                    crate::scrollback::block::RenderBlock::system(format!(
                        "Couldn't load context info: {error}"
                    )),
                );
            }
            vec![]
        }
        TaskResult::SessionUsageComplete {
            agent_id,
            session_id,
            usage,
            nonce,
        } => handle_session_usage_result(
            app,
            agent_id,
            &session_id,
            crate::app::status_blocks::session_usage_block_text(&usage),
            nonce,
        ),
        TaskResult::SessionUsageFailed {
            agent_id,
            session_id,
            error,
            nonce,
        } => handle_session_usage_result(
            app,
            agent_id,
            &session_id,
            format!("Couldn't load session usage: {error}"),
            nonce,
        ),
        TaskResult::SessionCacheComplete {
            agent_id,
            session_id,
            cache,
        } => handle_session_cache_result(
            app,
            agent_id,
            &session_id,
            crate::app::status_blocks::session_cache_block_text(&cache),
        ),
        TaskResult::SessionCacheFailed {
            agent_id,
            session_id,
            error,
        } => handle_session_cache_result(
            app,
            agent_id,
            &session_id,
            format!("Couldn't load prompt cache telemetry: {error}"),
        ),
        TaskResult::FeedbackComplete {
            agent_id,
            origin,
            outcome,
            trace_upload_token: _,
        } => {
            if let crate::app::actions::FeedbackSendOrigin::Modal {
                submission_id,
                modal_id,
                is_draft,
            } = origin
                && let Some(agent) = app.agents.get_mut(&agent_id)
            {
                let _ = agent.take_parked_feedback_trace_consent(submission_id);
                if is_draft {
                    let has_matching_modal = agent
                        .feedback_modal
                        .as_ref()
                        .is_some_and(|modal| modal.matches_id(modal_id));
                    if has_matching_modal {
                        match outcome {
                            xai_grok_shell::session::FeedbackOutcome::Submitted => {
                                agent.feedback_modal = None;
                                agent.promote_pending_elicitation();
                                agent.scrollback.push_block(
                                    crate::scrollback::block::RenderBlock::system(
                                        super::notes::FEEDBACK_THANKS_NOTICE.to_owned(),
                                    ),
                                );
                            }
                            xai_grok_shell::session::FeedbackOutcome::SubmittedCleanupFailed => {
                                if let Some(modal) = agent.feedback_modal.as_mut() {
                                    modal.mark_draft_cleanup_failed();
                                }
                            }
                            xai_grok_shell::session::FeedbackOutcome::LocalOnly => {
                                if let Some(modal) = agent.feedback_modal.as_mut() {
                                    modal.mark_draft_send_error(
                                        "Feedback was saved locally but was not sent. The draft was kept."
                                            .to_owned(),
                                    );
                                }
                            }
                            _ => {
                                if let Some(modal) = agent.feedback_modal.as_mut() {
                                    modal.mark_draft_send_error(
                                        "Feedback was enqueued, but the response did not arrive in time."
                                            .to_owned(),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            vec![]
        }
        TaskResult::FeedbackFailed {
            agent_id,
            origin,
            feedback_text: _,
            image_count: _,
            error,
        } => {
            let Some(agent) = app.agents.get_mut(&agent_id) else {
                return vec![];
            };
            let failure = format!("Couldn't send feedback: {error}");
            if let crate::app::actions::FeedbackSendOrigin::Modal {
                submission_id,
                modal_id,
                is_draft,
            } = origin
            {
                let _ = agent.take_parked_feedback_trace_consent(submission_id);
                if is_draft {
                    if let Some(modal) = agent
                        .feedback_modal
                        .as_mut()
                        .filter(|modal| modal.matches_id(modal_id))
                    {
                        modal.mark_draft_send_error(format!("{failure}. The draft was kept."));
                    } else {
                        agent
                            .scrollback
                            .push_block(crate::scrollback::block::RenderBlock::system(failure));
                    }
                    return vec![];
                }
            }
            agent
                .scrollback
                .push_block(crate::scrollback::block::RenderBlock::system(failure));
            vec![]
        }
        TaskResult::FeedbackDraftListComplete {
            agent_id,
            modal_id,
            generation,
            result,
        } => {
            if let Some(modal) = app
                .agents
                .get_mut(&agent_id)
                .and_then(|agent| agent.feedback_modal.as_mut())
            {
                match result {
                    Ok(rows) => modal.apply_draft_list(modal_id, generation, rows),
                    Err(error) => modal.fail_draft_list(modal_id, generation, error),
                }
            }
            vec![]
        }
        TaskResult::FeedbackDraftLoadComplete {
            agent_id,
            load,
            result,
        } => {
            let session_id = app
                .agents
                .get(&agent_id)
                .and_then(|agent| agent.session.session_id.clone());
            let session_dir = session_id.as_ref().and_then(|sid| {
                xai_grok_shell::session::persistence::find_session_dir_by_id(sid.0.as_ref())
            });
            let request = app
                .agents
                .get_mut(&agent_id)
                .and_then(|agent| agent.feedback_modal.as_mut())
                .and_then(|modal| {
                    match result {
                        Ok(draft) => {
                            let draft_id = draft.id.clone();
                            let applied = modal.apply_draft_load(&load, draft);
                            if applied {
                                if let Some(session_dir) = session_dir.as_deref() {
                                    super::inline_feedback::attach_saved_draft_images(
                                        modal,
                                        session_dir,
                                        &draft_id,
                                    );
                                }
                                modal.recapture_write_baseline();
                            }
                        }
                        Err(error) => modal.fail_draft_load(&load, error),
                    }
                    modal.take_pending_request()
                });
            match (session_id, request) {
                (Some(session_id), Some(request)) => {
                    vec![Effect::FeedbackDraftRequest {
                        agent_id,
                        session_id,
                        request,
                    }]
                }
                _ => vec![],
            }
        }
        TaskResult::FeedbackDraftDeleteComplete {
            agent_id,
            delete,
            result,
        } => {
            if let Some(modal) = app
                .agents
                .get_mut(&agent_id)
                .and_then(|agent| agent.feedback_modal.as_mut())
            {
                match result {
                    Ok(()) => modal.apply_draft_delete(&delete),
                    Err(error) => modal.fail_draft_delete(&delete, error),
                }
            }
            vec![]
        }
        TaskResult::FeedbackDraftUpdateComplete {
            agent_id,
            update,
            result,
        } => {
            if let Some(modal) = app
                .agents
                .get_mut(&agent_id)
                .and_then(|agent| agent.feedback_modal.as_mut())
            {
                modal.apply_draft_update_complete(
                    &update,
                    result.as_ref().err().map(String::as_str),
                );
            }
            vec![]
        }
        TaskResult::FeedbackImageRehydrated {
            agent_id,
            modal_id,
            image_identity,
            result,
        } => {
            let is_active = app.active_view == ActiveView::Agent(agent_id);
            let resume = app
                .agents
                .get_mut(&agent_id)
                .and_then(|agent| agent.feedback_modal.as_mut())
                .filter(|modal| modal.matches_id(modal_id))
                .is_some_and(|modal| {
                    modal.apply_rehydrated_image(image_identity, result);
                    is_active && modal.take_deferred_submit()
                });
            if resume {
                dispatch(
                    crate::app::actions::Action::SubmitFeedbackModal { modal_id },
                    app,
                )
            } else {
                vec![]
            }
        }
        TaskResult::MemoryNoteSaved { agent_id, result } => {
            handle_memory_note_saved(app, agent_id, result)
        }
        TaskResult::MemoryNoteRewritten {
            agent_id,
            result,
            nonce,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id)
                && let Ok(markdown) = result
                && let Some(crate::views::modal::ActiveModal::RememberNoteReview {
                    ref mut enhanced_content,
                    ref mut cached_lines,
                    rewrite_nonce,
                    ..
                }) = agent.active_modal
                && rewrite_nonce == nonce
            {
                *enhanced_content = Some(markdown);
                *cached_lines = None;
            }
            vec![]
        }
        TaskResult::BundleStatusReady {
            has_cache,
            version,
            personas,
            roles,
            agents,
            skills,
            persona_details,
            role_details,
        } => {
            app.bundle_state.has_cache = has_cache;
            app.bundle_state.version = version.unwrap_or_default();
            app.bundle_state.personas = personas;
            app.bundle_state.roles = roles;
            app.bundle_state.agents = agents;
            app.bundle_state.skills = skills;
            app.bundle_state.persona_details = persona_details;
            app.bundle_state.role_details = role_details;
            vec![]
        }
        TaskResult::BundleStatusFailed { error } => {
            tracing::warn!(error = %error, "bundle status fetch failed");
            vec![]
        }
        TaskResult::CatalogEntryReady {
            kind,
            name,
            content,
        } => {
            if let ActiveView::Agent(id) = app.active_view
                && let Some(agent) = app.agents.get_mut(&id)
            {
                let title = format!("{kind}: {name}");
                agent.block_viewer = Some(
                    crate::views::block_viewer::BlockViewerPane::for_plain_text(&title, &content),
                );
            }
            vec![]
        }
        TaskResult::CatalogEntryFailed { error } => {
            tracing::warn!(error = %error, "catalog entry fetch failed");
            if let ActiveView::Agent(id) = app.active_view
                && let Some(agent) = app.agents.get_mut(&id)
            {
                agent
                    .scrollback
                    .push_block(RenderBlock::system(format!("Couldn't load entry: {error}")));
            }
            vec![]
        }
        TaskResult::BtwResponse {
            agent_id,
            result,
            minimal_request_id,
            fullscreen_request_id,
            skipped_image_numbers,
        } => handle_btw_response(
            app,
            agent_id,
            result,
            minimal_request_id,
            fullscreen_request_id,
            &skipped_image_numbers,
        ),
        TaskResult::InterjectQueued { .. } => vec![],
        TaskResult::WorkingDirectoryMutated {
            agent_id,
            remove,
            changed,
            directories,
            error,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                if let Some(error) = error {
                    agent.show_toast(&format!(
                        "Couldn't {} working directory: {error}",
                        if remove { "remove" } else { "add" }
                    ));
                } else if !changed {
                    agent.show_toast(if remove {
                        "Directory was not in the working set"
                    } else {
                        "Directory already in the working set"
                    });
                } else if directories.is_empty() {
                    agent.show_toast("Working set is back to the session directory only");
                } else {
                    let noun = if directories.len() == 1 {
                        "directory"
                    } else {
                        "directories"
                    };
                    agent.show_toast(&format!("Working {noun}: {}", directories.join(", ")));
                }
            }
            vec![]
        }
        TaskResult::RecapRequested {
            session_id,
            auto,
            error,
        } => {
            if let Some(error) = error {
                tracing::debug!(%error, "recap request failed");
                if !auto
                    && let Some(agent) = find_agent_by_session_id(&mut app.agents, &session_id.0)
                    && let Some(pending_id) = agent.pending_recap_entry.take()
                {
                    agent.scrollback.remove_entry(pending_id);
                    agent.show_toast(super::recap_unavailable_toast(
                        super::scrollback_has_user_messages(&agent.scrollback),
                    ));
                }
            }
            vec![]
        }
        TaskResult::InterjectFailed {
            agent_id,
            error,
            remaining,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                for (text, interjection_id, _blocks) in remaining.into_iter().rev() {
                    agent.self_interjection_ids.remove(&interjection_id);
                    if let Some(entry_id) =
                        agent.interjection_painted_blocks.remove(&interjection_id)
                    {
                        agent.scrollback.remove_entry(entry_id);
                    }
                    let images = agent
                        .interjection_retry_images
                        .remove(&interjection_id)
                        .unwrap_or_default();
                    let id = agent.session.next_queue_id;
                    agent.session.next_queue_id += 1;
                    agent
                        .session
                        .pending_prompts
                        .push_front(crate::app::agent::QueuedPrompt {
                            id,
                            text,
                            kind: crate::app::agent::QueueEntryKind::Prompt,
                            wire_blocks: None,
                            images,
                            display_as_skill: false,
                            task_id: None,
                            human_schedule: None,
                            chip_elements: Vec::new(),
                            skill_token_ranges: Vec::new(),
                            combined_texts: Vec::new(),
                        });
                }
                agent.show_toast(&format!("Interjection failed — requeued: {error}"));
            }
            vec![]
        }
        TaskResult::AvailableCommandsRefreshed { agent_id, commands } => {
            if !commands.is_empty()
                && let Some(agent) = app.agents.get_mut(&agent_id)
            {
                agent.session.available_commands = commands;
                agent.session.available_commands_generation += 1;
                super::super::acp_handler::refresh_workflow_run_capabilities(agent);
            }
            vec![]
        }
        TaskResult::StatusLineCommandFinished { id, outcome } => {
            app.on_status_line_command_finished(id, outcome);
            vec![]
        }
        TaskResult::AgentsPluginRegistryLoaded {
            agent_id,
            request_id,
            result,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id)
                && let Some(modal) = agent.agents_modal.as_mut()
            {
                modal.apply_plugin_catalog(request_id, result);
            }
            vec![]
        }
        TaskResult::AuthCopyFeedbackTimeout { generation } => {
            if generation == app.auth_clipboard_feedback_generation {
                app.auth_clipboard_delivery = None;
            }
            vec![]
        }
        TaskResult::PaywallCheckTick => {
            let timed_out = app
                .paywall_check_started
                .is_some_and(|t| t.elapsed() >= PAYWALL_AUTO_CHECK_TIMEOUT);
            if !app.has_access() && !timed_out {
                vec![
                    Effect::CheckSubscription { verify: None },
                    Effect::SchedulePaywallCheck,
                ]
            } else {
                vec![]
            }
        }
        TaskResult::CheckSubscriptionComplete { verify, meta } => {
            handle_check_subscription_complete(app, verify, meta)
        }
        TaskResult::GateVerifyTimeout { generation } => handle_gate_verify_timeout(app, generation),
        TaskResult::CreditLimitRecheckComplete { agent_id, meta } => {
            handle_credit_limit_recheck_complete(app, agent_id, meta)
        }
        TaskResult::LogoutComplete {
            xai_targets,
            codex_targets,
            codex_account,
        } => {
            app.startup_xai_ready = false;
            app.startup_xai_auth_meta = None;
            app.access_gate_shown_logged = false;
            app.announcement_cta_impressions_logged.clear();
            app.gate = None;
            app.pending_gate_verification = None;
            app.last_subscription_check_at = None;
            app.login_method_id = None;
            ensure_login_method(app);
            app.auth_clipboard_delivery = None;
            let active_agent_id = match app.active_view {
                ActiveView::Agent(id) => Some(id),
                _ => None,
            };
            let active_xai_removed = active_agent_id
                .is_some_and(|id| xai_targets.iter().any(|target| target.agent_id == id));
            let mut effects = xai_targets
                .iter()
                .filter_map(|target| target.session_id.clone())
                .map(|session_id| Effect::UnregisterActiveSession { session_id })
                .collect::<Vec<_>>();
            if active_xai_removed {
                let _ = dispatch_exit_session(app);
            }
            for target in &xai_targets {
                super::session::modal::remove_agent_and_cleanup(app, target.agent_id);
            }

            if let Some(account) = codex_account {
                // The fallback decision was validated before xAI's logout
                // broadcast, so models/update ordering cannot change it.
                app.startup_codex_account = Some(account);
                app.sync_usage_command_visibility();
                app.primary_provider = PrimaryProvider::Codex;
                app.clear_xai_access_controls();
                app.auth_state = AuthState::Done;
                let surviving_codex = codex_targets
                    .iter()
                    .map(|target| target.agent_id)
                    .find(|id| app.agents.contains_key(id));
                if active_xai_removed {
                    if let Some(id) = surviving_codex {
                        switch_to_agent(app, id, SwitchCause::Picker);
                    } else {
                        show_welcome(app);
                    }
                }
                app.welcome_prompt_focused = app.has_access();
                app.show_toast("xAI Grok disconnected. ChatGPT Codex remains connected.");
                return effects;
            }

            // Neither provider is authenticated. Any snapshotted Codex tabs
            // are invalid too; close them and return to the side-by-side
            // provider chooser rather than an xAI-only login state.
            app.startup_codex_account = None;
            app.sync_usage_command_visibility();
            app.codex_resume_auth_pending = false;
            let active_codex_removed = active_agent_id
                .is_some_and(|id| codex_targets.iter().any(|target| target.agent_id == id));
            if active_codex_removed && !active_xai_removed {
                let _ = dispatch_exit_session(app);
            }
            effects.extend(
                codex_targets
                    .iter()
                    .filter_map(|target| target.session_id.clone())
                    .map(|session_id| Effect::UnregisterActiveSession { session_id }),
            );
            for target in &codex_targets {
                super::session::modal::remove_agent_and_cleanup(app, target.agent_id);
            }
            app.primary_provider = PrimaryProvider::Xai;
            app.clear_xai_access_controls();
            app.auth_state = AuthState::ProviderChoice {
                error: Some(
                    "xAI Grok is disconnected. Sign in to ChatGPT Codex or xAI Grok to continue."
                        .to_string(),
                ),
            };
            show_welcome(app);
            app.welcome_menu_index = Some(0);
            app.welcome_prompt_focused = false;
            effects
        }
        TaskResult::AntigravityLoginUrlReady {
            agent_id,
            url,
            opened,
            copied,
            shown,
        } => {
            if opened {
                app.show_toast("Complete Antigravity sign-in in your browser.");
            } else if let Some(url) = url {
                if let Some(agent_id) = agent_id
                    && let Some(agent) = app.agents.get_mut(&agent_id)
                {
                    agent.active_modal = Some(crate::views::modal::ActiveModal::DocViewer {
                        title: "Antigravity sign-in".to_owned(),
                        content: format!("Complete Google sign-in using this link:\n\n{}", url.0),
                        scroll: 0,
                        window: crate::views::modal_window::ModalWindowState::new(),
                        cached_lines: None,
                        previous_palette: None,
                        standalone: true,
                    });
                } else if copied {
                    app.show_toast("Antigravity sign-in link copied to clipboard.");
                } else {
                    app.show_toast("Could not open Antigravity sign-in. Use open-grok login --antigravity in a terminal.");
                }
            }
            if let Some(shown) = shown {
                let _ = shown.send(());
            }
            vec![]
        }
        TaskResult::AntigravityAuthComplete {
            agent_id,
            logout,
            result,
        } => {
            if let Some(agent_id) = agent_id
                && let Some(agent) = app.agents.get_mut(&agent_id)
                && matches!(&agent.active_modal, Some(crate::views::modal::ActiveModal::DocViewer { title, .. }) if title == "Antigravity sign-in")
            {
                agent.active_modal = None;
            }
            let message = match (logout, result) {
                (false, Ok(())) => "Antigravity connected.".to_owned(),
                (true, Ok(())) => "Antigravity disconnected.".to_owned(),
                (false, Err(error)) => format!("Antigravity login failed: {error}"),
                (true, Err(error)) => format!("Antigravity logout failed: {error}"),
            };
            push_codex_auth_result(app, agent_id, message);
            vec![]
        }
        TaskResult::CodexLoginUrlReady {
            agent_id,
            purpose,
            authorization_url,
        } => {
            if let Some(authorization_url) = authorization_url {
                match purpose {
                    crate::app::actions::CodexLoginPurpose::Independent => {
                        push_codex_auth_result(
                            app,
                            agent_id,
                            format!(
                                "Could not open a browser automatically. Open this URL to connect OpenAI Codex:\n{authorization_url}"
                            ),
                        );
                    }
                    crate::app::actions::CodexLoginPurpose::Startup { request_seq }
                    | crate::app::actions::CodexLoginPurpose::SessionResume { request_seq } => {
                        if let AuthState::Authenticating {
                            request_seq: current_seq,
                            auth_url,
                            ..
                        } = &mut app.auth_state
                            && *current_seq == request_seq
                        {
                            *auth_url = Some(authorization_url);
                        }
                    }
                }
            }
            Vec::new()
        }
        TaskResult::CodexLoginComplete {
            agent_id,
            purpose,
            result,
            models,
        } => match purpose {
            crate::app::actions::CodexLoginPurpose::Independent => {
                if let Ok(account) = &result {
                    app.startup_codex_account = Some(account.clone());
                    app.sync_usage_command_visibility();
                }
                let effects = if result.is_ok()
                    && let Some(models) = models
                {
                    apply_codex_login_models(app, models)
                } else {
                    Vec::new()
                };
                let message = match result {
                    Ok(account) => {
                        let mut details = Vec::new();
                        if let Some(email) = account.email.filter(|value| !value.trim().is_empty())
                        {
                            details.push(email);
                        }
                        if let Some(plan) =
                            account.plan_type.filter(|value| !value.trim().is_empty())
                        {
                            details.push(format!("{plan} plan"));
                        }
                        if details.is_empty() {
                            "OpenAI Codex connected.".to_string()
                        } else {
                            format!("OpenAI Codex connected: {}.", details.join(" · "))
                        }
                    }
                    Err(error) => format!("OpenAI Codex login failed: {error}"),
                };
                push_codex_auth_result(app, agent_id, message);
                effects
            }
            crate::app::actions::CodexLoginPurpose::Startup { request_seq } => {
                handle_codex_startup_complete(app, request_seq, result, models)
            }
            crate::app::actions::CodexLoginPurpose::SessionResume { request_seq } => {
                handle_codex_session_resume_complete(app, request_seq, result, models)
            }
        },
        TaskResult::CodexLogoutComplete {
            agent_id,
            targets,
            primary_was_codex,
            result,
        } => {
            let logout_succeeded = result.is_ok();
            let message = match result {
                Ok(true) => "OpenAI Codex disconnected.".to_string(),
                Ok(false) => "OpenAI Codex was not connected.".to_string(),
                Err(error) => format!("OpenAI Codex logout failed: {error}"),
            };
            push_codex_auth_result(app, agent_id, message);
            if !logout_succeeded {
                return vec![];
            }

            app.startup_codex_account = None;
            app.sync_usage_command_visibility();
            app.codex_resume_auth_pending = false;
            if app.startup_provider_selection == Some(PrimaryProvider::Codex) {
                app.startup_provider_selection = None;
            }

            // Codex OAuth is process-global. Remove every Codex-backed tab,
            // not just the one that issued /logout, so dashboard/tab switching
            // cannot resurrect a promptable session with revoked credentials.
            let active_agent_id = match app.active_view {
                ActiveView::Agent(id) => Some(id),
                _ => None,
            };
            let mut codex_agent_ids = targets
                .iter()
                .map(|target| target.agent_id)
                .collect::<Vec<_>>();
            let discovered_codex_agent_ids = app
                .agents
                .iter()
                .filter_map(|(id, agent)| {
                    (PrimaryProvider::for_current_model(&agent.session.models)
                        == Some(PrimaryProvider::Codex))
                    .then_some(*id)
                })
                .collect::<Vec<_>>();
            for id in discovered_codex_agent_ids {
                if !codex_agent_ids.contains(&id) {
                    codex_agent_ids.push(id);
                }
            }
            // A legacy/incomplete model state may not carry provider metadata.
            // If Codex owns the foreground, the invoking/active tab is still
            // invalidated by the global credential removal.
            if primary_was_codex
                && let Some(id) = agent_id.or(active_agent_id)
                && !codex_agent_ids.contains(&id)
            {
                codex_agent_ids.push(id);
            }
            let mut effects = targets
                .iter()
                .filter_map(|target| {
                    target
                        .session_id
                        .clone()
                        .map(|session_id| Effect::UnregisterActiveSession { session_id })
                })
                .collect::<Vec<_>>();
            effects.extend(codex_agent_ids.iter().filter_map(|id| {
                if targets.iter().any(|target| target.agent_id == *id) {
                    return None;
                }
                app.agents
                    .get(id)
                    .and_then(|agent| agent.session.session_id.clone())
                    .map(|session_id| Effect::UnregisterActiveSession { session_id })
            }));
            let active_removed = active_agent_id.is_some_and(|id| codex_agent_ids.contains(&id));
            if active_removed {
                // Reuse the normal welcome cleanup, but registration teardown
                // is already emitted exactly once for every removed Codex tab.
                let _ = dispatch_exit_session(app);
            }
            for id in codex_agent_ids {
                super::session::modal::remove_agent_and_cleanup(app, id);
            }

            if !primary_was_codex {
                return effects;
            }

            if app.startup_xai_ready {
                effects
                    .extend(app.switch_primary_provider_with_effects(PrimaryProvider::Xai, None));
                // This is an already-authenticated provider fallback, not a
                // first-run login. Keep the startup marker clear so a later
                // ordinary xAI /login cannot re-enter startup model selection.
                app.startup_provider_selection = None;
                app.auth_state = AuthState::Done;
                app.welcome_prompt_focused = app.has_access();
                let surviving_xai = app.agents.iter().find_map(|(id, agent)| {
                    (PrimaryProvider::for_current_model(&agent.session.models)
                        == Some(PrimaryProvider::Xai))
                    .then_some(*id)
                });
                if let Some(id) = surviving_xai {
                    switch_to_agent(app, id, SwitchCause::Picker);
                } else {
                    show_welcome(app);
                }
                app.show_toast("ChatGPT Codex disconnected. xAI Grok remains connected.");
            } else {
                show_welcome(app);
                app.clear_xai_access_controls();
                app.auth_state = AuthState::ProviderChoice {
                    error: Some(
                        "ChatGPT Codex is disconnected. Sign in to ChatGPT Codex or xAI Grok to continue."
                            .to_string(),
                    ),
                };
                app.welcome_menu_index = Some(0);
                app.welcome_prompt_focused = false;
            }
            effects
        }
        TaskResult::DeepSearchResults {
            host,
            generation,
            results,
            seq,
        } => handle_deep_search_results(
            app,
            PickerRequest {
                host,
                generation,
                seq,
            },
            results,
        ),
        TaskResult::RewindPointsLoaded {
            agent_id,
            request_id,
            points,
        } => handle_rewind_points_loaded(app, agent_id, request_id, points),
        TaskResult::RewindPointsFailed {
            agent_id,
            request_id,
            error,
        } => handle_rewind_points_failed(app, agent_id, request_id, error),
        TaskResult::RewindExecuteComplete {
            agent_id,
            request_id,
            response,
        } => dispatch_rewind_success(app, agent_id, request_id, response),
        TaskResult::RewindExecuteFailed {
            agent_id,
            request_id,
            error,
        } => handle_rewind_execute_failed(app, agent_id, request_id, error),
        TaskResult::SuggestionDebounceExpired {
            agent_id,
            generation,
        } => handle_suggestion_debounce_expired(app, agent_id, generation),
        TaskResult::PluginCtaDebounceExpired {
            agent_id,
            generation,
        } => handle_plugin_cta_debounce_expired(app, agent_id, generation),
        TaskResult::ShellSuggestionsLoaded {
            agent_id,
            response,
            request_text,
            request_cursor,
        } => {
            let Some(agent) = app.agents.get_mut(&agent_id) else {
                return vec![];
            };
            if agent.prompt_input_mode != crate::app::agent_view::PromptInputMode::Bash {
                return vec![];
            }
            let generation = response.generation;
            agent
                .prompt
                .suggestions
                .on_suggestions_loaded(response, &request_text, request_cursor);
            let text = agent.prompt.text().to_owned();
            agent.prompt.suggestions.set_last_request_text(&text);
            let mark = agent.pending_effects.len();
            if agent.prompt.suggestions.take_pending_tab(generation) {
                agent.shell_completion_tab();
            }
            agent.pending_effects.split_off(mark)
        }
        TaskResult::PromptSuggestionLoaded {
            agent_id,
            suggestion,
            generation,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                agent
                    .prompt
                    .prompt_suggestion
                    .on_loaded(suggestion, generation);
                agent.refresh_prompt_suggestion_gate();
                agent.log_prompt_suggestion_shown_if_visible();
            }
            vec![]
        }
        TaskResult::SettingPersisted { key, value } => {
            tracing::trace!(target: "settings", ?key, ?value, "setting persisted");
            if crate::settings::is_local_feature_flag(key) {
                refresh_open_settings_modals(app);
            }
            settings::handle_setting_persisted(app, key, value);
            vec![]
        }
        TaskResult::SettingPersistFailed {
            key,
            rollback_value,
            error,
            generation,
        } => {
            if generation != 0
                && !crate::app::effects::is_latest_setting_persist_generation(key, generation)
            {
                tracing::info!(
                    target: "settings",
                    ?key,
                    generation,
                    %error,
                    "ignoring stale setting persist failure; superseded by newer write"
                );
                return vec![];
            }
            let rollback_effects = apply_setting_rollback(app, key, &rollback_value);
            tracing::warn!(target: "settings", ?key, ?rollback_value, %error, "setting persist failed; rolled back");
            toast_persist_failure(app, key, &error);
            rollback_effects
        }
        TaskResult::SettingPersistFailedBestEffort { key, error } => {
            tracing::warn!(
                target: "settings",
                ?key, %error,
                "setting persist failed (best-effort); in-memory state stays at optimistic value",
            );
            toast_persist_failure(app, key, &error);
            vec![]
        }
        TaskResult::FeatureOverridePersisted { feature, result } => {
            settings::handle_feature_override_persisted(app, feature, result)
        }
        TaskResult::ConversationExported {
            agent_id,
            path,
            result,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                let msg = match result {
                    Ok(()) => format!("Conversation exported to {}", path.display()),
                    Err(e) => e,
                };
                agent.scrollback.push_block(RenderBlock::system(msg));
            }
            vec![]
        }
        TaskResult::CopyFileWritten {
            agent_id,
            stats,
            result,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                let msg = match result {
                    Ok(path) => format!("Copied to {}{stats}", path.display()),
                    Err(e) => format!("Failed to write file: {e}"),
                };
                agent.scrollback.push_block(RenderBlock::system(msg));
            }
            vec![]
        }
        TaskResult::TextCopiedToClipboard { target, delivery } => {
            use crate::app::actions::ClipboardCopyTarget;
            match target {
                ClipboardCopyTarget::AgentToast { agent_id } => {
                    if let Some(agent) = app.agents.get_mut(&agent_id) {
                        agent.show_toast_ticks(
                            delivery.toast_message().as_ref(),
                            delivery.toast_ticks(),
                        );
                    }
                }
                ClipboardCopyTarget::AppToast => {
                    app.show_toast(delivery.toast_message().as_ref());
                }
                ClipboardCopyTarget::MemoryModal { agent_id } => {
                    if let Some(agent) = app.agents.get_mut(&agent_id)
                        && let Some(crate::views::modal::ActiveModal::MemoryBrowser { state }) =
                            agent.active_modal.as_mut()
                    {
                        state.report_copy(&delivery);
                    }
                }
                ClipboardCopyTarget::AssistantMessage { agent_id, stats } => {
                    if let Some(agent) = app.agents.get_mut(&agent_id) {
                        let block_msg = match &delivery {
                            crate::clipboard::CopyDelivery::Clipboard { file, .. } => match file {
                                Some(path) => format!(
                                    "Copied to clipboard (also saved to {}){stats}",
                                    crate::clipboard::display_copy_path(path)
                                ),
                                None => format!("Copied to clipboard{stats}"),
                            },
                            crate::clipboard::CopyDelivery::File { path } => format!(
                                "Clipboard unreachable — wrote {}{stats}",
                                crate::clipboard::display_copy_path(path)
                            ),
                            crate::clipboard::CopyDelivery::Failed { .. } => {
                                format!("Copy failed{stats}")
                            }
                        };
                        agent.scrollback.push_block(RenderBlock::system(block_msg));
                        agent.show_toast_ticks(
                            delivery.toast_message().as_ref(),
                            delivery.toast_ticks(),
                        );
                    }
                }
                ClipboardCopyTarget::ExportConversation { agent_id, stats } => {
                    if let Some(agent) = app.agents.get_mut(&agent_id) {
                        let block_msg = match &delivery {
                            crate::clipboard::CopyDelivery::Clipboard { file, .. } => match file {
                                Some(path) => format!(
                                    "Conversation copied to clipboard (also saved to {}){stats}",
                                    crate::clipboard::display_copy_path(path)
                                ),
                                None => format!("Conversation copied to clipboard{stats}"),
                            },
                            crate::clipboard::CopyDelivery::File { path } => format!(
                                "Clipboard unreachable — conversation written to {}{stats}",
                                crate::clipboard::display_copy_path(path)
                            ),
                            crate::clipboard::CopyDelivery::Failed { .. } => {
                                format!("Conversation copy failed{stats}")
                            }
                        };
                        agent.scrollback.push_block(RenderBlock::system(block_msg));
                        agent.show_toast_ticks(
                            delivery.toast_message().as_ref(),
                            delivery.toast_ticks(),
                        );
                    }
                }
            }
            vec![]
        }
        TaskResult::AuthUrlCopiedToClipboard { delivery } => {
            app.auth_clipboard_delivery = Some(delivery);
            app.auth_clipboard_feedback_generation =
                app.auth_clipboard_feedback_generation.wrapping_add(1);
            vec![Effect::ScheduleClearAuthCopyFeedback {
                generation: app.auth_clipboard_feedback_generation,
            }]
        }
        TaskResult::TranscriptTempFileWritten { agent_id, result } => {
            match result {
                Ok(path) => {
                    app.pending_pager_path = Some(path);
                    app.pending_pager_ansi = false;
                }
                Err(e) => {
                    if let Some(agent) = app.agents.get_mut(&agent_id) {
                        agent.scrollback.push_block(RenderBlock::system(format!(
                            "Failed to write transcript: {e}"
                        )));
                    }
                }
            }
            vec![]
        }
        TaskResult::InputLogDumped {
            agent_id,
            session_id,
            entry_count,
            time_span_ms,
            result,
        } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                match result {
                    Ok(path) => {
                        let display_path = path.display();
                        agent.show_toast(&format!(
                            "Input log ({entry_count} events) → {display_path}"
                        ));
                        crate::unified_log::info(
                            &format!(
                                "input debug dump: {entry_count} events, {time_span_ms}ms span"
                            ),
                            session_id.as_deref(),
                            None,
                        );
                    }
                    Err(e) => {
                        agent.show_toast(&format!("Failed to write input log: {e}"));
                    }
                }
            }
            vec![]
        }
        TaskResult::WrapHostClipboardImageRequested {
            target,
            primary_hint_eligible,
            completion,
            emitted,
        } => {
            maybe_show_x11_primary_paste_hint(
                primary_hint_eligible && !emitted,
                completion,
                &target,
                app,
            );
            if let ClipboardPasteCompletion::Failed(failure) = completion
                && !emitted
            {
                show_clipboard_failure(&target, failure, app);
            }
            vec![]
        }
        TaskResult::PlanPreviewLoaded { agent_id, content } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                super::modes::open_plan_preview_from_content(agent, content);
            }
            vec![]
        }
        TaskResult::DiskSettingsSnapshotLoaded { snapshot } => {
            super::settings::disk_cache::apply_disk_settings_snapshot(snapshot);
            refresh_open_settings_modals(app);
            vec![]
        }
        TaskResult::MissionsDiscovered { agent_id, missions } => {
            if let Some(agent) = app.agents.get_mut(&agent_id) {
                let text = crate::slash::commands::mission::format_mission_list_text(&missions);
                agent.scrollback.push_block(RenderBlock::system(text));
            }
            vec![]
        }
        TaskResult::ExternalUrlOpened {
            agent_id,
            url,
            result,
            copied_fallback,
            fallback_on_unavailable,
        } => {
            use crate::app::link_opener::{
                OpenUrlResult, browser_unavailable_line, browser_unavailable_message,
            };
            if fallback_on_unavailable && result == OpenUrlResult::BrowserUnavailable {
                if let Some(id) = agent_id
                    && let Some(parent) = app.agents.get_mut(&id)
                {
                    let target = if let Some(child_sid) = parent.active_subagent.clone()
                        && let Some(child) = parent.subagent_views.get_mut(&child_sid)
                    {
                        child.as_mut()
                    } else {
                        parent
                    };
                    target
                        .scrollback
                        .push_block(RenderBlock::system(browser_unavailable_message(&url)));
                    target.show_toast("Browser unavailable - URL shown above");
                } else {
                    app.show_toast(&browser_unavailable_line(&url, copied_fallback));
                }
            }
            vec![]
        }
        TaskResult::LocalPathOpened { opened } => {
            app.show_toast(if opened {
                "Opening in default app\u{2026}"
            } else {
                "Could not open file"
            });
            vec![]
        }
    }
}

#[cfg(test)]
thread_local! {
    static TEST_OSC52_SINK_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestOsc52SinkGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestOsc52SinkGuard {
    fn drop(&mut self) {
        TEST_OSC52_SINK_OVERRIDE.with(|slot| slot.set(self.prev));
    }
}

/// Thread-local override for `wrap_host_image_sink_active()` in unit tests so
/// `clipboard::osc52_sink_active()`'s process-wide `OnceLock` and parallel
/// env-var mutations never interfere with clipboard dispatch tests.
#[cfg(test)]
pub(super) fn override_wrap_host_image_sink_for_test(active: bool) -> TestOsc52SinkGuard {
    let prev = TEST_OSC52_SINK_OVERRIDE.with(|slot| slot.replace(Some(active)));
    TestOsc52SinkGuard { prev }
}

fn wrap_host_image_sink_active() -> bool {
    #[cfg(test)]
    if let Some(active) = TEST_OSC52_SINK_OVERRIDE.with(|slot| slot.get()) {
        return active;
    }
    crate::clipboard::osc52_sink_active()
}

#[cfg(test)]
mod active_registry_warning_tests {
    use super::*;
    use crate::app::dispatch::tests::test_app_with_agent;

    #[test]
    fn recovered_registry_warning_is_visible_in_the_session() {
        let mut app = test_app_with_agent();
        let id = AgentId(0);
        let warning = "Active session registry was corrupted; backup saved";
        dispatch_task_result(
            TaskResult::ActiveSessionRegistrationWarning {
                session_id: "test-session".into(),
                message: warning.into(),
            },
            &mut app,
        );
        let scrollback = &app.agents[&id].scrollback;
        assert!(scrollback.entries_in_range(0..scrollback.len()).iter().any(
            |entry| matches!(&entry.block, RenderBlock::System(block) if block.text == warning)
        ));
    }
}
