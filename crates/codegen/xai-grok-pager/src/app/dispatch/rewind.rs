//! Conversation rewind dispatchers and prompt-entry lookup helpers.

use super::ctx::NO_SESSION_NOTICE;
use crate::app::actions::Effect;
use crate::app::agent::AgentId;
use crate::app::app_view::{ActiveView, AppView};
use crate::scrollback::block::RenderBlock;
use crate::scrollback::state::ScrollbackState;
use crate::views::prompt_widget::{PromptWidget, StashedPrompt};
use crate::views::rewind::{RewindPhase, RewindState};

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

/// Monotonic rewind request token generator (`>= 1`; `0` is reserved for legacy
/// untagged synthetic test fixtures).
static NEXT_REWIND_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

/// Active rewind request token per `AgentView` (`QueuePane::view_instance_id()`).
///
/// Keyed by view instance so parallel tests sharing `AgentId(0)` never collide,
/// and invalidated on dismiss or reopen so stale async callbacks cannot
/// resurrect dismissed modals or clobber live prompt drafts.
static ACTIVE_REWIND_REQUEST: LazyLock<Mutex<HashMap<u64, u64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn mint_rewind_request_id(agent: &crate::app::agent_view::AgentView) -> u64 {
    let request_id = NEXT_REWIND_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    ACTIVE_REWIND_REQUEST
        .lock()
        .expect("rewind request registry")
        .insert(agent.queue.view_instance_id(), request_id);
    request_id
}

fn invalidate_rewind_request(agent: &crate::app::agent_view::AgentView) {
    ACTIVE_REWIND_REQUEST
        .lock()
        .expect("rewind request registry")
        .remove(&agent.queue.view_instance_id());
}

fn rewind_request_matches(agent: &crate::app::agent_view::AgentView, request_id: u64) -> bool {
    if request_id == 0 {
        return true;
    }
    ACTIVE_REWIND_REQUEST
        .lock()
        .expect("rewind request registry")
        .get(&agent.queue.view_instance_id())
        .copied()
        == Some(request_id)
}

/// User prompt that participates in the shell's prompt numbering.
/// Interjections render as user prompts but the shell never numbers them,
/// so counting them would skew the positional prompt↔entry mapping.
///
/// Known approximation: an interjection the shell converted into its own
/// `interject-fallback-` turn IS shell-numbered, but its live block (rendered
/// from the interjection broadcast) is flagged `is_interjection` and carries
/// no index, so the positional fallback under-counts around it until a
/// resume replays it as an indexed prompt. The primary path (explicit
/// `prompt_index` matches) is unaffected.
fn is_indexed_user_prompt(block: &RenderBlock) -> bool {
    matches!(block, RenderBlock::UserPrompt(b) if !b.is_interjection)
}

fn stash_prompt(prompt: &mut PromptWidget) -> Option<StashedPrompt> {
    if prompt.text().is_empty() {
        None
    } else {
        Some(prompt.stash())
    }
}

pub(in crate::app) fn shell_prompt_index_at(
    scrollback: &ScrollbackState,
    entry_idx: usize,
) -> Option<usize> {
    for idx in (0..=entry_idx).rev() {
        if let Some(e) = scrollback.get(idx)
            && let RenderBlock::UserPrompt(ref block) = e.block
        {
            // A mid-turn interjection belongs to the enclosing turn — keep
            // walking back to that turn's starting prompt.
            if block.is_interjection {
                continue;
            }
            if let Some(pi) = block.prompt_index {
                return Some(pi);
            }
            let count = (0..=idx)
                .filter(|&i| {
                    scrollback
                        .get(i)
                        .is_some_and(|e2| is_indexed_user_prompt(&e2.block))
                })
                .count();
            return if count > 0 { Some(count - 1) } else { None };
        }
    }
    None
}

pub(in crate::app) fn find_user_prompt_entry_for_shell_index(
    scrollback: &ScrollbackState,
    target_prompt_index: usize,
) -> Option<usize> {
    for idx in (0..scrollback.len()).rev() {
        if let Some(entry) = scrollback.get(idx)
            && let RenderBlock::UserPrompt(ref block) = entry.block
            && block.prompt_index == Some(target_prompt_index)
        {
            return Some(idx);
        }
    }
    let mut count = 0usize;
    for idx in 0..scrollback.len() {
        if let Some(e) = scrollback.get(idx)
            && is_indexed_user_prompt(&e.block)
        {
            if count == target_prompt_index {
                return Some(idx);
            }
            count += 1;
        }
    }
    None
}

pub(super) fn dispatch_rewind(app: &mut AppView) -> Vec<Effect> {
    let ActiveView::Agent(id) = app.active_view else {
        return vec![];
    };
    let Some(agent) = app.agents.get_mut(&id) else {
        return vec![];
    };
    let Some(session_id) = agent.session.session_id.clone() else {
        app.show_toast(NO_SESSION_NOTICE);
        return vec![];
    };

    // Rewind takes input priority over the `/jump` picker; close a lingering
    // one first so it can't reappear (stale) after rewind finishes.
    agent.dismiss_jump_picker();

    let selected_idx = agent.scrollback.selected();
    let selected_shell_idx =
        selected_idx.and_then(|idx| shell_prompt_index_at(&agent.scrollback, idx));

    if agent.session.state.is_busy() {
        invalidate_rewind_request(agent);
        let anchor = agent.scrollback.len().saturating_sub(1);
        let draft = stash_prompt(&mut agent.prompt);
        agent.rewind_state = Some(RewindState::new_cancel_offer(
            anchor,
            draft,
            selected_shell_idx,
        ));
        return vec![];
    }

    let request_id = mint_rewind_request_id(agent);
    let draft = stash_prompt(&mut agent.prompt);
    agent.rewind_state = Some(RewindState {
        phase: RewindPhase::Loading,
        anchor_entry_idx: selected_idx.unwrap_or(0),
        stashed_draft: draft,
        selected_prompt_index: selected_shell_idx,
    });

    vec![Effect::FetchRewindPoints {
        agent_id: id,
        session_id,
        request_id,
    }]
}

pub(super) fn dispatch_rewind_show_picker(app: &mut AppView) -> Vec<Effect> {
    let ActiveView::Agent(id) = app.active_view else {
        return vec![];
    };
    let Some(agent) = app.agents.get_mut(&id) else {
        return vec![];
    };
    let Some(session_id) = agent.session.session_id.clone() else {
        app.show_toast(NO_SESSION_NOTICE);
        return vec![];
    };

    if agent.session.state.is_busy() {
        invalidate_rewind_request(agent);
        let anchor = agent.scrollback.len().saturating_sub(1);
        let draft = stash_prompt(&mut agent.prompt);
        agent.rewind_state = Some(RewindState::new_cancel_offer(anchor, draft, None));
        return vec![];
    }

    let request_id = mint_rewind_request_id(agent);
    let draft = stash_prompt(&mut agent.prompt);
    agent.rewind_state = Some(RewindState {
        phase: RewindPhase::Loading,
        anchor_entry_idx: 0,
        stashed_draft: draft,
        selected_prompt_index: None,
    });

    vec![Effect::FetchRewindPoints {
        agent_id: id,
        session_id,
        request_id,
    }]
}

pub(super) fn dispatch_rewind_picker_select(app: &mut AppView, prompt_index: usize) -> Vec<Effect> {
    let ActiveView::Agent(id) = app.active_view else {
        return vec![];
    };
    let confirm = app.current_ui.confirm_before_rewind_enabled();
    let Some(agent) = app.agents.get_mut(&id) else {
        return vec![];
    };

    let point = agent.rewind_points.as_ref().and_then(
        |pts: &Vec<crate::views::rewind::RewindPointInfo>| {
            pts.iter().find(|p| p.prompt_index == prompt_index)
        },
    );
    let preview = point.and_then(|p| p.prompt_preview.clone());

    let anchor = find_user_prompt_entry_for_shell_index(&agent.scrollback, prompt_index);
    if let Some(entry_idx) = anchor {
        agent.scrollback.set_selected(Some(entry_idx));
    }

    let draft = agent.rewind_state.take().and_then(|s| s.stashed_draft);
    begin_rewind(
        agent,
        id,
        prompt_index,
        anchor.unwrap_or(0),
        draft,
        preview,
        confirm,
    )
}

pub(super) fn dispatch_rewind_cancel_offer(app: &mut AppView) -> Vec<Effect> {
    let ActiveView::Agent(id) = app.active_view else {
        return vec![];
    };
    let Some(agent) = app.agents.get_mut(&id) else {
        return vec![];
    };
    let Some(session_id) = agent.session.session_id.clone() else {
        return vec![];
    };

    let anchor = agent
        .rewind_state
        .as_ref()
        .map(|s| s.anchor_entry_idx)
        .unwrap_or(0);
    let selected = agent
        .rewind_state
        .as_ref()
        .and_then(|s| s.selected_prompt_index);
    let draft = agent.rewind_state.take().and_then(|s| s.stashed_draft);
    let request_id = mint_rewind_request_id(agent);
    agent.rewind_state = Some(RewindState {
        phase: RewindPhase::Loading,
        anchor_entry_idx: anchor,
        stashed_draft: draft,
        selected_prompt_index: selected,
    });
    vec![Effect::CancelTurnThenFetchRewindPoints {
        agent_id: id,
        session_id,
        request_id,
    }]
}

pub(super) fn dispatch_rewind_confirm(app: &mut AppView, target: usize) -> Vec<Effect> {
    let ActiveView::Agent(id) = app.active_view else {
        return vec![];
    };
    let Some(agent) = app.agents.get_mut(&id) else {
        return vec![];
    };
    let anchor = agent
        .rewind_state
        .as_ref()
        .map(|s| s.anchor_entry_idx)
        .unwrap_or(0);
    let draft = agent.rewind_state.take().and_then(|s| s.stashed_draft);
    enter_executing(agent, id, target, anchor, draft)
}

/// "Yes, and don't ask again": quiet-persist confirm-before-rewind off, then execute.
/// No settings checkmark toast — success/toast comes from the rewind itself.
pub(super) fn dispatch_rewind_confirm_never_ask(app: &mut AppView, target: usize) -> Vec<Effect> {
    let mut effects = Vec::new();
    let prev = app.current_ui.confirm_before_rewind_enabled();
    if prev {
        super::settings::setters::set_confirm_before_rewind_inner(app, false);
        super::settings::ui::refresh_open_settings_modals(app);
        effects.push(Effect::PersistSetting {
            key: "confirm_before_rewind",
            value: crate::settings::SettingValue::Bool(false),
            rollback_value: crate::settings::SettingValue::Bool(true),
        });
    }
    effects.extend(dispatch_rewind_confirm(app, target));
    effects
}

pub(super) fn dispatch_rewind_dismiss(app: &mut AppView) -> Vec<Effect> {
    let ActiveView::Agent(id) = app.active_view else {
        return vec![];
    };
    let Some(agent) = app.agents.get_mut(&id) else {
        return vec![];
    };
    invalidate_rewind_request(agent);
    let draft = agent.rewind_state.take().and_then(|s| s.stashed_draft);
    if let Some(d) = draft {
        agent.prompt.restore(d);
    }
    agent.rewind_points = None;
    vec![]
}

pub(super) fn dispatch_rewind_dismiss_error(app: &mut AppView) -> Vec<Effect> {
    dispatch_rewind_dismiss(app)
}

/// Enter `Executing` and emit `RewindExecute` (shared by confirm Yes and
/// immediate execute when confirm-before-rewind is off).
fn enter_executing(
    agent: &mut crate::app::agent_view::AgentView,
    agent_id: AgentId,
    target: usize,
    anchor: usize,
    draft: Option<StashedPrompt>,
) -> Vec<Effect> {
    let Some(session_id) = agent.session.session_id.clone() else {
        invalidate_rewind_request(agent);
        if let Some(d) = draft {
            agent.prompt.restore(d);
        }
        agent.rewind_state = None;
        agent.rewind_points = None;
        return vec![];
    };
    let request_id = mint_rewind_request_id(agent);
    agent.rewind_state = Some(RewindState {
        phase: RewindPhase::Executing {
            target_prompt_index: target,
        },
        anchor_entry_idx: anchor,
        stashed_draft: draft,
        selected_prompt_index: None,
    });
    vec![Effect::RewindExecute {
        agent_id,
        session_id,
        target_prompt_index: target,
        request_id,
    }]
}

/// When `confirm` is true, open the confirm dialog for any target; otherwise execute immediately.
fn begin_rewind(
    agent: &mut crate::app::agent_view::AgentView,
    agent_id: AgentId,
    target: usize,
    anchor: usize,
    draft: Option<StashedPrompt>,
    prompt_preview: Option<String>,
    confirm: bool,
) -> Vec<Effect> {
    if confirm {
        invalidate_rewind_request(agent);
        agent.rewind_state = Some(RewindState {
            phase: RewindPhase::Confirm {
                target_prompt_index: target,
                active_idx: 0,
                prompt_preview,
            },
            anchor_entry_idx: anchor,
            stashed_draft: draft,
            selected_prompt_index: Some(target),
        });
        return vec![];
    }
    enter_executing(agent, agent_id, target, anchor, draft)
}

pub(super) fn dispatch_rewind_success(
    app: &mut AppView,
    agent_id: crate::app::agent::AgentId,
    request_id: u64,
    response: crate::views::rewind::RewindResponse,
) -> Vec<Effect> {
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        return vec![];
    };

    let is_executing = matches!(
        agent.rewind_state.as_ref().map(|s| &s.phase),
        Some(RewindPhase::Executing { .. })
    );
    if !rewind_request_matches(agent, request_id)
        || (request_id != 0 && !is_executing)
        || (!response.success && !is_executing)
    {
        return vec![];
    }
    invalidate_rewind_request(agent);

    if !response.success {
        let err = response.error.unwrap_or_else(|| "unknown error".into());
        let anchor = agent
            .rewind_state
            .as_ref()
            .map(|s| s.anchor_entry_idx)
            .unwrap_or(0);
        let draft = agent.rewind_state.take().and_then(|s| s.stashed_draft);
        agent.rewind_state = Some(RewindState {
            phase: RewindPhase::Error { message: err },
            anchor_entry_idx: anchor,
            stashed_draft: draft,
            selected_prompt_index: None,
        });
        return vec![];
    }

    let target = response.target_prompt_index;
    let stashed_draft = agent.rewind_state.take().and_then(|s| s.stashed_draft);

    // The summary describes turns the rewind just removed (the shell
    // clears its persisted copy on the same branch). Bump gen so a
    // late SessionMetaFromDisk hydrate cannot restore the pre-rewind
    // summary.json value into the cleared field.
    agent.set_last_turn_summary(None);
    let target_idx = find_user_prompt_entry_for_shell_index(&agent.scrollback, target);
    if let Some(anchor_idx) = target_idx {
        let removed = agent.scrollback.remove_from(anchor_idx);
        // Rewind discards old scrollback blocks. If any of them were
        // grouped swarm cards, prune their `swarm_blocks` references so
        // future subagent updates cannot resolve stale IDs to removed rows.
        if !removed.is_empty() {
            let removed_ids: std::collections::HashSet<_> =
                removed.iter().map(|entry| entry.id).collect();
            agent
                .swarm_blocks
                .retain(|_, entry_id| !removed_ids.contains(entry_id));
        }
        // Explicit drop BEFORE the purge: the rewound tail (entries +
        // their render caches — potentially most of a long transcript)
        // must be freed for the release below to return its pages.
        drop(removed);
        crate::memory_release::release_retained_memory_with("rewind-truncate");
    }

    const MSG: &str = "Reverted conversation";
    if app.screen_mode.is_minimal() {
        // Minimal has no toast surface and can't erase committed lines, so the confirmation stays in scrollback there.
        agent
            .scrollback
            .push_block(RenderBlock::system(MSG.to_string()));
    } else {
        agent.show_toast(MSG);
    }

    if let Some(ref prompt_text) = response.prompt_text {
        agent.prompt.set_text_discarding_images(prompt_text);
    } else if let Some(draft) = stashed_draft {
        agent.prompt.restore(draft);
    }

    agent.set_active_pane(crate::app::agent_view::ActivePane::Prompt, false);

    agent.rewind_points = None;
    agent.scrollback.goto_bottom();

    vec![]
}

// TaskResult handlers.

pub(super) fn handle_rewind_points_loaded(
    app: &mut AppView,
    agent_id: AgentId,
    request_id: u64,
    points: Vec<crate::views::rewind::RewindPointInfo>,
) -> Vec<Effect> {
    let confirm = app.current_ui.confirm_before_rewind_enabled();
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        return vec![];
    };
    // Drop callbacks for dismissed or superseded `/rewind` requests so they
    // never resurrect the picker or clobber a live prompt draft.
    if !matches!(
        agent.rewind_state.as_ref().map(|s| &s.phase),
        Some(RewindPhase::Loading)
    ) || !rewind_request_matches(agent, request_id)
    {
        return vec![];
    }
    invalidate_rewind_request(agent);
    agent.rewind_points = Some(points.clone());

    let desired_target = agent
        .rewind_state
        .as_ref()
        .and_then(|s| s.selected_prompt_index);
    let stashed = agent.rewind_state.take().and_then(|s| s.stashed_draft);

    if points.is_empty() {
        if let Some(stashed) = stashed {
            agent.prompt.restore(stashed);
        }
        app.show_toast("No undoable prompts");
        return vec![];
    }

    if let Some(dt) = desired_target {
        let resolved = points
            .iter()
            .find(|p| p.prompt_index == dt)
            .or_else(|| points.iter().max_by_key(|p| p.prompt_index))
            .cloned();

        if let Some(point) = resolved {
            let target = point.prompt_index;
            let preview = point.prompt_preview.clone();
            let anchor = find_user_prompt_entry_for_shell_index(&agent.scrollback, target);
            let draft = stashed;
            if let Some(entry_idx) = anchor {
                agent.scrollback.set_selected(Some(entry_idx));
            }
            return begin_rewind(
                agent,
                agent_id,
                target,
                anchor.unwrap_or(0),
                draft,
                preview,
                confirm,
            );
        }
    }

    let mut sorted = points;
    sorted.sort_by(|a, b| b.prompt_index.cmp(&a.prompt_index));
    let draft = stashed;
    let initial_anchor = sorted
        .first()
        .map(|p| {
            find_user_prompt_entry_for_shell_index(&agent.scrollback, p.prompt_index).unwrap_or(0)
        })
        .unwrap_or(0);
    agent.rewind_state = Some(RewindState {
        phase: RewindPhase::Picker {
            points: sorted,
            selected: 0,
        },
        anchor_entry_idx: initial_anchor,
        stashed_draft: draft,
        selected_prompt_index: None,
    });
    agent.scrollback.scroll_to_entry_center(initial_anchor);
    vec![]
}

pub(super) fn handle_rewind_points_failed(
    app: &mut AppView,
    agent_id: AgentId,
    request_id: u64,
    error: String,
) -> Vec<Effect> {
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        return vec![];
    };
    if !matches!(
        agent.rewind_state.as_ref().map(|s| &s.phase),
        Some(RewindPhase::Loading)
    ) || !rewind_request_matches(agent, request_id)
    {
        return vec![];
    }
    invalidate_rewind_request(agent);
    let draft = agent.rewind_state.take().and_then(|s| s.stashed_draft);
    if let Some(d) = draft {
        agent.prompt.restore(d);
    }
    app.show_toast(&format!("Undo failed: {error}"));
    vec![]
}

pub(super) fn handle_rewind_execute_failed(
    app: &mut AppView,
    agent_id: AgentId,
    request_id: u64,
    error: String,
) -> Vec<Effect> {
    let Some(agent) = app.agents.get_mut(&agent_id) else {
        return vec![];
    };
    if !matches!(
        agent.rewind_state.as_ref().map(|s| &s.phase),
        Some(RewindPhase::Executing { .. })
    ) || !rewind_request_matches(agent, request_id)
    {
        return vec![];
    }
    invalidate_rewind_request(agent);
    let anchor = agent
        .rewind_state
        .as_ref()
        .map(|s| s.anchor_entry_idx)
        .unwrap_or(0);
    let draft = agent.rewind_state.take().and_then(|s| s.stashed_draft);
    agent.rewind_state = Some(RewindState {
        phase: RewindPhase::Error { message: error },
        anchor_entry_idx: anchor,
        stashed_draft: draft,
        selected_prompt_index: None,
    });
    vec![]
}
