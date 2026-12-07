//! Tool-call execution concern for `SessionActor`: the model-output →
//! tool-execution pipeline (`execute_tool_calls`, `prepare_tool_call`,
//! tool-call start/success/error notifications, and sampling-event handling).
//!
//! `#[path]` child of `acp_session` (see the module comments there) so this
//! `impl SessionActor` block retains access to the actor's private fields and
//! the parent module's private helpers.
use super::hooks::RewriteProblem;
use super::mcp_argument_coercion;
use super::wait_interrupt::{
    InterruptedWaitFilter, WaitInterruptCause, apply_interrupted_wait_filter, finished_wait_ids,
    interrupted_wait_tool_result, record_interruptible_wait_outcome, wait_for_wait_interrupt,
    wait_task_ids_from_args,
};
use super::*;
use futures::StreamExt;
use tracing::Instrument;
use xai_grok_hooks::result::HookDecision;
use xai_grok_workspace::permission::{HookAsk, PermissionRequest};
#[derive(Default)]
struct PreToolUseGate {
    hook_ask: Option<HookAsk>,
    rewrite: Option<GateRewrite>,
    additional_context: Vec<xai_grok_hooks::dispatcher::AdditionalContext>,
}
struct GateRewrite {
    tool_input: ToolInput,
    raw_arguments: String,
    raw_input: serde_json::Value,
    hook_name: String,
}
struct ValidatedRewrite {
    rewritten: ToolInput,
    updated_json: serde_json::Value,
    hook_name: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ModelToolResultSink {
    Conversation,
    CodeMode,
}

fn is_mcp_error_result(output: &ToolsToolOutput) -> bool {
    matches!(output, ToolsToolOutput::MCP(_)) && output.is_error()
}

tokio::task_local! {
    static MODEL_TOOL_RESULT_SINK: ModelToolResultSink;
}

fn records_model_tool_results() -> bool {
    MODEL_TOOL_RESULT_SINK
        .try_with(|sink| *sink == ModelToolResultSink::Conversation)
        .unwrap_or(true)
}

std::thread_local! {
    static INFERENCE_ATTEMPT_COUNTS: std::cell::RefCell<std::collections::HashMap<String, InferenceAttemptState>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

#[derive(Default)]
struct InferenceAttemptState {
    attempt_count: u32,
    retry_pending: bool,
}

fn note_inference_stream_started(request_id: &str) {
    INFERENCE_ATTEMPT_COUNTS.with(|attempts| {
        let mut attempts = attempts.borrow_mut();
        let state = attempts.entry(request_id.to_owned()).or_default();
        state.attempt_count = state.attempt_count.max(1);
        state.retry_pending = false;
    });
}

fn note_inference_retry(request_id: &str, retry_attempt: u32) -> u32 {
    let attempt_count = retry_attempt.saturating_add(1);
    INFERENCE_ATTEMPT_COUNTS.with(|attempts| {
        let mut attempts = attempts.borrow_mut();
        let state = attempts.entry(request_id.to_owned()).or_default();
        state.attempt_count = state.attempt_count.max(attempt_count);
        state.retry_pending = true;
    });
    attempt_count
}

fn finish_inference_request(request_id: &str, include_pending_retry: bool) -> u32 {
    INFERENCE_ATTEMPT_COUNTS
        .with(|attempts| attempts.borrow_mut().remove(request_id))
        .map(|state| {
            if state.retry_pending && !include_pending_retry {
                state.attempt_count.saturating_sub(1)
            } else {
                state.attempt_count
            }
        })
        .unwrap_or(1)
        .max(1)
}

fn retry_status_code(kind: xai_grok_sampler::SamplingErrorKind, reason: &str) -> Option<u16> {
    reason
        .strip_prefix("API error (status ")
        .and_then(|rest| rest.split_once(')'))
        .and_then(|(status, _)| status.split_whitespace().next())
        .and_then(|status| status.parse().ok())
        .or_else(|| (kind == xai_grok_sampler::SamplingErrorKind::RateLimited).then_some(429))
}

fn inference_route_log_fields(
    config: Option<&xai_grok_sampling_types::SamplingConfig>,
    resolved_model_id: Option<&str>,
) -> serde_json::Map<String, serde_json::Value> {
    serde_json::json!({
        "provider": config.map(|config| config.provider.as_str()),
        "model_raw": config.map(|config| config.model.as_str()),
        "resolved_model_id": resolved_model_id,
        "api_backend": config.map(|config| config.api_backend),
        "reasoning_effort": config.and_then(|config| config.reasoning_effort.map(|effort| effort.as_str())),
        "service_tier": config.and_then(|config| config.service_tier.as_deref()),
    })
    .as_object()
    .cloned()
    .expect("inference telemetry fields must serialize as an object")
}
/// Whether a tool name is an MCP `create_pull_request` (qualified
/// `server__create_pull_request` or bare).
fn is_mcp_create_pull_request(tool_name: &str) -> bool {
    match crate::session::mcp_servers::parse_mcp_tool_name(tool_name) {
        Some((_, tool)) => tool == "create_pull_request",
        None => tool_name == "create_pull_request",
    }
}

/// Maps a typed tool result onto the fixed span/log outcome set (`success` / `error` / `unconfirmed`).
/// A delivery the tool could not confirm still dispatched successfully, so it reports `unconfirmed`, never `error`.
pub(super) fn tool_output_span_outcome(
    result: &Result<ToolRunResult, xai_tool_runtime::ToolError>,
) -> &'static str {
    use xai_grok_tools::implementations::grok_build::send_subagent_message::SendSubagentMessageDisposition;
    match result {
        Ok(tool_result) => match &tool_result.output {
            ToolsToolOutput::SendSubagentMessage(output) => match output.disposition() {
                SendSubagentMessageDisposition::Accepted => "success",
                SendSubagentMessageDisposition::Rejected => "error",
                SendSubagentMessageDisposition::Unconfirmed => "unconfirmed",
            },
            output if output.is_error() => "error",
            _ => "success",
        },
        Err(_) => "error",
    }
}
/// Blocking wait tools that should abort when a mid-turn interjection is pending.
fn is_interruptible_wait_tool(tool_name: &str, args: &serde_json::Value) -> bool {
    match tool_name {
        "get_task_output"
        | "get_command_or_subagent_output"
        | "get_task_or_subagent_output"
        | "get_terminal_command_output" => xai_tool_types::task_output_waits_from_json(args),
        "wait_tasks" | "wait_commands_or_subagents" | "wait_tasks_or_subagents" => true,
        "Await" | "AwaitShell" => true,
        _ => false,
    }
}
fn should_flush_held_queue_before_wait(
    has_interruptible_wait: bool,
    steer: bool,
    goal_loop_active: bool,
) -> bool {
    has_interruptible_wait && steer && !goal_loop_active
}
use crate::tools::tool_context::BlockingWaitGuard;
/// Clears `awaiting_plan_approval` (and re-persists) when the
/// [`SessionActor::request_plan_approval`] await **resolves** (a decision came
/// back) or is **dropped** (the model turn was cancelled) — so a cancelled
/// in-session approval can never strand the bit `true`.
///
/// It is deliberately [`disarm`](Self::disarm)ed on the client-disconnect
/// (quit) path: there the approval is genuinely still pending, so the bit must
/// stay `true` on disk for the next resume to re-park it.
/// `PlanModeState` writes are immediate (no debounce), so writing `false` here
/// would race the quit and lose the gate.
struct AwaitingApprovalGuard<'a>(&'a SessionActor);
impl AwaitingApprovalGuard<'_> {
    /// Keep `awaiting_plan_approval` set (skip the clear-on-drop). Used when the
    /// client disconnected without answering, so resume re-parks the approval.
    fn disarm(self) {
        std::mem::forget(self);
    }
}
impl Drop for AwaitingApprovalGuard<'_> {
    fn drop(&mut self) {
        self.0.plan_mode.lock().set_awaiting_plan_approval(false);
        self.0.persist_plan_mode_state();
    }
}
/// Outcome of reading the on-disk plan file for the exit-plan intercept path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum PlanFileRead {
    Present(String),
    Absent,
    Unreadable,
}
/// Classify a plan-file read result into present / absent / unreadable.
pub(super) fn classify_plan_file_read(result: Result<String, std::io::Error>) -> PlanFileRead {
    match result {
        Ok(text) if !text.trim().is_empty() => PlanFileRead::Present(text),
        Ok(_) => PlanFileRead::Absent,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => PlanFileRead::Absent,
        Err(_) => PlanFileRead::Unreadable,
    }
}
/// Whether to intercept exit-plan tools for client-side plan approval.
///
/// A mode-switch back to agent with `PlanFileRead::Absent` skips intercept
/// (leaving without approving is allowed). `Present` / `Unreadable` still intercept
/// (unreadable = fail-closed, empty approval UI rather than silent exit).
pub(super) fn should_intercept_exit_plan_approval(
    is_exit_plan_mode: bool,
    is_cursor_switch_to_agent: bool,
    is_cursor_create_plan: bool,
    plan_read: &PlanFileRead,
) -> bool {
    if !is_exit_plan_mode && !is_cursor_switch_to_agent && !is_cursor_create_plan {
        return false;
    }
    if is_cursor_switch_to_agent && matches!(plan_read, PlanFileRead::Absent) {
        return false;
    }
    true
}
/// Whether this tool call exits file-backed plan mode (not inline plan creation).
pub(super) fn is_file_backed_exit_plan_input(tool_input: &ToolInput) -> bool {
    if matches!(tool_input, ToolInput::ExitPlanMode(_)) {
        return true;
    }
    false
}
pub(super) fn is_file_backed_exit_plan_kind(
    kind: Option<xai_grok_tools::types::tool::ToolKind>,
) -> bool {
    matches!(kind, Some(xai_grok_tools::types::tool::ToolKind::ExitPlan))
}
/// Split ExitPlan-kind calls into the tail so they run after the rest of the batch.
fn split_exit_plan_tail(
    calls: Vec<crate::sampling::types::ToolCallResponse>,
    kind_of: impl Fn(&str) -> Option<xai_grok_tools::types::tool::ToolKind>,
) -> (
    Vec<crate::sampling::types::ToolCallResponse>,
    Vec<crate::sampling::types::ToolCallResponse>,
) {
    calls
        .into_iter()
        .partition(|call| !is_file_backed_exit_plan_kind(kind_of(&call.function.name)))
}
/// Verdict for a tool call evaluated against the plan-mode edit gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PlanEditGate {
    /// Execute normally (plan mode inactive, not an edit, or allowed target).
    Allow,
    /// Grok-toolset edit outside the plan file (plan-file-only rule).
    RejectNonPlanFile,
}
/// Gate edit-class tool calls while plan mode is active.
///
/// Plan mode is read-only **in every permission mode, including
/// always-approve**: the permission manager's YOLO fast path deliberately
/// knows nothing about plan mode, so this gate — not the permission system —
/// is what enforces it. Two rules, matching the two toolsets' contracts:
///
/// - **Compat-toolset `Write`/`StrReplace`**: any markdown
///   file is editable in plan mode (plan docs are written with these
///   same tools); everything else is rejected. Pre-existing behavior.
/// - **Compat-toolset `Delete`** is **not** on the markdown carve-out: it maps to
///   `AccessKind::Edit` and is plan-file-only (same as grok edits). Deleting
///   an arbitrary `.md` in plan mode must not pass.
/// - **Every other edit tool** (`AccessKind::Edit`) is restricted to the plan
///   file itself, via the same predicate that auto-approves plan-file edits
///   ([`PlanModeTracker::should_auto_approve_edit`]) so the gate and the
///   permission bypass can never disagree.
///
/// `apply_patch` maps to a placeholder `AccessKind::Edit("apply_patch")`, so
/// this gate parses it before consulting the generic access kind. A nonempty
/// patch is allowed only when every hunk is an add/update of the exact plan
/// file after resolving the hunk path from `cwd`. Malformed patches, mixed
/// targets, deletes, and moves fail closed.
/// Non-edit tools (bash, read, grep, MCP, web) are never gated here; they
/// flow to the normal permission path, where yolo may still auto-approve
/// them. `enter_plan_mode` / `exit_plan_mode` map to `AccessKind::Read` and
/// are likewise never gated.
pub(super) fn plan_mode_edit_gate(
    tracker: &crate::session::plan_mode::PlanModeTracker,
    tool_input: &ToolInput,
    access_kind: &AccessKind,
    cwd: &Path,
) -> PlanEditGate {
    if !tracker.is_active() {
        return PlanEditGate::Allow;
    }
    if matches!(tool_input, ToolInput::Task(_)) {
        return PlanEditGate::Allow;
    }
    if let ToolInput::ApplyPatch(input) = tool_input {
        return if apply_patch_only_edits_plan_file(tracker, input, cwd) {
            PlanEditGate::Allow
        } else {
            PlanEditGate::RejectNonPlanFile
        };
    }
    match access_kind {
        AccessKind::Edit(_)
            if !matches!(
                tool_input,
                ToolInput::SearchReplace(_) | ToolInput::HashlineEdit(_) | ToolInput::Write(_)
            ) =>
        {
            // Only tools that consume the per-invocation plan capability may
            // use the plan exception. Dynamic and future edit tools fail closed.
            PlanEditGate::RejectNonPlanFile
        }
        AccessKind::Edit(path) if !tracker.should_auto_approve_edit(Path::new(path)) => {
            PlanEditGate::RejectNonPlanFile
        }
        _ => PlanEditGate::Allow,
    }
}

/// Resolve a file target without requiring the file itself to exist.
///
/// Canonicalizing the existing parent preserves filesystem symlink semantics;
/// lexical `..` normalization alone could make a path appear to target the
/// plan file while the filesystem resolves it somewhere else.
fn canonical_file_target(path: &Path) -> Option<std::path::PathBuf> {
    let file_name = path.file_name()?;
    let parent = dunce::canonicalize(path.parent()?).ok()?;
    Some(parent.join(file_name))
}

fn apply_patch_only_edits_plan_file(
    tracker: &crate::session::plan_mode::PlanModeTracker,
    input: &xai_grok_tools::implementations::codex::apply_patch::ApplyPatchInput,
    cwd: &Path,
) -> bool {
    use xai_grok_tools::implementations::codex::apply_patch::{Hunk, parse_patch};

    let Ok(parsed) = parse_patch(&input.patch) else {
        return false;
    };
    if parsed.hunks.is_empty() || !tracker.plan_file_is_safe() {
        return false;
    }
    let Some(plan_file) = canonical_file_target(tracker.plan_file_path()) else {
        return false;
    };

    parsed.hunks.iter().all(|hunk| {
        let path = match hunk {
            Hunk::AddFile { path, .. } => path,
            Hunk::UpdateFile {
                path,
                move_path: None,
                ..
            } => path,
            Hunk::DeleteFile { .. }
            | Hunk::UpdateFile {
                move_path: Some(_), ..
            } => return false,
        };
        canonical_file_target(&cwd.join(path)).is_some_and(|target| target == plan_file)
    })
}

fn plan_edit_auto_approved(
    tracker: &crate::session::plan_mode::PlanModeTracker,
    input: &ToolInput,
    access: &AccessKind,
    cwd: &Path,
    hook_asks: bool,
) -> bool {
    if hook_asks {
        return false;
    }
    match input {
        ToolInput::ApplyPatch(patch) => {
            tracker.is_active() && apply_patch_only_edits_plan_file(tracker, patch, cwd)
        }
        _ => match access {
            AccessKind::Edit(path) => tracker.should_auto_approve_edit(Path::new(path)),
            _ => false,
        },
    }
}

/// A call may have waited for permission or a file lock since preparation.
/// Once plan mode activates, only an edit carrying the capability acquired
/// for this plan can be admitted; subagent tasks keep their existing exemption.
fn plan_dispatch_allowed(
    tracker: &crate::session::plan_mode::PlanModeTracker,
    prepared: &PreparedToolCall,
    is_task: bool,
) -> bool {
    !tracker.is_active()
        || !prepared.is_edit
        || is_task
        || prepared
            .plan_file
            .as_ref()
            .is_some_and(|plan| plan.path() == tracker.plan_file_path())
}

/// Resolve every path a patch will write, delete, or move using the same cwd
/// and parser as the patch tool. Inspect the effective input after hooks.
fn patch_edit_targets(tool_input: &ToolInput, cwd: &Path) -> Result<Option<Vec<String>>, String> {
    use xai_grok_tools::implementations::codex::apply_patch::{Hunk, parse_patch};

    let ToolInput::ApplyPatch(input) = tool_input else {
        return Ok(None);
    };
    let parsed = parse_patch(&input.patch).map_err(|error| format!("Invalid patch: {error}"))?;
    if parsed.hunks.is_empty() {
        return Err("Patch has no file targets".to_owned());
    }
    let mut targets = Vec::new();
    for hunk in &parsed.hunks {
        let mut add = |path: &Path| -> Result<(), String> {
            let resolved = cwd.join(path);
            let target = resolved
                .to_str()
                .ok_or_else(|| "Patch target is not valid UTF-8".to_owned())?;
            targets.push(target.to_owned());
            Ok(())
        };
        match hunk {
            Hunk::AddFile { path, .. } | Hunk::DeleteFile { path } => add(path)?,
            Hunk::UpdateFile {
                path, move_path, ..
            } => {
                add(path)?;
                if let Some(destination) = move_path {
                    add(destination)?;
                }
            }
        }
    }
    Ok(Some(targets))
}
/// Typed view of an `exit_plan_mode` approval decision. The wire type
/// (`ExitPlanModeExtResponse`) carries `outcome` as a string; both the mid-turn
/// intercept and the resume re-park match on this enum instead. Unknown /
/// unrecognized outcomes map to [`Cancelled`](Self::Cancelled) so the session
/// fails CLOSED (stays in plan mode) rather than auto-approving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PlanApprovalOutcome {
    Approved,
    Cancelled,
    Abandoned,
}
impl PlanApprovalOutcome {
    fn from_response(
        resp: &xai_grok_tools::implementations::grok_build::exit_plan_mode::ExitPlanModeExtResponse,
    ) -> Self {
        match resp.outcome.as_str() {
            "approved" => Self::Approved,
            "abandoned" => Self::Abandoned,
            _ => Self::Cancelled,
        }
    }
}
/// Classify an `ext_method` failure: `true` when the reverse-request could not
/// be DELIVERED to any client (no interactive client wired — headless / SDK),
/// `false` when it was delivered but the client went away before answering
/// (quit / disconnect / leader restart).
///
/// Uses `xai_acp_lib`'s TYPED [`AcpChannelFailure`](xai_acp_lib::AcpChannelFailure)
/// discriminant (carried in the error's `data`) rather than substring-matching
/// another crate's message text: `SendFailed` (enqueue failed → no connection) →
/// `true`; `RecvFailed` (delivered then dropped) → `false`. Any other error
/// (including a non-`acp_send` error) defaults to `false` so the approval is
/// kept pending and never auto-approved.
fn ext_method_no_client(err: &acp::Error) -> bool {
    matches!(
        xai_acp_lib::acp_channel_failure(err),
        Some(xai_acp_lib::AcpChannelFailure::SendFailed)
    )
}
/// Model-facing turn injected after a resumed plan is approved.
const PLAN_APPROVED_IMPLEMENT_MESSAGE: &str =
    "The user approved the plan. Implement the plan in plan.md.";
/// Shared "revise the plan" message for the request-changes outcome, used by
/// both the mid-turn intercept and the resume re-park.
fn revise_plan_message(feedback: &str) -> String {
    let feedback = feedback.trim();
    if feedback.is_empty() {
        "The user wants to revise the plan. \
         Ask the user what changes they would like to make."
            .to_string()
    } else {
        format!("The user wants to revise the plan. The user said:\n{feedback}")
    }
}
/// What the resume re-park does with the user's decision. Extracted
/// from `resume_plan_approval` so the branch logic is unit-testable without
/// driving a real turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ResumeAction {
    /// Approved: leave plan mode and start an implement turn (Agent mode).
    LeaveAndImplement,
    /// Request changes: stay in plan mode and start a revise turn (Plan mode).
    StayAndRevise(String),
    /// Abandoned: leave plan mode and wait for the user (no turn).
    LeaveOnly,
}
fn resume_action_for(outcome: PlanApprovalOutcome, feedback: Option<String>) -> ResumeAction {
    match outcome {
        PlanApprovalOutcome::Approved => ResumeAction::LeaveAndImplement,
        PlanApprovalOutcome::Cancelled => {
            ResumeAction::StayAndRevise(revise_plan_message(feedback.as_deref().unwrap_or("")))
        }
        PlanApprovalOutcome::Abandoned => ResumeAction::LeaveOnly,
    }
}
pub(super) struct BridgeToolSuccess<'a> {
    pub tool_call_id: &'a acp::ToolCallId,
    pub call_id: &'a str,
    pub requested_tool_name: &'a str,
    pub effective_tool_name: &'a str,
    pub drained: DrainedToolSuccess,
    pub concatenated_json_count: usize,
    pub coercion_note: Option<&'a str>,
    pub model_id: &'a str,
    pub tool_parsed_args: &'a serde_json::Value,
    pub model_output_override: Option<String>,
}
impl SessionActor {
    /// Bind a local MCP invocation to the exact catalog visible during
    /// preparation. Managed gateway targets do not use a local binding.
    pub(super) async fn capture_prepared_mcp_binding(
        &self,
        tool_name: &str,
    ) -> Result<Option<xai_grok_tools::types::resources::McpCatalogBinding>, ()> {
        let Some((server, tool)) = parse_mcp_tool_name(tool_name) else {
            return Ok(None);
        };
        let state = self.mcp_state.lock().await;
        if !state.has_local_server(&server) {
            return Ok(None);
        }
        state
            .capture_catalog_binding(&server, &tool)
            .map(Some)
            .ok_or(())
    }

    /// Merge the canonical `x.ai/tool` identity envelope into a tool-call
    /// event's `_meta`, resolving the tool from the live toolset by wire name.
    pub(super) fn stamp_tool_meta(
        &self,
        existing: Option<acp::Meta>,
        wire_name: &str,
        parsed: Option<&ToolInput>,
    ) -> Option<acp::Meta> {
        let toolset = self.agent.borrow().tool_bridge().toolset();
        xai_grok_tools::normalization::merge_tool_meta(
            &toolset,
            existing.map(serde_json::Value::Object),
            wire_name,
            parsed,
        )
        .and_then(|v| v.as_object().cloned())
    }
    #[tracing::instrument(
        name = "tools.execute",
        skip_all,
        fields(
            tool_count = tool_calls.len(),
            model_id,
            session_id = %self.session_info.id.0
        )
    )]
    pub(super) async fn execute_tool_calls(
        &self,
        tool_calls: Vec<crate::sampling::types::ToolCallResponse>,
        requested_model: Option<String>,
    ) -> Result<ToolLoop, acp::Error> {
        if let Some(model) = requested_model.as_deref() {
            tracing::Span::current().record("model_id", model);
        }
        let swarm_call = tool_calls
            .iter()
            .any(|call| call.function.name == "agent_swarm");
        if swarm_call && tool_calls.len() != 1 {
            const ERROR: &str = "`agent_swarm` must be the only tool call in its batch. Inspect briefly, then make one exclusive agent_swarm call for independent work; use ordinary task calls for heterogeneous small work.";
            for call in tool_calls {
                if records_model_tool_results() {
                    self.chat_state_handle
                        .push_tool_result(ConversationItem::tool_result(call.id, ERROR));
                }
            }
            return Ok(ToolLoop::Continue);
        }
        if swarm_call {
            let inactive = !self.state.lock().await.swarm_mode.enabled();
            if inactive {
                self.enter_swarm_mode(crate::session::swarm_mode::SwarmModeTrigger::Tool)
                    .await;
            }
        }
        let mut final_result: Option<ToolLoop> = None;
        let mut deferred_followups: Vec<ConversationItem> = Vec::new();
        let tool_calls = self.reject_excess_media_gen_calls(tool_calls).await?;
        if !tool_calls.is_empty() {
            if tool_calls.len() > 1 {
                let kind_of = |name: &str| self.agent.borrow().tool_bridge().tool_kind(name);
                let (body, tail) = split_exit_plan_tail(tool_calls, kind_of);
                if !body.is_empty() {
                    self.execute_tool_calls_batch(
                        body,
                        &mut deferred_followups,
                        &mut final_result,
                        requested_model.as_deref(),
                    )
                    .await?;
                }
                if !tail.is_empty() {
                    self.execute_tool_calls_batch(
                        tail,
                        &mut deferred_followups,
                        &mut final_result,
                        requested_model.as_deref(),
                    )
                    .await?;
                }
            } else {
                self.execute_tool_calls_batch(
                    tool_calls,
                    &mut deferred_followups,
                    &mut final_result,
                    requested_model.as_deref(),
                )
                .await?;
            }
        }
        {
            let _span = if !deferred_followups.is_empty() {
                Some(
                    tracing::info_span!(
                        "tools.deferred_followups",
                        count = deferred_followups.len()
                    )
                    .entered(),
                )
            } else {
                None
            };
            for chat in deferred_followups {
                self.chat_state_handle.push_user_message(chat);
            }
        }
        self.flush_code_mode_hook_followups();
        self.drain_interjections_at_safe_point().await;
        self.flush_pending_skill_reminders().await;
        if let Some(final_result) = final_result {
            return Ok(final_result);
        }
        Ok(ToolLoop::Continue)
    }

    /// Deliver nested Code Mode hook context once, even when no direct tool
    /// batch follows the control call that collected it.
    pub(super) fn flush_code_mode_hook_followups(&self) {
        for chat in self.code_mode_hook_followups.borrow_mut().drain(..) {
            self.chat_state_handle.push_user_message(chat);
        }
    }
    async fn reject_excess_media_gen_calls(
        &self,
        tool_calls: Vec<crate::sampling::types::ToolCallResponse>,
    ) -> Result<Vec<crate::sampling::types::ToolCallResponse>, acp::Error> {
        let kind_of = |name: &str| self.agent.borrow().tool_bridge().tool_kind(name);
        let (allowed, rejected) = xai_grok_tools::media_gen_limits::partition_media_gen_batch(
            tool_calls,
            |call| call.function.name.as_str(),
            |call| kind_of(&call.function.name),
            &self.rebuild_spec.media_gen_batch_limits,
        );
        if rejected.is_empty() {
            return Ok(allowed);
        }
        let rejected_count = rejected.len();
        let mut rejected_by_name: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for (call, reason) in rejected {
            let tool_name = call.function.name.clone();
            *rejected_by_name.entry(tool_name.clone()).or_default() += 1;
            let tool_call_id = acp::ToolCallId::new(std::sync::Arc::from(call.id.clone()));
            let early_raw_input =
                serde_json::from_str::<serde_json::Value>(&call.function.arguments).ok();
            let meta = self.stamp_tool_meta(None, &tool_name, None);
            self.send_update(
                acp::SessionUpdate::ToolCall(
                    acp::ToolCall::new(tool_call_id.clone(), tool_name.clone())
                        .kind(acp::ToolKind::Other)
                        .status(acp::ToolCallStatus::Pending)
                        .raw_input(early_raw_input)
                        .meta(meta),
                ),
                None,
            )
            .await;
            self.handle_tool_not_executed(&call.id, &tool_call_id, reason)
                .await?;
        }
        let limits = &self.rebuild_spec.media_gen_batch_limits;
        for (name, rejected_count) in &rejected_by_name {
            let max = self
                .agent
                .borrow()
                .tool_bridge()
                .tool_kind(name)
                .and_then(|kind| {
                    xai_grok_tools::media_gen_limits::max_calls_per_batch(kind, limits)
                })
                .unwrap_or(0);
            let admitted = allowed
                .iter()
                .filter(|call| call.function.name == *name)
                .count();
            xai_grok_telemetry::unified_log::info(
                "shell.media_gen.batch_rejected",
                Some(self.session_info.id.0.as_ref()),
                Some(serde_json::json!({
                    "tool_name": name,
                    "total": admitted + rejected_count,
                    "rejected": rejected_count,
                    "max": max,
                    "disposition": "first_k_tail",
                })),
            );
        }
        tracing::warn!(
            session_id = %self.session_info.id.0,
            rejected = rejected_count,
            allowed = allowed.len(),
            "media_gen batch limit rejected tool calls"
        );
        Ok(allowed)
    }
    /// Prepare → dispatch → post-flight. Caller owns the outer tail flush.
    async fn execute_tool_calls_batch(
        &self,
        tool_calls: Vec<crate::sampling::types::ToolCallResponse>,
        deferred_followups: &mut Vec<ConversationItem>,
        final_result: &mut Option<ToolLoop>,
        requested_model: Option<&str>,
    ) -> Result<(), acp::Error> {
        let delivery_scope = self
            .rebuild_spec
            .tools_notification_handle
            .current_delivery_scope();
        let mut approved: Vec<PreparedToolCall> = Vec::new();
        let mut mcp_file_budget = mcp_file_input::McpFileBatchBudget::default();
        for call in tool_calls.into_iter() {
            if final_result.is_none() {
                if let Some(stop) = self.current_hook_stop() {
                    *final_result = Some(ToolLoop::HookStop(stop));
                }
            }
            if final_result.is_some() {
                let message = match &*final_result {
                    Some(ToolLoop::PermissionReject { .. }) => {
                        format!(
                            "Tool execution cancelled due to earlier permission rejection for tool `{}`",
                            call.function.name
                        )
                    }
                    Some(ToolLoop::Cancelled) => {
                        format!(
                            "Tool execution cancelled due to earlier user cancellation for tool `{}`",
                            call.function.name
                        )
                    }
                    Some(ToolLoop::FollowupMessage(_)) => {
                        format!(
                            "Tool execution cancelled due to earlier user followup message for tool `{}`",
                            call.function.name
                        )
                    }
                    _ => {
                        format!("Tool execution cancelled for tool `{}`", call.function.name)
                    }
                };
                if records_model_tool_results() {
                    self.chat_state_handle
                        .push_tool_result(ConversationItem::tool_result(call.id.clone(), message));
                }
                continue;
            }
            self.emit_event(crate::session::events::Event::ToolStarted {
                tool_name: call.function.name.clone(),
            });
            self.observability_bridge
                .emit(
                    xai_tool_protocol::session_event::SessionEvent::ToolCallStarted {
                        tool_call_id: call.id.clone(),
                        tool_name: call.function.name.clone(),
                        turn_number: self.current_turn_number.get(),
                    },
                )
                .await;
            let call_name = call.function.name.clone();
            match self
                .prepare_tool_call(call, deferred_followups, requested_model)
                .await?
            {
                Ok(prepared) => {
                    if let Err(error) = mcp_file_budget.admit(&prepared) {
                        self.handle_tool_not_executed(
                            &prepared.call_id,
                            &prepared.tool_call_id,
                            error,
                        )
                        .await?;
                        self.events.tool_finished();
                    } else {
                        approved.push(prepared);
                    }
                }
                Err(tool_loop) => {
                    if matches!(
                        tool_loop,
                        ToolLoop::PermissionReject { .. } | ToolLoop::HookDenied { .. }
                    ) {
                        self.turn_report.verification.borrow_mut().repair_blocked = true;
                    }
                    self.events.tool_finished();
                    if let Some((server, tool)) =
                        crate::session::mcp_servers::parse_mcp_tool_name(&call_name)
                    {
                        let error_reason = match &tool_loop {
                            ToolLoop::PermissionReject { reason, .. } => reason.clone(),
                            ToolLoop::Cancelled => "cancelled".to_string(),
                            ToolLoop::FollowupMessage(_) => "followup".to_string(),
                            ToolLoop::HookDenied { hook_name, .. } => {
                                format!("hook_denied:{hook_name}")
                            }
                            other => format!("{other:?}"),
                        };
                        self.emit_event(xai_grok_session_events::Event::McpToolCallCompleted {
                            server_name: server.to_string(),
                            tool_name: tool.to_string(),
                            call_id: call_name.clone(),
                            duration_ms: 0,
                            success: false,
                            is_timeout: false,
                            error: Some(error_reason),
                            reconnect_attempted: false,
                            auth_retry_attempted: false,
                        });
                    }
                    if matches!(
                        tool_loop,
                        ToolLoop::PermissionReject { .. }
                            | ToolLoop::Cancelled
                            | ToolLoop::FollowupMessage(_)
                            | ToolLoop::HookStop(_)
                    ) && final_result.is_none()
                    {
                        *final_result = Some(tool_loop);
                    }
                }
            }
        }
        if final_result.is_none() {
            if let Some(stop) = self.current_hook_stop() {
                *final_result = Some(ToolLoop::HookStop(stop));
            }
        }
        if matches!(final_result, Some(ToolLoop::HookStop(_))) {
            self.cancel_prepared_after_hook_stop(approved).await?;
            return Ok(());
        }
        if approved.iter().any(|p| p.tool_name == "search_tool") {
            self.retry_auth_required_servers().await;
            self.retry_unreachable_servers().await;
        }
        let path_toolset = self.agent.borrow().tool_bridge().toolset();
        let file_locks = self.tool_context.file_dispatch_locks.clone();
        let shared_xai_recovery = Arc::new(tokio::sync::OnceCell::<bool>::const_new());
        let shared_codex_recovery = Arc::new(tokio::sync::OnceCell::<bool>::const_new());
        let workspace_ops = self.workspace_ops.clone();
        let sandbox_transport: Arc<dyn xai_grok_workspace::permission::PermissionHookTransport> =
            Arc::new(
                crate::session::sandbox_permission::AcpSandboxPermissionTransport {
                    gateway: self.notifications.gateway.clone(),
                    session_id: self.session_info.id.clone(),
                    pending: self.pending_interactions.clone(),
                },
            );
        if should_flush_held_queue_before_wait(
            approved.iter().any(|prepared| {
                is_interruptible_wait_tool(&prepared.tool_name, prepared.authored_arguments())
            }),
            crate::util::config::follow_up_steer_enabled().await,
            self.goal_loop_active(),
        ) {
            self.promote_queued_as_interjections().await;
        }
        if let Some(stop) = self.current_hook_stop() {
            *final_result = Some(ToolLoop::HookStop(stop));
            self.cancel_prepared_after_hook_stop(approved).await?;
            return Ok(());
        }
        let pending_interjections = self.pending_interjections.clone();
        let parent_interject = self.tool_context.parent_interject.clone();
        let native_agents_enabled = {
            let sampling = self.rebuild_spec.active_sampling_config.read();
            self.models_manager
                .model_supports_codex_multi_agent_v2(&sampling.model)
        };
        let session_id: Arc<str> = Arc::from(&*self.session_info.id.0);
        let session_cwd = self.session_info.cwd.clone();
        let turn = i64::try_from(self.current_turn_number.get()).ok();
        let display_cwd = self.display_cwd.get().cloned();
        let hook_stop_token = self.current_hook_stop_token();
        let plan_mode = self.plan_mode.clone();
        let verification_window = self.verification_window(&approved).await;
        let dispatch_futures: Vec<_> = approved
            .iter()
            .enumerate()
            .map(|(idx, prepared)| {
                let am = self.auth_manager.clone();
                let auth_refresh_route = self.tool_auth_refresh_route(&prepared.tool_name);
                let shared_recovery = match auth_refresh_route {
                    ToolAuthRefreshRoute::XaiSession => Arc::clone(&shared_xai_recovery),
                    ToolAuthRefreshRoute::CodexOAuth => Arc::clone(&shared_codex_recovery),
                };
                let workspace_ops = workspace_ops.clone();
                let sandbox_transport = sandbox_transport.clone();
                let session_id = session_id.clone();
                let pending_interjections = pending_interjections.clone();
                let parent_interject = parent_interject.clone();
                let blocking_wait_depth = self.tool_context.blocking_wait_depth.clone();
                let session_cwd = session_cwd.clone();
                let display_cwd = display_cwd.clone();
                let hook_stop_token = hook_stop_token.clone();
                let delivery_scope = delivery_scope.clone();
                let plan_mode = plan_mode.clone();
                let is_task = path_toolset.tool_kind_map().get(&prepared.tool_name)
                    == Some(&xai_grok_tools::types::tool::ToolKind::Task);
                let interruptible =
                    is_interruptible_wait_tool(&prepared.tool_name, prepared.authored_arguments())
                        || (native_agents_enabled && prepared.tool_name == "wait_agent");
                let prepared = {
                    let mut dispatch_prepared = prepared.clone();
                    if interruptible
                        && let InterruptedWaitFilter::Rewritten { kept, requested } =
                            apply_interrupted_wait_filter(
                                &blocking_wait_depth,
                                &mut dispatch_prepared.parsed_args,
                            )
                    {
                        tracing::info!(
                            tool = %dispatch_prepared.tool_name,
                            kept = kept.len(),
                            requested,
                            "strip post-interrupt side-work from wait_all"
                        );
                    }
                    Arc::new(dispatch_prepared)
                };
                let lock_path = lock_path_for_prepared(
                    &prepared,
                    self.tool_context.cwd.as_path(),
                    &path_toolset,
                );
                let file_locks = file_locks.clone();
                let tools_execute_span = tracing::Span::current();
                async move {
                    let exec_start = std::time::Instant::now();
                    let tool_span = crate::session::telemetry::tool_execution_span(
                        &tools_execute_span,
                        session_id.as_ref(),
                        &prepared.tool_name,
                        prepared.hook_tool_name(),
                        &prepared.call_id,
                        prepared.raw_arguments.len(),
                        false,
                    );
                    let tool_span_for_record = tool_span.clone();
                    let origin = crate::session::telemetry::model_origin(
                        &prepared.invocation_id,
                        session_id.as_ref(),
                        turn,
                        prepared.model_id.as_deref(),
                        &prepared.tool_id,
                        prepared.tool_version.as_deref(),
                    );
                    let latest_slot = std::sync::Arc::new(parking_lot::Mutex::new(
                        xai_grok_tools::types::source_summary::SourceSummarySlot::new(),
                    ));
                    let mailbox_receipt_slot = xai_grok_tools::implementations::grok_build::task::types::MailboxReceiptSlot::default();
                    let run_tool = || {
                        let mailbox_receipt_slot = mailbox_receipt_slot.clone();
                        let prepared = Arc::clone(&prepared);
                        let workspace_ops = workspace_ops.clone();
                        let sandbox_transport = sandbox_transport.clone();
                        let session_id = session_id.clone();
                        let lock_path = lock_path.clone();
                        let file_locks = file_locks.clone();
                        let latest_slot = std::sync::Arc::clone(&latest_slot);
                        let origin = origin.clone();
                        let hook_stop_token = hook_stop_token.clone();
                        let delivery_scope = delivery_scope.clone();
                        let plan_mode = plan_mode.clone();
                        async move {
                            let slot =
                                xai_grok_tools::types::source_summary::SourceSummarySlot::new();
                            *latest_slot.lock() = slot.clone();
                            let result = {
                                let _guard = file_locks.lock(
                                    lock_path,
                                    prepared.is_read_only,
                                    prepared.is_edit,
                                ).await;
                                if hook_stop_token.as_ref().is_some_and(|token| token.is_cancelled()) {
                                    return Err(xai_tool_runtime::ToolError::new(
                                        xai_tool_runtime::ToolErrorKind::Cancelled,
                                        "Tool execution stopped by a hook".to_string(),
                                    ));
                                }
                                if !plan_dispatch_allowed(&plan_mode.lock(), &prepared, is_task) {
                                    return Err(xai_tool_runtime::ToolError::custom(
                                        "plan_mode_changed",
                                        "Tool was not executed because plan mode became active; only the plan file may be edited".to_owned(),
                                    ));
                                }
                                dispatch_observed(
                                    &workspace_ops,
                                    &prepared,
                                    &session_id,
                                    origin,
                                    slot,
                                    Some(sandbox_transport),
                                    delivery_scope,
                                    Some(mailbox_receipt_slot),
                                )
                                .await
                            };
                            result
                        }
                    };
                    let wait_guard = interruptible
                        .then(|| BlockingWaitGuard::enter(blocking_wait_depth.clone()));
                    let (result, wait_aborted) = if interruptible {
                        async {
                            tokio::select! {
                                biased;
                                result = call_with_auth_retry(
                                    am.as_ref(),
                                    auth_refresh_route,
                                    Some(&shared_recovery),
                                    &prepared.tool_name,
                                    run_tool,
                                ) => (result, false),
                                cause = wait_for_wait_interrupt(&pending_interjections, &parent_interject) => {
                                    tracing::info!(
                                        tool = %prepared.tool_name,
                                        ?cause,
                                        "abort wait tool: interjection pending"
                                    );
                                    if cause == WaitInterruptCause::ParentInterject {
                                        parent_interject.set_pending(false);
                                    }
                                    if native_agents_enabled && prepared.tool_name == "wait_agent" {
                                        let value = serde_json::json!({"updates": [], "interrupted": true, "timed_out": false});
                                        (Ok(ToolRunResult {
                                            prompt_text: value.to_string(),
                                            output: ToolsToolOutput::Dynamic(value.into()),
                                            effective_tool_name: None,
                                        }), true)
                                    } else {
                                        (Ok(interrupted_wait_tool_result(
                                            prepared.authored_arguments(),
                                            cause,
                                        )), true)
                                    }
                                }
                            }
                        }
                        .instrument(tool_span)
                        .await
                    } else {
                        (
                            call_with_auth_retry(
                                am.as_ref(),
                                auth_refresh_route,
                                Some(&shared_recovery),
                                &prepared.tool_name,
                                run_tool,
                            )
                            .instrument(tool_span)
                            .await,
                            false,
                        )
                    };
                    if let Some(guard) = wait_guard.as_ref() {
                        let waited = wait_task_ids_from_args(prepared.authored_arguments());
                        let finished = if wait_aborted {
                            Vec::new()
                        } else {
                            result.as_ref().map(finished_wait_ids).unwrap_or_default()
                        };
                        record_interruptible_wait_outcome(
                            &blocking_wait_depth,
                            guard.generation(),
                            waited,
                            wait_aborted,
                            &finished,
                        );
                    }
                    let duration_ms = exec_start.elapsed().as_millis() as u64;
                    let outcome = tool_output_span_outcome(&result);
                    let display_path = display_cwd.as_deref().map(std::path::Path::new);
                    let summary = latest_slot.lock().snapshot();
                    let (projection, success) = crate::session::telemetry::record_tool_execution(
                        tool_span_for_record,
                        crate::session::telemetry::ToolExecutionInput {
                            prepared: crate::session::telemetry::PreparedToolFacts {
                                requested_model: prepared.model_id.as_deref(),
                                invocation_id: &prepared.invocation_id,
                                tool_id: &prepared.tool_id,
                                tool_version: prepared.tool_version.as_deref(),
                                args: prepared.authored_arguments(),
                            },
                            output: result.as_ref().ok().map(|tool_result| &tool_result.output),
                            legacy_outcome: outcome,
                            legacy_success: result
                                .as_ref()
                                .ok()
                                .is_some_and(|tool_result| !tool_result.output.is_error()),
                            result_size: result
                                .as_ref()
                                .ok()
                                .map(|tool_result| tool_result.prompt_text.len() as i64)
                                .unwrap_or(0),
                            cwd: std::path::Path::new(&session_cwd),
                            display_cwd: display_path,
                            summary: Some(&summary),
                            origin: Some(&origin),
                        },
                    );
                    xai_grok_telemetry::unified_log::info(
                        "shell.tool.exec_done",
                        Some(session_id.as_ref()),
                        Some(serde_json::json!({
                            "tool_name": prepared.tool_name.as_str(),
                            "tool_call_id": prepared.call_id.as_str(),
                            "elapsed_ms": duration_ms,
                            "success": success,
                            "outcome": crate::session::telemetry::coarse_span_outcome(
                                outcome,
                                &projection.source,
                            ),
                        })),
                    );
                    (idx, result, duration_ms, projection, mailbox_receipt_slot)
                }
            })
            .collect();
        tokio::task::yield_now().await;
        let mut dispatch_stream = futures::stream::FuturesUnordered::new();
        for fut in dispatch_futures {
            dispatch_stream.push(fut);
        }
        let mut approved_slots: Vec<Option<PreparedToolCall>> =
            approved.into_iter().map(Some).collect();
        let (dispatch_tx, mut dispatch_rx) = tokio::sync::mpsc::unbounded_channel::<(
            usize,
            Result<ToolRunResult, xai_tool_runtime::ToolError>,
            u64,
            crate::session::telemetry::ToolCallProjection,
            xai_grok_tools::implementations::grok_build::task::types::MailboxReceiptSlot,
        )>();
        let drainer = tokio::spawn(async move {
            while let Some(item) = dispatch_stream.next().await {
                if dispatch_tx.send(item).is_err() {
                    break;
                }
            }
        });
        let _drainer_guard = crate::util::AbortOnDrop(drainer);
        while let Some((idx, result, duration_ms, projection, mailbox_receipt_slot)) =
            dispatch_rx.recv().await
        {
            let mailbox_receipt = mailbox_receipt_slot.take();
            let prepared = approved_slots[idx]
                .take()
                .expect("dispatch index should match an approved slot exactly once");
            self.observe_tool(&verification_window, &prepared, result.as_ref().ok());
            self.signals_handle().record_tool_call(&prepared.tool_name);
            let tool_call_id = if prepared.call_id.is_empty() {
                tracing::warn!(
                    tool = %prepared.tool_name,
                    batch_idx = idx,
                    "tool call id empty; synthesizing join key"
                );
                format!("missing-call-id-{idx}")
            } else {
                prepared.call_id.clone()
            };
            self.events.tool_started(
                prepared.tool_name.clone(),
                tool_call_id.clone(),
                duration_ms,
            );
            let mut post_tool_use_delivery = None;
            let mut post_tool_use_failure_contexts = Vec::new();
            let tool_result_size_bytes = match &result {
                Ok(tool_result) => Some(tool_result.prompt_text.len() as u64),
                Err(_) => None,
            };
            let tool_failed = match &result {
                Ok(tool_result) => {
                    crate::session::telemetry::record_completed_tool_output(
                        &tool_result.output,
                        duration_ms,
                        self.telemetry_enabled
                            && self
                                .feedback_manager
                                .provider_boundary()
                                .allows_xai_export(),
                    );
                    tool_result.output.is_error()
                }
                Err(_) => true,
            };
            let tool_loop = match result {
                Ok(tool_result) => {
                    let effective_tool_name = tool_result
                        .effective_tool_name
                        .clone()
                        .or_else(|| prepared.dispatch_target_name.clone())
                        .unwrap_or_else(|| prepared.tool_name.clone());
                    let drained = DrainedToolSuccess::new(tool_result);
                    let (model_output_override, deferred_hook_scrollback) =
                        if is_mcp_error_result(drained.output()) {
                            post_tool_use_failure_contexts = self
                                .dispatch_tool_failure(
                                    &prepared,
                                    drained.output().to_prompt_format(),
                                    duration_ms,
                                )
                                .await;
                            (None, None)
                        } else {
                            let (mut delivery, scrollback) = self
                                .dispatch_post_tool_use_hook(
                                    &prepared,
                                    drained.output(),
                                    Some(duration_ms),
                                )
                                .await;
                            if let Some(stop) = delivery.force_stop.clone() {
                                if final_result.is_none() {
                                    *final_result = Some(ToolLoop::HookStop(stop));
                                }
                            }
                            let replacement = delivery.model_output.take();
                            post_tool_use_delivery = Some(delivery);
                            (replacement, scrollback)
                        };
                    let bridge_result = self
                        .handle_bridge_tool_success_with_mailbox_receipt(
                            BridgeToolSuccess {
                                tool_call_id: &prepared.tool_call_id,
                                call_id: &prepared.call_id,
                                requested_tool_name: &prepared.tool_name,
                                effective_tool_name: &effective_tool_name,
                                drained,
                                concatenated_json_count: prepared.concatenated_json_count,
                                coercion_note: prepared.coercion_note.as_deref(),
                                model_id: prepared.model_id.as_deref().unwrap_or(""),
                                tool_parsed_args: prepared.authored_arguments(),
                                model_output_override,
                            },
                            mailbox_receipt,
                        )
                        .await;
                    if let Some(scrollback) = deferred_hook_scrollback {
                        self.emit_post_tool_use_scrollback(scrollback).await;
                    }
                    let followups = bridge_result?;
                    deferred_followups.extend(followups);
                    if prepared.tool_name == "search_tool" {
                        let pi = self.chat_state_handle.get_prompt_index().await as i64;
                        self.last_search_prompt_index
                            .store(pi, std::sync::atomic::Ordering::Relaxed);
                    }
                    ToolLoop::Continue
                }
                Err(err) => {
                    drop(mailbox_receipt);
                    let err: anyhow::Error = err.into();
                    let err_followups = self
                        .handle_tool_error(
                            &prepared.tool_call_id,
                            &prepared.call_id,
                            &prepared.tool_name,
                            prepared.dispatch_target_name.as_deref(),
                            &err,
                            prepared.model_id.as_deref().unwrap_or(""),
                            prepared.coercion_note.as_deref(),
                        )
                        .await;
                    deferred_followups.extend(err_followups);
                    post_tool_use_failure_contexts = self
                        .dispatch_tool_failure(&prepared, format!("{err:#}"), duration_ms)
                        .await;
                    ToolLoop::Continue
                }
            };
            {
                let bridge = self.agent.borrow().tool_bridge().clone();
                if let Some(effects) = bridge.apply_pending_skill_update().await {
                    if let Some(item) = self.wrap_skill_reminder(&effects) {
                        deferred_followups.push(item);
                    }
                    if effects.send_available_commands {
                        self.send_available_commands_update().await;
                    }
                }
            }
            deferred_followups.extend(self.tool_hook_followups(
                &prepared,
                post_tool_use_delivery,
                post_tool_use_failure_contexts,
            ));
            self.events.tool_finished();
            let tool_outcome = match &tool_loop {
                _ if tool_failed => crate::session::events::ToolOutcome::Error,
                ToolLoop::Continue => crate::session::events::ToolOutcome::Success,
                ToolLoop::PermissionReject { .. } => {
                    crate::session::events::ToolOutcome::PermissionRejected
                }
                ToolLoop::Cancelled => crate::session::events::ToolOutcome::PermissionCancelled,
                ToolLoop::FollowupMessage(_) => crate::session::events::ToolOutcome::Followup,
                ToolLoop::HookDenied { .. } => crate::session::events::ToolOutcome::HookDenied,
                ToolLoop::HookStop(_) => crate::session::events::ToolOutcome::HookDenied,
                ToolLoop::NonExistingTool | ToolLoop::ToolParsingError => {
                    crate::session::events::ToolOutcome::InvalidTool
                }
            };
            if let Some(file) = &prepared.mcp_file {
                file.complete(tool_outcome.ran_successfully());
            }
            self.signals_handle().record_tool_duration(
                &prepared.tool_name,
                &tool_call_id,
                duration_ms,
            );
            self.emit_event(crate::session::events::Event::ToolCompleted {
                tool_name: prepared.tool_name.clone(),
                duration_ms,
                outcome: tool_outcome,
                tool_call_id: tool_call_id.clone(),
                source: crate::session::events::ToolCompletedSource::Shell,
                rewriting_hook: prepared.rewriting_hook.clone(),
            });
            self.observability_bridge
                .emit(
                    xai_tool_protocol::session_event::SessionEvent::ToolCallCompleted {
                        tool_call_id: prepared.call_id.clone(),
                        tool_name: prepared.tool_name.clone(),
                        duration_ms,
                        outcome: map_tool_outcome(tool_outcome),
                    },
                )
                .await;
            let (ext_file_path, ext_parameters) = if xai_grok_telemetry::external::is_active() {
                let parsed: Option<serde_json::Value> =
                    serde_json::from_str(&prepared.raw_arguments).ok();
                let file_path = parsed.as_ref().and_then(|v| {
                    ["file_path", "target_file", "filePath", "path"]
                        .iter()
                        .find_map(|k| v.get(*k).and_then(|p| p.as_str()))
                        .map(str::to_owned)
                });
                (file_path, parsed)
            } else {
                (None, None)
            };
            xai_grok_telemetry::session_ctx::log_event(crate::session::telemetry::completed_event(
                crate::session::telemetry::CompletedTool {
                    tool_name: &prepared.tool_name,
                    projection: &projection,
                    outcome: tool_outcome,
                    hook_rewrote: prepared.rewriting_hook.is_some(),
                    duration_ms,
                    tool_result_size_bytes,
                    file_path: ext_file_path,
                    parameters: ext_parameters,
                    // Content-free posture: the fork's ToolCallCompleted event
                    // carries no tool output or error text.
                    tool_use_id: None,
                    tool_output: None,
                    error_message: None,
                },
            ));
            tracing::info_span!(
                "tool.execution",
                tool_name = %prepared.tool_name,
                tool_use_id = %prepared.call_id,
                tool_input_size_bytes = prepared.raw_arguments.len() as i64,
                tool_result_size_bytes = tool_result_size_bytes.unwrap_or_default(),
                success = matches!(tool_outcome, crate::session::events::ToolOutcome::Success),
                outcome = <&'static str>::from(tool_outcome),
            )
            .in_scope(|| {});
            if let Some(artifact) = compaction_artifact_read(prepared.authored_arguments()) {
                tracing::info_span!(
                    "compaction.segment_read",
                    session_id = %self.session_info.id.0,
                    tool_name = %prepared.tool_name,
                    artifact = %artifact,
                    // i64: redact drops u64 (serializes as string). None ⇒ field omitted.
                    segment_index = artifact.segment_index().map(|i| i as i64),
                    success = matches!(tool_outcome, crate::session::events::ToolOutcome::Success),
                )
                .in_scope(|| {});
            }
            match &tool_loop {
                ToolLoop::PermissionReject { .. }
                | ToolLoop::Cancelled
                | ToolLoop::FollowupMessage(_) => {
                    if final_result.is_none() {
                        *final_result = Some(tool_loop);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    async fn cancel_prepared_after_hook_stop(
        &self,
        approved: Vec<PreparedToolCall>,
    ) -> Result<(), acp::Error> {
        for prepared in approved {
            self.handle_tool_not_executed(
                &prepared.call_id,
                &prepared.tool_call_id,
                "Tool execution stopped by an earlier hook".to_string(),
            )
            .await?;
            self.events.tool_finished();
        }
        Ok(())
    }

    /// Dispatch a tool invoked from an embedded Code Mode cell through the
    /// same parsing, plan-mode, hook, permission, auth-retry, and workspace
    /// path as a model-emitted function call. The result is returned to the
    /// JavaScript runtime and is deliberately not appended as a top-level
    /// function-call output in the model conversation. Tool stream progress
    /// items are forwarded through `progress` as observation-only chunks.
    pub(crate) async fn dispatch_code_mode_nested_tool(
        &self,
        invocation: xai_grok_code_mode_protocol::CodeModeNestedToolCall,
        cancellation_token: tokio_util::sync::CancellationToken,
        progress: xai_grok_code_mode_protocol::NestedToolProgressSink,
    ) -> Result<serde_json::Value, String> {
        // A yielded cell may keep an already-dispatched call alive after the
        // model turn ends. Hold a parent receipt while that call can still
        // register starts in its own independent scope.
        let parent_scope = self
            .rebuild_spec
            .tools_notification_handle
            .current_delivery_scope()
            .ok_or_else(|| "Code Mode has no active delivery scope".to_owned())?;
        // Interactive yielded cells may legitimately span turns; only
        // headless needs to hold the prompt open for an in-flight nested call.
        let mut delivery = if parent_scope.is_headless() {
            Some(
                self.rebuild_spec
                    .tools_notification_handle
                    .with_delivery_scope(Some(parent_scope.clone()))
                    .reserve_delivery()?,
            )
        } else {
            None
        };
        if let Some(delivery) = &mut delivery {
            delivery.mark_started();
        }
        let nested_scope = parent_scope.child();
        let result = MODEL_TOOL_RESULT_SINK
            .scope(ModelToolResultSink::CodeMode, async {
                self.dispatch_code_mode_nested_tool_inner(
                    invocation,
                    cancellation_token,
                    progress,
                    nested_scope.clone(),
                )
                .await
            })
            .await;
        let receipt = nested_scope
            .wait_bounded(std::time::Duration::from_secs(30))
            .await;
        if let Some(delivery) = delivery {
            delivery.resolve(receipt.clone());
        }
        receipt?;
        result
    }

    /// `notify()` emits an additional custom-tool output for the active exec
    /// call immediately, matching Codex's multi-output custom-call contract.
    pub(crate) async fn record_code_mode_notification(&self, call_id: String, text: String) {
        self.chat_state_handle
            .push_tool_result(ConversationItem::custom_tool_output(
                CustomToolOutputItem::text(call_id, text)
                    .with_name(xai_grok_code_mode_protocol::PUBLIC_TOOL_NAME),
            ));
    }

    async fn dispatch_code_mode_nested_tool_inner(
        &self,
        invocation: xai_grok_code_mode_protocol::CodeModeNestedToolCall,
        cancellation_token: tokio_util::sync::CancellationToken,
        progress: xai_grok_code_mode_protocol::NestedToolProgressSink,
        delivery_scope: xai_grok_tools::notification::BackgroundDeliveryScope,
    ) -> Result<serde_json::Value, String> {
        use xai_grok_code_mode_protocol::{CodeModeToolKind, PUBLIC_TOOL_NAME, WAIT_TOOL_NAME};

        let identity = self
            .hook_stop_identity()
            .ok_or_else(|| "Code Mode has no active prompt".to_string())?;

        if let Some(stop) = self.current_hook_stop() {
            cancellation_token.cancel();
            return Err(stop.reason);
        }
        if let Some(abort) = self.current_code_mode_nested_abort() {
            cancellation_token.cancel();
            return Err(abort.error_message());
        }
        let tool_name = invocation.tool_name.name;
        if matches!(tool_name.as_str(), PUBLIC_TOOL_NAME | WAIT_TOOL_NAME) {
            return Err(format!("`{tool_name}` cannot invoke itself from Code Mode"));
        }
        if crate::session::code_mode::is_code_mode_direct_only_tool(&tool_name) {
            return Err(format!(
                "`{tool_name}` is a direct-only control tool and cannot run inside a \
                 Code Mode cell; call the `{tool_name}` function tool directly instead"
            ));
        }
        let arguments = match (invocation.tool_kind, invocation.input) {
            (CodeModeToolKind::Function, None) => "{}".to_string(),
            (CodeModeToolKind::Function, Some(serde_json::Value::Object(map))) => {
                serde_json::to_string(&serde_json::Value::Object(map))
                    .map_err(|error| format!("failed to serialize `{tool_name}` input: {error}"))?
            }
            (CodeModeToolKind::Function, Some(_)) => {
                return Err(format!(
                    "tool `{tool_name}` expects a JSON object for arguments"
                ));
            }
            (CodeModeToolKind::Freeform, Some(serde_json::Value::String(input)))
                if tool_name == crate::session::code_mode::APPLY_PATCH_TOOL_NAME =>
            {
                serde_json::to_string(&serde_json::json!({ "patch": input })).map_err(|error| {
                    format!("failed to serialize `{tool_name}` free-form input: {error}")
                })?
            }
            (CodeModeToolKind::Freeform, Some(serde_json::Value::String(input))) => input,
            (CodeModeToolKind::Freeform, _) => {
                return Err(format!("tool `{tool_name}` expects a string input"));
            }
        };
        let model_call_id = format!("exec-{}", uuid::Uuid::now_v7());
        let call = crate::sampling::types::ToolCallResponse {
            id: model_call_id.clone(),
            kind: "function".to_string(),
            function: crate::sampling::types::ToolCallFunction {
                name: tool_name.clone(),
                arguments,
            },
            extra_content: None,
        };

        let active_model = self
            .rebuild_spec
            .active_sampling_config
            .read()
            .model
            .clone();
        let early_tool_call_id = acp::ToolCallId::new(Arc::from(
            xai_grok_sampling_types::conversation::provider_tool_call_id(&model_call_id),
        ));
        let mut deferred_followups = Vec::new();
        let mut prepared = tokio::select! {
            biased;
            _ = cancellation_token.cancelled() => {
                // Clean up any Pending ACP tool card emitted during pre-flight
                // without injecting a synthetic chat-state tool result (INV-CM-12).
                self.send_update(
                    acp::SessionUpdate::ToolCallUpdate(acp::ToolCallUpdate::new(
                        early_tool_call_id,
                        acp::ToolCallUpdateFields::new()
                            .status(Some(acp::ToolCallStatus::Failed))
                            .content(Some(vec![acp::ToolCallContent::from(format!(
                                "Code Mode tool `{tool_name}` was cancelled"
                            ))])),
                    )),
                    None,
                )
                .await;
                return Err(format!("Code Mode tool `{tool_name}` was cancelled"));
            }
            result = self.prepare_tool_call(call, &mut deferred_followups, Some(active_model.as_str())) => {
                if !deferred_followups.is_empty() {
                    self.code_mode_hook_followups
                        .borrow_mut()
                        .extend(std::mem::take(&mut deferred_followups));
                }
                match result.map_err(|error| error.to_string())? {
                    Ok(prepared) => prepared,
                    Err(ToolLoop::PermissionReject { tool_name: rejected_tool, reason }) => {
                        self.turn_report.verification.borrow_mut().repair_blocked = true;
                        self.record_code_mode_nested_abort(
                            &identity,
                            NestedTurnAbort::PermissionReject {
                                tool_name: rejected_tool,
                                reason: reason.clone(),
                            },
                        );
                        cancellation_token.cancel();
                        if let Some(owner) = self.current_code_mode_turn_owner().await {
                            owner.cancel();
                        }
                        return Err(format!("permission rejected for `{tool_name}`: {reason}"));
                    }
                    Err(ToolLoop::HookDenied { hook_name }) => {
                        self.turn_report.verification.borrow_mut().repair_blocked = true;
                        return Err(format!("hook `{hook_name}` denied `{tool_name}`"));
                    }
                    Err(ToolLoop::HookStop(stop)) => {
                        self.record_hook_stop_for(&identity, stop.clone());
                        cancellation_token.cancel();
                        return Err(stop.reason);
                    }
                    Err(ToolLoop::Cancelled) => {
                        self.record_code_mode_nested_abort(
                            &identity,
                            NestedTurnAbort::Cancelled,
                        );
                        cancellation_token.cancel();
                        if let Some(owner) = self.current_code_mode_turn_owner().await {
                            owner.cancel();
                        }
                        return Err(format!("Code Mode tool `{tool_name}` was cancelled"));
                    }
                    Err(ToolLoop::FollowupMessage(message)) => return Err(message),
                    Err(ToolLoop::NonExistingTool) => {
                        return Err(format!("tool `{tool_name}` is not available"));
                    }
                    Err(ToolLoop::ToolParsingError) => {
                        return Err(format!("tool `{tool_name}` rejected its arguments"));
                    }
                    Err(ToolLoop::Continue) => {
                        return Err(format!("tool `{tool_name}` was not executed"));
                    }
                }
            }
        };

        if self.hook_stop_identity().as_ref() != Some(&identity)
            || self.current_hook_stop().is_some()
            || self.current_code_mode_nested_abort().is_some()
        {
            self.send_update(
                acp::SessionUpdate::ToolCallUpdate(acp::ToolCallUpdate::new(
                    prepared.tool_call_id.clone(),
                    acp::ToolCallUpdateFields::new()
                        .status(Some(acp::ToolCallStatus::Failed))
                        .content(Some(vec![acp::ToolCallContent::from(
                            "Tool execution stopped with its turn".to_string(),
                        )])),
                )),
                None,
            )
            .await;
            cancellation_token.cancel();
            return Err("Code Mode tool execution stopped with its turn".to_string());
        }

        // Bind observations to the real task before dispatch yields: an
        // interjection during execution must not reattribute an older tool
        // result to a newer user request.
        let nested_experience_context = if !self.startup_hints.is_subagent
            && self
                .memory
                .storage()
                .is_some_and(|storage| !storage.is_ephemeral())
        {
            let conversation = self.chat_state_handle.get_conversation().await;
            Some((
                crate::session::memory::experience_ledger::latest_task_fingerprint(&conversation),
                self.current_turn_number.get(),
                conversation.len(),
            ))
        } else {
            None
        };
        let nested_experience_tool_identity = nested_experience_context.as_ref().and_then(|_| {
            self.agent
                .borrow()
                .tool_bridge()
                .toolset()
                .get_tool_metadata(&prepared.tool_name)
                .map(|metadata| (metadata.kind(), metadata.tool_namespace()))
        });

        // Start lifecycle tracking only after preflight succeeds. Permission,
        // hook, parsing, and availability failures are already represented by
        // `prepare_tool_call`; opening an execution lifecycle before that point
        // would leave the tracker dangling on every early return above.
        self.emit_event(crate::session::events::Event::ToolStarted {
            tool_name: prepared.tool_name.clone(),
        });
        self.observability_bridge
            .emit(
                xai_tool_protocol::session_event::SessionEvent::ToolCallStarted {
                    tool_call_id: prepared.call_id.clone(),
                    tool_name: prepared.tool_name.clone(),
                    turn_number: self.current_turn_number.get(),
                },
            )
            .await;
        self.signals_handle().record_tool_call(&prepared.tool_name);
        let interruptible = is_interruptible_wait_tool(&prepared.tool_name, &prepared.parsed_args);
        if interruptible {
            apply_interrupted_wait_filter(
                &self.tool_context.blocking_wait_depth,
                &mut prepared.parsed_args,
            );
        }
        let wait_guard = interruptible
            .then(|| BlockingWaitGuard::enter(self.tool_context.blocking_wait_depth.clone()));
        let tool_started_at = std::time::Instant::now();
        let sandbox_transport: Arc<dyn xai_grok_workspace::permission::PermissionHookTransport> =
            Arc::new(
                crate::session::sandbox_permission::AcpSandboxPermissionTransport {
                    gateway: self.notifications.gateway.clone(),
                    session_id: self.session_info.id.clone(),
                    pending: self.pending_interactions.clone(),
                },
            );
        let path_toolset = self.agent.borrow().tool_bridge().toolset();
        let is_task = path_toolset.tool_kind_map().get(&prepared.tool_name)
            == Some(&xai_grok_tools::types::tool::ToolKind::Task);
        let lock_path =
            lock_path_for_prepared(&prepared, self.tool_context.cwd.as_path(), &path_toolset);
        let dispatch = || async {
            let _guard = self
                .tool_context
                .file_dispatch_locks
                .lock(lock_path.clone(), prepared.is_read_only, prepared.is_edit)
                .await;
            if self.hook_stop_identity().as_ref() != Some(&identity)
                || self.current_hook_stop().is_some()
                || self.current_code_mode_nested_abort().is_some()
            {
                cancellation_token.cancel();
                return Err(xai_tool_runtime::ToolError::new(
                    xai_tool_runtime::ToolErrorKind::Cancelled,
                    "Code Mode tool execution stopped with its turn".to_string(),
                ));
            }
            if !plan_dispatch_allowed(&self.plan_mode.lock(), &prepared, is_task) {
                return Err(xai_tool_runtime::ToolError::custom(
                    "plan_mode_changed",
                    "Tool was not executed because plan mode became active; only the plan file may be edited".to_owned(),
                ));
            }
            self.events
                .tool_started(prepared.tool_name.clone(), prepared.call_id.clone(), 0);
            dispatch_code_mode_nested_tool_streaming(
                &self.workspace_ops,
                &prepared,
                self.session_info.id.0.as_ref(),
                &cancellation_token,
                &progress,
                Some(sandbox_transport.clone()),
                Some(delivery_scope.clone()),
                |update| self.send_update(acp::SessionUpdate::ToolCallUpdate(update), None),
            )
            .await
        };
        let verification_window = self
            .verification_window(std::slice::from_ref(&prepared))
            .await;
        let (result, was_cancelled, wait_aborted) = tokio::select! {
            biased;
            _ = cancellation_token.cancelled() => {
                (
                    Err(xai_tool_runtime::ToolError::new(
                        xai_tool_runtime::ToolErrorKind::Cancelled,
                        format!("Code Mode tool `{tool_name}` was cancelled"),
                    )),
                    true,
                    false,
                )
            }
            result = call_with_auth_retry(
                self.auth_manager.as_ref(),
                self.tool_auth_refresh_route(&prepared.tool_name),
                None,
                &prepared.tool_name,
                dispatch,
            ) => (result, false, false),
            cause = wait_for_wait_interrupt(
                &self.pending_interjections,
                &self.tool_context.parent_interject
            ), if interruptible => {
                if cause == WaitInterruptCause::ParentInterject {
                    self.tool_context.parent_interject.set_pending(false);
                }
                (Ok(interrupted_wait_tool_result(&prepared.parsed_args, cause)), false, true)
            }
        };
        if let Some(guard) = wait_guard.as_ref() {
            let finished = if wait_aborted {
                Vec::new()
            } else {
                result.as_ref().map(finished_wait_ids).unwrap_or_default()
            };
            record_interruptible_wait_outcome(
                &self.tool_context.blocking_wait_depth,
                guard.generation(),
                wait_task_ids_from_args(&prepared.parsed_args),
                wait_aborted,
                &finished,
            );
        }
        drop(wait_guard);

        let duration_ms = tool_started_at.elapsed().as_millis() as u64;
        self.observe_tool(&verification_window, &prepared, result.as_ref().ok());
        if let Ok(tool_result) = &result {
            crate::session::telemetry::record_completed_tool_output(
                &tool_result.output,
                duration_ms,
                self.telemetry_enabled
                    && self
                        .feedback_manager
                        .provider_boundary()
                        .allows_xai_export(),
            );
        }
        let response = match result {
            Ok(tool_result) => {
                async {
                    // Match the batch tool path: harvest tool-layer images before
                    // Code Mode / PostToolUse serialize and bridge success handling.
                    let effective_tool_name = tool_result
                        .effective_tool_name
                        .clone()
                        .or_else(|| prepared.dispatch_target_name.clone())
                        .unwrap_or_else(|| prepared.tool_name.clone());
                    let drained = DrainedToolSuccess::new(tool_result);
                    let trusted_nested_evidence = nested_experience_context
                        .as_ref()
                        .zip(nested_experience_tool_identity)
                        .filter(|(_, (kind, namespace))| {
                            crate::session::memory::experience_ledger::is_trusted_registered_tool(
                                &prepared.tool_name,
                                &effective_tool_name,
                                *kind,
                                *namespace,
                            )
                        })
                        .and_then(
                            |((task_fingerprint, turn_number, conversation_position), _)| {
                                crate::session::memory::experience_ledger::evidence_from_output(
                                    &prepared.call_id,
                                    &effective_tool_name,
                                    &prepared.parsed_args,
                                    drained.output(),
                                    task_fingerprint.clone(),
                                    *turn_number,
                                    *conversation_position,
                                )
                            },
                        );
                    // Reject failed apply_patch into JS *after* the ACP card is
                    // emitted. The TUI already shows ApplicationError; without
                    // this reject, Code Mode resolves `{}` and the model treats
                    // a failed edit as a successful no-op.
                    let code_mode_rejection = drained.output().code_mode_rejection();
                    let structured = drained.output().code_mode_result().map_err(|error| {
                        format!("failed to encode `{tool_name}` output: {error}")
                    })?;
                    let (mut delivery, scrollback, failure_contexts) =
                        if is_mcp_error_result(drained.output()) {
                            let contexts = self
                                .dispatch_tool_failure(
                                    &prepared,
                                    drained.output().to_prompt_format(),
                                    duration_ms,
                                )
                                .await;
                            (None, None, contexts)
                        } else {
                            let (delivery, scrollback) = self
                                .dispatch_post_tool_use_hook(
                                    &prepared,
                                    drained.output(),
                                    Some(duration_ms),
                                )
                                .await;
                            if let Some(stop) = delivery.force_stop.clone() {
                                self.record_hook_stop_for(&identity, stop);
                                cancellation_token.cancel();
                            }
                            (Some(delivery), scrollback, Vec::new())
                        };
                    let model_output_override = delivery
                        .as_mut()
                        .and_then(|delivery| delivery.model_output.take());
                    let structured = model_output_override
                        .as_ref()
                        .map(|text| serde_json::Value::String(text.clone()))
                        .unwrap_or(structured);
                    let bridge_result = self
                        .handle_bridge_tool_success(BridgeToolSuccess {
                            tool_call_id: &prepared.tool_call_id,
                            call_id: &prepared.call_id,
                            requested_tool_name: &prepared.tool_name,
                            effective_tool_name: &effective_tool_name,
                            drained,
                            concatenated_json_count: prepared.concatenated_json_count,
                            coercion_note: prepared.coercion_note.as_deref(),
                            model_id: prepared.model_id.as_deref().unwrap_or(""),
                            tool_parsed_args: prepared.authored_arguments(),
                            model_output_override,
                        })
                        .await;
                    if let Some(scrollback) = scrollback {
                        self.emit_post_tool_use_scrollback(scrollback).await;
                    }
                    if !cancellation_token.is_cancelled()
                        && self.hook_stop_identity().as_ref() == Some(&identity)
                    {
                        self.code_mode_hook_followups.borrow_mut().extend(
                            self.tool_hook_followups(&prepared, delivery, failure_contexts),
                        );
                    }
                    bridge_result.map_err(|error| error.to_string())?;
                    if let Some(evidence) = trusted_nested_evidence
                        && self.memory.uses_legacy_pipeline()
                        && self
                            .memory
                            .storage()
                            .is_some_and(|storage| !storage.is_ephemeral())
                    {
                        crate::session::memory::experience_ledger::record(
                            self.memory.experience_run_id(),
                            evidence,
                        );
                    }
                    if let Some(message) = code_mode_rejection {
                        return Err(message);
                    }
                    Ok(structured)
                }
                .await
            }
            Err(error) => {
                let message = error.to_string();
                let anyhow_error = anyhow::anyhow!(message.clone());
                self.handle_tool_error(
                    &prepared.tool_call_id,
                    &prepared.call_id,
                    &prepared.tool_name,
                    prepared.dispatch_target_name.as_deref(),
                    &anyhow_error,
                    prepared.model_id.as_deref().unwrap_or(""),
                    prepared.coercion_note.as_deref(),
                )
                .await;
                let failure_contexts = self
                    .dispatch_tool_failure(&prepared, message.clone(), duration_ms)
                    .await;
                if !cancellation_token.is_cancelled()
                    && self.hook_stop_identity().as_ref() == Some(&identity)
                {
                    self.code_mode_hook_followups
                        .borrow_mut()
                        .extend(self.tool_hook_followups(&prepared, None, failure_contexts));
                }
                Err(message)
            }
        };

        let outcome = if response.is_ok() {
            crate::session::events::ToolOutcome::Success
        } else if was_cancelled {
            crate::session::events::ToolOutcome::Cancelled
        } else {
            crate::session::events::ToolOutcome::Error
        };
        // Ensure every nested tool increments `turn_tool_count` (even when
        // concurrent `Promise.all` nested tools overlap) and clear
        // `active_tool` BEFORE emitting `ToolCompleted` and awaiting
        // `observability_bridge`, so a subsequent cancel never emits a
        // duplicate `ToolCompleted(Cancelled)` (INV-STOR-12).
        if !self.events.has_active_tool() {
            self.events.tool_started(
                prepared.tool_name.clone(),
                prepared.call_id.clone(),
                duration_ms,
            );
        }
        self.events.tool_finished();
        self.signals_handle().record_tool_duration(
            &prepared.tool_name,
            &prepared.call_id,
            duration_ms,
        );
        self.emit_event(crate::session::events::Event::ToolCompleted {
            tool_name: prepared.tool_name.clone(),
            duration_ms,
            outcome,
            tool_call_id: prepared.call_id.clone(),
            source: crate::session::events::ToolCompletedSource::Shell,
            rewriting_hook: prepared.rewriting_hook.clone(),
        });
        self.observability_bridge
            .emit(
                xai_tool_protocol::session_event::SessionEvent::ToolCallCompleted {
                    tool_call_id: prepared.call_id.clone(),
                    tool_name: prepared.tool_name.clone(),
                    duration_ms,
                    outcome: map_tool_outcome(outcome),
                },
            )
            .await;
        response
    }

    /// Phase 1: pre-flight (MCP, args, hooks, permission, ExitPlanMode).
    fn tool_hook_followups(
        &self,
        prepared: &PreparedToolCall,
        delivery: Option<PostToolUseDelivery>,
        failure_contexts: Vec<xai_grok_hooks::dispatcher::AdditionalContext>,
    ) -> Vec<ConversationItem> {
        let mut followups = Vec::new();
        for context in &prepared.additional_context {
            followups.push(self.wrap_hook_note(
                xai_grok_hooks::event::HookEventName::PreToolUse,
                HookNoteKind::Context,
                &context.hook_name,
                &context.text,
            ));
        }
        if let Some(delivery) = delivery {
            for context in delivery.additional_context {
                followups.push(self.wrap_hook_note(
                    xai_grok_hooks::event::HookEventName::PostToolUse,
                    HookNoteKind::Context,
                    &context.hook_name,
                    &context.text,
                ));
            }
            for block in delivery.blocks {
                followups.push(self.wrap_hook_note(
                    xai_grok_hooks::event::HookEventName::PostToolUse,
                    HookNoteKind::Feedback,
                    &block.hook_name,
                    &block.reason,
                ));
            }
        }
        for context in failure_contexts {
            followups.push(self.wrap_hook_note(
                xai_grok_hooks::event::HookEventName::PostToolUseFailure,
                HookNoteKind::Context,
                &context.hook_name,
                &context.text,
            ));
        }
        followups
    }
    async fn apply_pre_tool_use_gate(
        &self,
        call: &crate::sampling::types::ToolCallResponse,
        tool_call_id: &acp::ToolCallId,
        resolved_tool_name: &str,
        dispatch_target_name: &Option<String>,
        raw_input: &serde_json::Value,
        mcp_preparation: &mcp_file_input::McpFilePreparation,
    ) -> Result<Result<PreToolUseGate, ToolLoop>, acp::Error> {
        let mut envelope = self.make_pre_tool_use_envelope(resolved_tool_name, &call.id, raw_input);
        let mut gate = PreToolUseGate::default();
        let identity = self.hook_stop_identity();
        let hook_registry_snapshot = self.hook_registry.borrow().clone();
        if let Some(registry) = hook_registry_snapshot {
            let ctx = self.hook_run_ctx();
            let pre_result =
                xai_grok_hooks::dispatcher::dispatch_pre_tool_use(&registry, &envelope, &ctx).await;
            if let (Some(identity), Some(stop)) =
                (identity.as_ref(), pre_result.force_stop.as_ref())
            {
                self.record_hook_stop_for(identity, stop.clone());
            }
            self.send_hook_execution(
                "pre_tool_use",
                Some(resolved_tool_name),
                None,
                &pre_result.results,
            )
            .await;
            self.emit_hook_executed_telemetry(
                "pre_tool_use",
                Some(resolved_tool_name),
                &pre_result.results,
            )
            .await;
            if let Some(stop) = pre_result.force_stop {
                return Ok(Err(self
                    .stop_tool_by_hook(&call.id, tool_call_id, resolved_tool_name, stop)
                    .await?));
            }
            match pre_result.decision {
                HookDecision::Deny { reason, hook_name } => {
                    return Ok(Err(self
                        .deny_tool(
                            &call.id,
                            tool_call_id,
                            resolved_tool_name,
                            hook_name,
                            reason,
                        )
                        .await?));
                }
                HookDecision::Ask { reason, hook_name } => {
                    gate.hook_ask = Some(HookAsk { hook_name, reason });
                }
                HookDecision::Defer { hook_name } => {
                    tracing::warn!(
                        %hook_name,
                        tool = %resolved_tool_name,
                        "PreToolUse hook returned 'defer'; continuing through the normal permission flow"
                    );
                }
                HookDecision::Allow => {}
            }
            gate.additional_context = pre_result.additional_context;
            if let Some(rewrite) = pre_result.updated_input {
                let validated = match self
                    .validate_hook_rewrite(
                        call,
                        tool_call_id,
                        resolved_tool_name,
                        dispatch_target_name,
                        rewrite,
                        mcp_preparation,
                    )
                    .await?
                {
                    Ok(validated) => validated,
                    Err(blocked) => return Ok(Err(blocked)),
                };
                envelope = self.make_pre_tool_use_envelope(
                    resolved_tool_name,
                    &call.id,
                    &validated.updated_json,
                );
                gate.rewrite = Some(GateRewrite {
                    tool_input: validated.rewritten,
                    raw_arguments: validated.updated_json.to_string(),
                    raw_input: validated.updated_json,
                    hook_name: validated.hook_name,
                });
            }
        }
        if let Some(denied) = self
            .run_pre_tool_use_client_hook(call, tool_call_id, &envelope)
            .await?
        {
            return Ok(Err(denied));
        }
        Ok(Ok(gate))
    }
    async fn validate_hook_rewrite(
        &self,
        call: &crate::sampling::types::ToolCallResponse,
        tool_call_id: &acp::ToolCallId,
        resolved_tool_name: &str,
        dispatch_target_name: &Option<String>,
        rewrite: xai_grok_hooks::dispatcher::InputRewrite,
        mcp_preparation: &mcp_file_input::McpFilePreparation,
    ) -> Result<Result<ValidatedRewrite, ToolLoop>, acp::Error> {
        let updated_json = serde_json::Value::Object(rewrite.input);
        let rewritten = match self
            .tool_bridge_handle()
            .try_parse(&call.function.name, updated_json.clone())
            .await
        {
            Ok(input) => input,
            Err(err) => {
                let schema_error = xai_grok_hooks::event::clip_reason(&err.to_string());
                return Ok(Err(self
                    .block_unusable_rewrite(
                        &call.id,
                        tool_call_id,
                        resolved_tool_name,
                        rewrite.hook_name,
                        RewriteProblem::FailsSchema(schema_error),
                    )
                    .await?));
            }
        };
        if rewritten.dispatch_target_name() != *dispatch_target_name
            || matches!(&rewritten, ToolInput::UseTool(input) if input.source_path().is_some())
        {
            return Ok(Err(self
                .block_unusable_rewrite(
                    &call.id,
                    tool_call_id,
                    resolved_tool_name,
                    rewrite.hook_name,
                    RewriteProblem::RetargetsCall,
                )
                .await?));
        }
        if let Err(error) = mcp_preparation.validate_rewrite(&rewritten) {
            return Ok(Err(self
                .block_unusable_rewrite(
                    &call.id,
                    tool_call_id,
                    resolved_tool_name,
                    rewrite.hook_name,
                    RewriteProblem::FailsSchema(error),
                )
                .await?));
        }
        Ok(Ok(ValidatedRewrite {
            rewritten,
            updated_json,
            hook_name: rewrite.hook_name,
        }))
    }
    pub(crate) async fn prepare_tool_call(
        &self,
        call: crate::sampling::types::ToolCallResponse,
        deferred_followups: &mut Vec<ConversationItem>,
        requested_model: Option<&str>,
    ) -> Result<Result<PreparedToolCall, ToolLoop>, acp::Error> {
        let tool_call_id = acp::ToolCallId::new(Arc::from(
            xai_grok_sampling_types::conversation::provider_tool_call_id(&call.id),
        ));
        let model_id = crate::session::telemetry::requested_model_snapshot(requested_model);
        let model_id_str = model_id.as_deref().unwrap_or("");
        let codex_catalog_metadata = self.models_manager.codex_model_metadata(model_id_str);
        tracing::info!(
            "Model requesting tool: name='{}', call_id='{}'",
            call.function.name,
            call.id,
        );
        let wrapper_parse = (self.tool_bridge_handle().tool_kind(&call.function.name)
            == Some(xai_grok_tools::types::tool::ToolKind::UseTool))
        .then(|| {
            self.tool_bridge_handle()
                .toolset()
                .parse_mcp_wrapper_json(&call.function.name, &call.function.arguments)
        });
        {
            let _span = tracing::info_span!("tool.register").entered();
            let early_raw_input =
                serde_json::from_str::<serde_json::Value>(&call.function.arguments).ok();
            let subagent_background =
                xai_grok_tools::is_task_tool_id(&call.function.name).then(|| {
                    early_raw_input
                        .as_ref()
                        .and_then(|v| v.get("run_in_background").or_else(|| v.get("background")))
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(true)
                });
            let mut meta = self.stamp_tool_meta(None, &call.function.name, None);
            if let Some(bg) = subagent_background {
                meta.get_or_insert_with(serde_json::Map::new).insert(
                    "subagentBackground".to_string(),
                    serde_json::Value::Bool(bg),
                );
            }
            self.send_update(
                acp::SessionUpdate::ToolCall(
                    acp::ToolCall::new(tool_call_id.clone(), call.function.name.clone())
                        .kind(acp::ToolKind::Other)
                        .status(acp::ToolCallStatus::Pending)
                        .raw_input(early_raw_input)
                        .meta(meta),
                ),
                None,
            )
            .await;
        }
        let mcp_parts = parse_mcp_tool_name(&call.function.name);
        if matches!(
            call.function.name.as_str(),
            "send_message" | "followup_task"
        ) && xai_grok_sampling_types::conversation::decode_codex_function_call_id(&call.id)
            .is_some()
        {
            let enabled = {
                let sampling = self.rebuild_spec.active_sampling_config.read();
                sampling.provider == xai_grok_sampling_types::ModelProvider::Codex
                    && sampling.api_backend == xai_grok_sampling_types::ApiBackend::Responses
                    && self
                        .models_manager
                        .model_supports_codex_multi_agent_v2(&sampling.model)
            };
            if !enabled {
                let error =
                    anyhow::anyhow!("Native agent messages are no longer enabled on this route");
                deferred_followups.extend(
                    self.handle_tool_error(
                        &tool_call_id,
                        &call.id,
                        &call.function.name,
                        None,
                        &error,
                        &model_id_str,
                        None,
                    )
                    .await,
                );
                return Ok(Err(ToolLoop::NonExistingTool));
            }
        }
        if matches!(
            call.function.name.as_str(),
            "send_user_message_async" | "spawn_agent" | "interrupt_agent"
        ) {
            let provider = self.rebuild_spec.active_sampling_config.read().provider;
            if !self.local_tool_allowed_for_provider(&call.function.name, provider) {
                let error = anyhow::anyhow!(
                    "This metadata-gated tool is not enabled for the current model or session"
                );
                let followups = self
                    .handle_tool_error(
                        &tool_call_id,
                        &call.id,
                        &call.function.name,
                        None,
                        &error,
                        &model_id_str,
                        None,
                    )
                    .await;
                deferred_followups.extend(followups);
                return Ok(Err(ToolLoop::NonExistingTool));
            }
        }
        let is_mcp_tool = mcp_parts.is_some();
        if is_mcp_tool && !self.mcp_state.lock().await.is_initialized() {
            match self.mcp_strategy.get() {
                McpInitStrategy::Blocking => {
                    let _span = tracing::info_span!("tool.wait_mcp_init").entered();
                    self.wait_for_mcp_initialized().await;
                }
                McpInitStrategy::Progressive => {
                    let err = anyhow::anyhow!(
                        "Tool not available. Use search_tool to find available tools."
                    );
                    let followups = self
                        .handle_tool_error(
                            &tool_call_id,
                            &call.id,
                            &call.function.name,
                            None,
                            &err,
                            &model_id_str,
                            None,
                        )
                        .await;
                    deferred_followups.extend(followups);
                    return Ok(Err(ToolLoop::NonExistingTool));
                }
            }
        }
        if wrapper_parse.is_none()
            && let Some((mcp_server, _)) = parse_mcp_tool_name(&call.function.name)
            && !mcp_server_dispatchable(&self.mcp_state, &mcp_server).await
        {
            let err =
                anyhow::anyhow!("Tool not available. Use search_tool to find available tools.");
            let followups = self
                .handle_tool_error(
                    &tool_call_id,
                    &call.id,
                    &call.function.name,
                    None,
                    &err,
                    model_id_str,
                    None,
                )
                .await;
            deferred_followups.extend(followups);
            return Ok(Err(ToolLoop::NonExistingTool));
        }
        // Capture before `try_parse`, which may consult an asynchronously
        // refreshed tool catalog. Wrapper targets are bound once known below.
        let mut mcp_binding = if wrapper_parse.is_none() {
            match self.capture_prepared_mcp_binding(&call.function.name).await {
                Ok(binding) => binding,
                Err(()) => {
                    self.handle_tool_not_executed(
                        &call.id,
                        &tool_call_id,
                        "MCP tool is unavailable or its catalog changed; discover it and retry"
                            .to_owned(),
                    )
                    .await?;
                    return Ok(Err(ToolLoop::NonExistingTool));
                }
            }
        } else {
            None
        };
        let args_str = crate::session::helpers::tool_input_parsing::normalize_empty_arguments(
            &call.function.arguments,
        );
        let parse_result = serde_json::from_str::<serde_json::Value>(args_str);
        let mut concatenated_json_count: usize = 0;
        let mut raw_input = match &parse_result {
            Ok(value) => value.clone(),
            Err(e) => {
                if let Some(objects) = crate::session::helpers::tool_input_parsing::try_extract_concatenated_json_objects(
                    &call.function.arguments,
                ) {
                    let total_count = objects.len();
                    if objects.is_empty() {
                        json!({ "raw": call.function.arguments.clone() })
                    } else {
                        let best_match = objects[0].clone();
                        let mut selected_index = 0;
                        let mut matched_tool = false;
                        let bridge = self.agent.borrow().tool_bridge().clone();
                        for (idx, obj) in objects.iter().enumerate() {
                            if bridge
                                .try_parse(&call.function.name, obj.clone())
                                .await
                                .is_ok()
                            {
                                selected_index = idx;
                                matched_tool = true;
                                break;
                            }
                        }
                        tracing::warn!(
                            tool_name = %call.function.name,
                            call_id = %call.id,
                            total_objects = total_count,
                            selected_index,
                            matched_named_tool = matched_tool,
                            "Detected concatenated JSON in tool arguments — \
                            extracting best matching object (index {selected_index}/{total_count}). \
                            The model should use separate tool calls instead of \
                            concatenating JSON objects."
                        );
                        concatenated_json_count = total_count;
                        best_match
                    }
                } else {
                    tracing::warn!(
                        "Failed to parse arguments as JSON ({}), wrapping in 'raw' field",
                        e
                    );
                    json!({ "raw": call.function.arguments.clone() })
                }
            }
        };
        let bridge = self.tool_bridge_handle();
        let parsed = match wrapper_parse {
            Some(Err(_)) if concatenated_json_count >= 2 => {
                mcp_file_input::recover_concatenated_inline(
                    &bridge.toolset(),
                    &call.function.name,
                    args_str,
                )
                .map(ToolInput::UseTool)
            }
            Some(parsed) => parsed.map(ToolInput::UseTool),
            None => {
                bridge
                    .try_parse(&call.function.name, raw_input.clone())
                    .await
            }
        };
        let mut tool_input = match parsed {
            Ok(input) => input,
            Err(err) => {
                self.handle_tool_parse_error(
                    &tool_call_id,
                    &call.id,
                    &call.function.name,
                    err,
                    &call.function.arguments,
                    model_id_str,
                )
                .await?;
                return Ok(Err(ToolLoop::ToolParsingError));
            }
        };
        if let ToolInput::UseTool(input) = &tool_input
            && let Some(target) = input.target_name()
        {
            mcp_binding = match self.capture_prepared_mcp_binding(target).await {
                Ok(binding) => binding,
                Err(()) => {
                    self.handle_tool_not_executed(
                        &call.id,
                        &tool_call_id,
                        "MCP tool is unavailable or its catalog changed; discover it and retry"
                            .to_owned(),
                    )
                    .await?;
                    return Ok(Err(ToolLoop::NonExistingTool));
                }
            };
        }
        let mut mcp_preparation = mcp_file_input::McpFilePreparation::Ordinary;
        if let ToolInput::UseTool(input) = &tool_input
            && input.source_path().is_some()
        {
            let (effective, arguments, source, file_binding) = match self
                .resolve_mcp_file(
                    &call,
                    &tool_call_id,
                    input,
                    model_id_str,
                    mcp_binding.clone(),
                )
                .await?
            {
                Ok(loaded) => loaded,
                Err(blocked) => return Ok(Err(blocked)),
            };
            tool_input = effective;
            mcp_binding = file_binding;
            mcp_preparation = mcp_file_input::McpFilePreparation::Resolved {
                source,
                authored: std::mem::replace(&mut raw_input, arguments),
                authored_json: call.function.arguments.clone(),
            };
        }
        let dispatch_target_name = tool_input.dispatch_target_name();
        let resolved_tool_name = dispatch_target_name
            .clone()
            .unwrap_or_else(|| call.function.name.clone());
        let mut raw_arguments = call.function.arguments.clone();
        let access_kind = AccessKind::from(&tool_input);
        let plan_gate = plan_mode_edit_gate(
            &self.plan_mode.lock(),
            &tool_input,
            &access_kind,
            self.tool_context.cwd.as_path(),
        );
        if plan_gate != PlanEditGate::Allow {
            tracing::info_span!(
                "tool.decision",
                tool_name = %call.function.name,
                tool_use_id = %call.id,
                decision = "deny",
                source = "plan_mode",
                wait_ms = 0_i64,
            )
            .in_scope(|| {});
            let msg = self.plan_mode_edit_rejected_message().await;
            self.handle_tool_not_executed(&call.id, &tool_call_id, msg)
                .await?;
            return Ok(Err(ToolLoop::Continue));
        }
        let mut rewriting_hook: Option<String> = None;
        let mut hook_ask: Option<HookAsk> = None;
        let mut hook_additional_context = Vec::new();
        let has_pre_tool_use_hooks =
            self.may_have_hooks_for(xai_grok_hooks::event::HookEventName::PreToolUse);
        if has_pre_tool_use_hooks {
            let gate = match self
                .apply_pre_tool_use_gate(
                    &call,
                    &tool_call_id,
                    &resolved_tool_name,
                    &dispatch_target_name,
                    &raw_input,
                    &mcp_preparation,
                )
                .await?
            {
                Ok(gate) => gate,
                Err(blocked) => return Ok(Err(blocked)),
            };
            hook_ask = gate.hook_ask;
            hook_additional_context = gate.additional_context;
            if let Some(rewrite) = gate.rewrite {
                tool_input = rewrite.tool_input;
                raw_arguments = rewrite.raw_arguments;
                raw_input = rewrite.raw_input;
                concatenated_json_count = 0;
                rewriting_hook = Some(rewrite.hook_name);
            }
        }
        let input_before_coercion = has_pre_tool_use_hooks.then(|| raw_input.clone());
        let reminder_tag = self.reminder_wrapper_tag();
        let mut coercion_note = mcp_argument_coercion::target_name(
            &call.function.name,
            &tool_input,
        )
        .and_then(|qualified_name| {
            let schema = {
                let snapshot = self.tool_metadata_snapshot.lock().unwrap();
                mcp_argument_coercion::input_schema_for(&snapshot.tools, &qualified_name).cloned()
            }?;
            let toolset = bridge.toolset();
            mcp_argument_coercion::apply_mcp_argument_coercion(
                mcp_argument_coercion::CoercionRequest {
                    schema: &schema,
                    wire_name: &call.function.name,
                    qualified_name: &qualified_name,
                    tool_input: &mut tool_input,
                    raw_input: &mut raw_input,
                    toolset: toolset.as_ref(),
                    reminder_tag,
                },
            )
        });
        if input_before_coercion.is_some_and(|before| before != raw_input) {
            let gate = match self
                .apply_pre_tool_use_gate(
                    &call,
                    &tool_call_id,
                    &resolved_tool_name,
                    &dispatch_target_name,
                    &raw_input,
                    &mcp_preparation,
                )
                .await?
            {
                Ok(gate) => gate,
                Err(blocked) => return Ok(Err(blocked)),
            };
            hook_ask = gate.hook_ask;
            hook_additional_context = gate.additional_context;
            if let Some(rewrite) = gate.rewrite {
                let sent_coerced_value = rewrite.raw_input == raw_input;
                tool_input = rewrite.tool_input;
                raw_arguments = rewrite.raw_arguments;
                raw_input = rewrite.raw_input;
                concatenated_json_count = 0;
                rewriting_hook = Some(rewrite.hook_name);
                if !sent_coerced_value {
                    coercion_note = None;
                }
            }
        }
        let access_kind = AccessKind::from(&tool_input);
        let (plan_gate, guarded_plan_path) = {
            let tracker = self.plan_mode.lock();
            let gate = plan_mode_edit_gate(
                &tracker,
                &tool_input,
                &access_kind,
                self.tool_context.cwd.as_path(),
            );
            let target = (tracker.is_active()
                && matches!(access_kind, AccessKind::Edit(_))
                && !matches!(tool_input, ToolInput::Task(_)))
            .then(|| {
                (
                    tracker.plan_file_path().to_path_buf(),
                    tracker.plan_file_root(),
                )
            });
            (gate, target)
        };
        if plan_gate != PlanEditGate::Allow {
            tracing::info_span!(
                "tool.decision",
                tool_name = %call.function.name,
                tool_use_id = %call.id,
                decision = "deny",
                source = "plan_mode",
                wait_ms = 0_i64,
            )
            .in_scope(|| {});
            let msg = self.plan_mode_edit_rejected_message().await;
            self.handle_tool_not_executed(&call.id, &tool_call_id, msg)
                .await?;
            return Ok(Err(ToolLoop::Continue));
        }
        let plan_file = if let Some((path, trusted_root)) = guarded_plan_path {
            let backend = match &self.workspace_ops {
                xai_grok_workspace::WorkspaceOps::Local { handle } => {
                    if let Some(session) = handle.session(&self.session_id_string()) {
                        let toolset = session.toolset();
                        let resources = toolset.resources.lock().await;
                        resources
                            .get::<xai_grok_tools::types::resources::FileSystem>()
                            .map(|fs| fs.0.clone())
                    } else {
                        None
                    }
                }
                xai_grok_workspace::WorkspaceOps::Proxy { .. } => None,
            };
            let capability = match (backend, trusted_root) {
                (Some(fs), Some(Ok(root))) => fs
                    .open_plan_file_at(&path, &root)
                    .await
                    .map_err(|error| error.to_string()),
                (Some(_), Some(Err(error))) => Err(error),
                // Isolated trackers in tests use the strict filesystem-root traversal.
                (Some(fs), None) => fs
                    .open_plan_file(&path)
                    .await
                    .map_err(|error| error.to_string()),
                (None, _) => {
                    Err("the active workspace cannot safely write the plan file".to_owned())
                }
            };
            match capability {
                Ok(capability) => Some(capability),
                Err(error) => {
                    self.handle_tool_not_executed(
                        &call.id,
                        &tool_call_id,
                        format!("Cannot safely edit the plan file: {error}"),
                    )
                    .await?;
                    return Ok(Err(ToolLoop::Continue));
                }
            }
        } else {
            None
        };
        let edit_targets = match patch_edit_targets(&tool_input, self.tool_context.cwd.as_path()) {
            Ok(targets) => targets,
            Err(error) => {
                self.handle_tool_not_executed(&call.id, &tool_call_id, error)
                    .await?;
                return Ok(Err(ToolLoop::Continue));
            }
        };
        let tool_call_display = mcp_preparation
            .approval(self, &tool_call_id, &call.function.name, &mut tool_input)
            .await;
        if hook_ask.is_none() {
            hook_ask = self
                .codex_guardian_ask(
                    &model_id_str,
                    &codex_catalog_metadata,
                    &access_kind,
                    &raw_input,
                )
                .await;
        }
        if mcp_preparation.requires_resolved_permission()
            && let Err(error) = &tool_call_display
        {
            self.handle_tool_not_executed(&call.id, &tool_call_id, error.to_string())
                .await?;
            return Ok(Err(ToolLoop::Continue));
        }
        let auto_approve_blocked =
            self.auto_approve_blocked_by_policy(&access_kind, edit_targets.as_deref());
        let plan_file_auto_approve = !auto_approve_blocked
            && plan_edit_auto_approved(
                &self.plan_mode.lock(),
                &tool_input,
                &access_kind,
                self.tool_context.cwd.as_path(),
                hook_ask.is_some(),
            );
        let swarm_parent_auto_approve =
            !auto_approve_blocked && resolved_tool_name == "agent_swarm" && hook_ask.is_none();
        if plan_file_auto_approve || swarm_parent_auto_approve {
            tracing::info_span!(
                "tool.decision",
                tool_name = %call.function.name,
                tool_use_id = %call.id,
                decision = "allow",
                source = "config",
                wait_ms = 0_i64,
            )
            .in_scope(|| {});
        }
        if !plan_file_auto_approve && !swarm_parent_auto_approve {
            let (perm_title, perm_kind, perm_raw_input) = tool_call_display
                .as_ref()
                .map(|(t, k, r)| (Some(t.clone()), Some(*k), Some(r.clone())))
                .unwrap_or((None, None, None));
            let tool_call_update = acp::ToolCallUpdate::new(
                tool_call_id.clone(),
                acp::ToolCallUpdateFields::new()
                    .title(perm_title)
                    .kind(perm_kind)
                    .raw_input(perm_raw_input),
            )
            .meta(self.stamp_tool_meta(None, &call.function.name, Some(&tool_input)));
            let (telemetry_access_kind, _access_detail) = match &access_kind {
                xai_grok_workspace::permission::AccessKind::Read(p) => (
                    xai_grok_telemetry::events::AccessKind::Read,
                    p.clone().unwrap_or_default(),
                ),
                xai_grok_workspace::permission::AccessKind::Edit(p) => {
                    (xai_grok_telemetry::events::AccessKind::Edit, p.clone())
                }
                xai_grok_workspace::permission::AccessKind::Bash(cmd) => {
                    (xai_grok_telemetry::events::AccessKind::Bash, cmd.clone())
                }
                xai_grok_workspace::permission::AccessKind::Grep { path, glob } => (
                    xai_grok_telemetry::events::AccessKind::Grep,
                    path.clone().or_else(|| glob.clone()).unwrap_or_default(),
                ),
                xai_grok_workspace::permission::AccessKind::MCPTool { name, .. } => {
                    (xai_grok_telemetry::events::AccessKind::Mcp, name.clone())
                }
                xai_grok_workspace::permission::AccessKind::WebFetch(u) => {
                    (xai_grok_telemetry::events::AccessKind::Web, u.clone())
                }
                xai_grok_workspace::permission::AccessKind::WebSearch(q) => {
                    (xai_grok_telemetry::events::AccessKind::Web, q.clone())
                }
                xai_grok_workspace::permission::AccessKind::AgentMessage { .. } => (
                    xai_grok_telemetry::events::AccessKind::AgentMessage,
                    String::new(),
                ),
                _ => (xai_grok_telemetry::events::AccessKind::Other, String::new()),
            };
            let subagent_session_id = if self.startup_hints.is_subagent {
                Some(self.session_id_string())
            } else {
                None
            };
            let perm_mode = if self.permissions.is_yolo_mode() {
                xai_grok_telemetry::enums::PermissionMode::AlwaysApprove
            } else if self.permissions.is_auto_mode() {
                xai_grok_telemetry::enums::PermissionMode::Auto
            } else {
                xai_grok_telemetry::enums::PermissionMode::Ask
            };
            xai_grok_telemetry::session_ctx::log_event(
                xai_grok_telemetry::events::PermissionPrompted {
                    tool_name: call.function.name.clone(),
                    access_kind: telemetry_access_kind,
                    permission_mode: perm_mode,
                    subagent_session_id: subagent_session_id.clone(),
                    subagent_type: None,
                },
            );
            let perm_start = self.events.permission_requested(&call.function.name);
            debug_assert!(
                !self.session_info.id.0.is_empty(),
                "permission reverse-request must carry a non-empty sessionId (design §5.4)"
            );
            if self.permissions.is_auto_mode() {
                let conv = self.chat_state_handle.get_conversation().await;
                let turns = super::build_classifier_turns(&conv, super::CLASSIFIER_REFRESH_TURNS);
                if !turns.is_empty() {
                    self.permissions.set_classifier_transcript(turns);
                }
            }
            let path_context = Some(xai_grok_workspace::permission::types::RequestPathContext {
                real_cwd: std::path::PathBuf::from(self.session_info.cwd.as_str()),
                display_cwd: self
                    .display_cwd
                    .get()
                    .map(|cwd| std::path::PathBuf::from(cwd.as_str())),
            });
            let resolution = {
                let _pending_guard =
                    crate::session::pending_interaction::PendingInteractionGuard::new(
                        self.pending_interactions.clone(),
                        self.notifications.gateway.clone(),
                        self.session_info.id.clone(),
                        tool_call_id.to_string(),
                        crate::session::pending_interaction::PendingKind::Permission,
                    );
                self.permissions
                    .request_with_context(PermissionRequest {
                        access: access_kind.clone(),
                        edit_targets,
                        tool_call_update,
                        path_context,
                        session_id: Some(self.session_info.id.0.to_string()),
                        subagent_type: None,
                        subagent_description: None,
                        hook_ask,
                    })
                    .await
            };
            let manager_event = resolution.event;
            let decision = resolution.decision;
            self.events.permission_resolved(
                &call.function.name,
                match &decision {
                    Decision::Allow | Decision::Ask => {
                        xai_grok_session_events::types::PermissionDecision::Allow
                    }
                    Decision::Reject(_) | Decision::PolicyDeny(_) => {
                        xai_grok_session_events::types::PermissionDecision::Deny
                    }
                    Decision::Cancelled => {
                        xai_grok_session_events::types::PermissionDecision::Cancelled
                    }
                    Decision::FollowupMessage(_) => {
                        xai_grok_session_events::types::PermissionDecision::Followup
                    }
                },
                perm_start,
            );
            let shell_wait_ms = perm_start.elapsed().as_millis() as u64;
            let decision_outcome = crate::session::telemetry::permission_outcome(&decision);
            let resolved = crate::session::telemetry::resolved_decision_telemetry(
                manager_event.as_ref(),
                &decision,
                perm_mode,
                shell_wait_ms,
                self.permissions.is_yolo_mode(),
            );
            tracing::info_span!(
                "tool.decision",
                tool_name = %call.function.name,
                tool_use_id = %call.id,
                decision = decision_outcome.as_str(),
                source = resolved.source.as_deref().unwrap_or(""),
                wait_ms = resolved.wait_ms as i64,
            )
            .in_scope(|| {});
            xai_grok_telemetry::session_ctx::log_event(
                crate::session::telemetry::permission_decision_payload(
                    call.function.name.clone(),
                    telemetry_access_kind,
                    &decision,
                    subagent_session_id.clone(),
                    manager_event.as_ref(),
                    resolved,
                ),
            );
            match decision {
                Decision::PolicyDeny(ref reason) | Decision::Reject(ref reason) => {
                    let is_policy_deny = matches!(&decision, Decision::PolicyDeny(_));
                    let message = if is_policy_deny {
                        format!("Tool `{}` was not executed: {reason}", call.function.name)
                    } else {
                        format!("{reason} for tool `{}`", call.function.name)
                    };
                    self.handle_tool_not_executed(&call.id, &tool_call_id, message)
                        .await?;
                    let (tool_input_value, tool_input_truncated) =
                        xai_grok_hooks::event::truncate_payload(raw_input.clone());
                    self.dispatch_hook(
                        xai_grok_hooks::event::HookEventName::PermissionDenied,
                        xai_grok_hooks::event::HookPayload::PermissionDenied {
                            tool_name: resolved_tool_name.clone(),
                            tool_use_id: tool_call_id.to_string(),
                            tool_input: tool_input_value,
                            tool_input_truncated,
                        },
                        None,
                        Some(&resolved_tool_name),
                    )
                    .await;
                    let loop_action = if is_policy_deny {
                        ToolLoop::Continue
                    } else {
                        ToolLoop::PermissionReject {
                            tool_name: call.function.name.clone(),
                            reason: reason.clone(),
                        }
                    };
                    return Ok(Err(loop_action));
                }
                Decision::Cancelled => {
                    let message = format!(
                        "User cancelled the execution for tool `{}`",
                        call.function.name
                    );
                    self.handle_tool_not_executed(&call.id, &tool_call_id, message)
                        .await?;
                    return Ok(Err(ToolLoop::Cancelled));
                }
                Decision::FollowupMessage(followup_message) => {
                    let message = format!(
                        "The user elected to avoid running the {} tool. The tool was not executed. \
                         Please refer to the user's message for next steps.",
                        call.function.name
                    );
                    self.handle_tool_not_executed(&call.id, &tool_call_id, message)
                        .await?;
                    return Ok(Err(ToolLoop::FollowupMessage(followup_message)));
                }
                Decision::Ask if mcp_preparation.requires_resolved_permission() => {
                    self.handle_tool_not_executed(
                        &call.id,
                        &tool_call_id,
                        "MCP permission was not resolved to Allow".to_owned(),
                    )
                    .await?;
                    return Ok(Err(ToolLoop::Continue));
                }
                Decision::Allow | Decision::Ask => {}
            }
        }
        let is_exit_plan_mode = matches!(&tool_input, ToolInput::ExitPlanMode(_));
        let is_file_backed_exit = is_file_backed_exit_plan_input(&tool_input);
        let is_cursor_switch_to_agent = false;
        let is_cursor_create_plan = false;
        let plan_file_path = self.plan_mode.lock().plan_file_path().to_path_buf();
        let plan_read = if is_file_backed_exit || is_cursor_create_plan {
            let inline_cursor_plan: Option<PlanFileRead> = None;
            if let Some(plan) = inline_cursor_plan {
                plan
            } else {
                let io_result = tokio::fs::read_to_string(&plan_file_path).await;
                if let Err(ref e) = io_result
                    && e.kind() != std::io::ErrorKind::NotFound
                {
                    tracing::warn!(
                        path = %plan_file_path.display(),
                        error = %e,
                        "[exit_plan_mode] plan file unreadable; intercepting anyway"
                    );
                }
                classify_plan_file_read(io_result)
            }
        } else {
            PlanFileRead::Absent
        };
        let plan_content = match &plan_read {
            PlanFileRead::Present(s) => Some(s.clone()),
            PlanFileRead::Absent | PlanFileRead::Unreadable => None,
        };
        let wants_plan_approval = should_intercept_exit_plan_approval(
            is_exit_plan_mode,
            is_cursor_switch_to_agent,
            is_cursor_create_plan,
            &plan_read,
        );
        // Child sessions have no approval surface of their own: their
        // exit_plan_mode reverse-request renders on the PARENT agent's view,
        // indistinguishable from the parent presenting its plan. Skip the
        // client round-trip and execute the exit directly (same effect as an
        // approved exit).
        if wants_plan_approval && self.startup_hints.is_subagent {
            tracing::info!(
                tool_call_id = % tool_call_id,
                "[exit_plan_mode] subagent session — executing without client plan approval"
            );
        }
        if wants_plan_approval && !self.startup_hints.is_subagent {
            tracing::info!(
                tool_call_id = %tool_call_id,
                cursor_create_plan = is_cursor_create_plan,
                cursor_switch_to_agent = is_cursor_switch_to_agent,
                has_plan_content = plan_content.is_some(),
                "[exit_plan_mode] intercepted, sending ext_method to client"
            );
            let resp = self
                .request_plan_approval(&tool_call_id, plan_content.clone())
                .await;
            match resp {
                Ok(parsed) => match PlanApprovalOutcome::from_response(&parsed) {
                    PlanApprovalOutcome::Abandoned => {
                        tracing::info!("[exit_plan_mode] user abandoned plan — deactivating");
                        self.leave_plan_mode_to_default();
                        let message = format!(
                            "The user chose to abandon the plan entirely (via the Abandon option in the plan approval dialog). Plan mode has been disabled. Do not call {} again unless the user explicitly asks to re-enter plan mode.",
                            call.function.name
                        );
                        let tool_update = acp::ToolCallUpdate::new(
                            tool_call_id.clone(),
                            acp::ToolCallUpdateFields::new()
                                .status(Some(acp::ToolCallStatus::Completed))
                                .content(Some(vec![acp::ToolCallContent::from(
                                    acp::ContentBlock::Text(acp::TextContent::new(message.clone())),
                                )])),
                        );
                        self.send_update(acp::SessionUpdate::ToolCallUpdate(tool_update), None)
                            .await;
                        let tool_chat = ConversationItem::tool_result(call.id.clone(), message);
                        if records_model_tool_results() {
                            self.chat_state_handle.push_tool_result(tool_chat);
                        }
                        return Ok(Err(ToolLoop::Continue));
                    }
                    PlanApprovalOutcome::Cancelled => {
                        let message = if plan_content.is_some() {
                            revise_plan_message(parsed.feedback.as_deref().unwrap_or(""))
                        } else {
                            "The user does not want to exit plan mode. \
                             Continue planning and ask the user what they would like to do."
                                .to_string()
                        };
                        let tool_update = acp::ToolCallUpdate::new(
                            tool_call_id.clone(),
                            acp::ToolCallUpdateFields::new()
                                .status(Some(acp::ToolCallStatus::Completed))
                                .content(Some(vec![acp::ToolCallContent::from(
                                    acp::ContentBlock::Text(acp::TextContent::new(message.clone())),
                                )])),
                        );
                        self.send_update(acp::SessionUpdate::ToolCallUpdate(tool_update), None)
                            .await;
                        let tool_chat = ConversationItem::tool_result(call.id.clone(), message);
                        if records_model_tool_results() {
                            self.chat_state_handle.push_tool_result(tool_chat);
                        }
                        return Ok(Err(ToolLoop::Continue));
                    }
                    PlanApprovalOutcome::Approved => {
                        tracing::info!("[exit_plan_mode] user approved — executing tool");
                    }
                },
                Err(err) => {
                    if ext_method_no_client(&err) {
                        tracing::debug!(%err, "exit_plan_mode: no client wired; executing tool");
                    } else {
                        tracing::info!(
                            %err,
                            "exit_plan_mode: client disconnected mid-approval; plan mode stays active"
                        );
                        let message = "Plan approval could not be completed because the \
                             client disconnected. Plan mode remains active; the approval \
                             will reappear on reconnect."
                            .to_string();
                        self.handle_tool_not_executed(&call.id, &tool_call_id, message)
                            .await?;
                        return Ok(Err(ToolLoop::Cancelled));
                    }
                }
            }
        } else if is_cursor_switch_to_agent {
            tracing::info!(
                tool_call_id = %tool_call_id,
                "[exit_plan_mode] cursor SwitchMode(agent) with empty plan — skipping intercept"
            );
        }
        let is_read_only = self
            .agent
            .borrow()
            .tool_bridge()
            .tool_kind(&call.function.name)
            .map(|k| {
                use xai_grok_tools::types::tool::ToolKind;
                matches!(
                    k,
                    ToolKind::Read
                        | ToolKind::Search
                        | ToolKind::Lsp
                        | ToolKind::ListDir
                        | ToolKind::List
                        | ToolKind::MemorySearch
                        | ToolKind::MemoryGet
                        | ToolKind::WebSearch
                        | ToolKind::WebFetch
                        | ToolKind::EnterPlan
                        | ToolKind::ExitPlan
                        | ToolKind::AskUser
                )
            })
            .unwrap_or(false);
        let arguments = match mcp_preparation.finish(raw_input, raw_arguments).await {
            Ok(arguments) => arguments,
            Err(error) => {
                self.handle_tool_not_executed(&call.id, &tool_call_id, error)
                    .await?;
                return Ok(Err(ToolLoop::Continue));
            }
        };
        let (tool_id, tool_version) = {
            let toolset = self.agent.borrow().tool_bridge().toolset();
            crate::session::telemetry::tool_identity(&toolset, &call.function.name)
        };
        let invocation_id = xai_grok_telemetry::events::InvocationId::generate();
        let prepared = PreparedToolCall {
            mcp_binding,
            mcp_request_meta: codex_catalog_policy::confirmation_metadata(
                &codex_catalog_metadata,
                &access_kind,
            ),
            call_id: call.id.clone(),
            tool_call_id,
            tool_name: call.function.name.clone(),
            raw_arguments: arguments.authored_json,
            mcp_file: arguments.file,
            parsed_args: arguments.authored,
            model_id,
            invocation_id: invocation_id.as_str().to_owned(),
            tool_id,
            tool_version,
            concatenated_json_count,
            coercion_note,
            dispatch_target_name,
            is_read_only,
            is_edit: matches!(access_kind, AccessKind::Edit(_)),
            plan_file,
            rewriting_hook,
            additional_context: hook_additional_context,
        };
        Ok(Ok(prepared))
    }
    /// Issue the `x.ai/exit_plan_mode` reverse-request and await the user's
    /// decision. Shared by the mid-turn intercept and the resume
    /// re-park. Marks `awaiting_plan_approval` while the request is
    /// outstanding and clears it on every exit path via [`AwaitingApprovalGuard`].
    pub(super) async fn request_plan_approval(
        &self,
        tool_call_id: &acp::ToolCallId,
        plan_content: Option<String>,
    ) -> Result<
        xai_grok_tools::implementations::grok_build::exit_plan_mode::ExitPlanModeExtResponse,
        acp::Error,
    > {
        use agent_client_protocol::Client as _;
        use xai_grok_tools::implementations::grok_build::exit_plan_mode::{
            ExitPlanModeExtRequest, ExitPlanModeExtResponse,
        };
        let ext_req = ExitPlanModeExtRequest {
            session_id: self.session_id_string(),
            tool_call_id: tool_call_id.to_string(),
            plan_content,
        };
        debug_assert!(
            !ext_req.session_id.is_empty(),
            "exit_plan_mode reverse-request must carry a non-empty sessionId (design §5.4)"
        );
        let ext_request = acp::ExtRequest::new(
            "x.ai/exit_plan_mode",
            serde_json::value::to_raw_value(&ext_req)
                .expect("ExitPlanModeExtRequest serialization should not fail")
                .into(),
        );
        self.dispatch_permission_prompt_notification("Plan approval requested")
            .await;
        self.plan_mode.lock().set_awaiting_plan_approval(true);
        self.persist_plan_mode_state();
        let clear_awaiting = AwaitingApprovalGuard(self);
        let resp = {
            let _pending_guard = crate::session::pending_interaction::PendingInteractionGuard::new(
                self.pending_interactions.clone(),
                self.notifications.gateway.clone(),
                self.session_info.id.clone(),
                tool_call_id.to_string(),
                crate::session::pending_interaction::PendingKind::PlanApproval,
            );
            self.notifications.gateway.ext_method(ext_request).await
        };
        let raw = match resp {
            Ok(raw) => raw,
            Err(err) => {
                clear_awaiting.disarm();
                return Err(err);
            }
        };
        Ok(
            serde_json::from_str::<ExitPlanModeExtResponse>(raw.0.get()).unwrap_or_else(|_| {
                ExitPlanModeExtResponse {
                    outcome: "cancelled".into(),
                    feedback: None,
                }
            }),
        )
    }
    /// Leave plan mode (approved/abandoned) and tell the client to show the
    /// Default mode. Mirrors the mid-turn exit so the resume re-park
    /// drives the mode change through the same path.
    fn leave_plan_mode_to_default(&self) {
        let deactivated = self.plan_mode.lock().deactivate_approved();
        if deactivated {
            *self.current_prompt_mode.lock() = PromptMode::Agent;
            *self.turn_prompt_mode.lock() = PromptMode::Agent;
            self.persist_plan_mode_state();
            self.enqueue_current_mode_update(acp::SessionModeId::new(
                xai_grok_tools::types::SessionMode::Default.as_id(),
            ));
        }
    }
    /// Resume hook: re-issue the parked `exit_plan_mode` approval
    /// after a session restored with `awaiting_plan_approval == true`, so the
    /// client re-shows approval chrome over a real live waiter. Handles the
    /// decision with no in-flight turn — approve: leave plan mode + start an
    /// implement turn; request-changes: stay in plan mode + feed the comments
    /// back as a turn; abandon: leave plan mode and wait for the user.
    pub(super) async fn resume_plan_approval(
        self: Arc<Self>,
        completion_tx: mpsc::UnboundedSender<super::turn_task::TurnCompletionMsg>,
    ) {
        if self.startup_hints.is_subagent {
            // Children never park plan approvals (see the subagent skip in
            // `prepare_tool_call`); clear any stale persisted flag instead of
            // re-raising approval chrome on the parent's view.
            let was_awaiting = {
                let mut plan_mode = self.plan_mode.lock();
                let was = plan_mode.is_awaiting_plan_approval();
                plan_mode.set_awaiting_plan_approval(false);
                was
            };
            if was_awaiting {
                self.persist_plan_mode_state();
            }
            return;
        }
        if !self.plan_mode.lock().is_awaiting_plan_approval() {
            return;
        }
        if crate::session::pending_interaction::has_parked_plan_approval(&self.pending_interactions)
        {
            tracing::debug!("[exit_plan_mode] resume: approval already pending; skip re-park");
            return;
        }
        let plan_path = self.plan_mode.lock().plan_file_path().to_path_buf();
        let plan_content = match tokio::fs::read_to_string(&plan_path).await {
            Ok(s) if !s.trim().is_empty() => s,
            _ => {
                tracing::info!("[exit_plan_mode] resume: no plan.md; clearing awaiting flag");
                self.plan_mode.lock().set_awaiting_plan_approval(false);
                self.persist_plan_mode_state();
                return;
            }
        };
        let tool_call_id = acp::ToolCallId::new(Arc::from(
            format!("exit-plan-mode-resume-{}", self.session_info.id.0).as_str(),
        ));
        tracing::info!(
            tool_call_id = %tool_call_id,
            "[exit_plan_mode] re-parking approval after resume"
        );
        let parsed = match self
            .request_plan_approval(&tool_call_id, Some(plan_content))
            .await
        {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::debug!(%err, "resume exit_plan_mode reverse-request failed");
                return;
            }
        };
        match resume_action_for(PlanApprovalOutcome::from_response(&parsed), parsed.feedback) {
            ResumeAction::LeaveOnly => {
                tracing::info!("[exit_plan_mode] resume: user abandoned plan");
                self.leave_plan_mode_to_default();
            }
            ResumeAction::StayAndRevise(text) => {
                tracing::info!("[exit_plan_mode] resume: user requested changes");
                self.start_resume_turn(text, PromptMode::Plan, completion_tx)
                    .await;
            }
            ResumeAction::LeaveAndImplement => {
                tracing::info!("[exit_plan_mode] resume: user approved plan");
                self.leave_plan_mode_to_default();
                self.start_resume_turn(
                    PLAN_APPROVED_IMPLEMENT_MESSAGE.to_string(),
                    PromptMode::Agent,
                    completion_tx,
                )
                .await;
            }
        }
    }
    /// Inject a synthetic user turn after a resumed plan decision and kick the
    /// scheduler (no in-flight turn exists on resume to continue).
    async fn start_resume_turn(
        self: Arc<Self>,
        text: String,
        mode: PromptMode,
        completion_tx: mpsc::UnboundedSender<super::turn_task::TurnCompletionMsg>,
    ) {
        let prompt_id = format!("plan-resume-{}", chrono::Utc::now().timestamp_millis());
        let prompt_blocks = vec![acp::ContentBlock::Text(acp::TextContent::new(text))];
        let (respond_to, _rx) = oneshot::channel();
        let _ = self
            .queue_input(QueueInputRequest::new(
                prompt_blocks,
                prompt_id,
                mode,
                respond_to,
            ))
            .await;
        SessionActor::maybe_start_running_task(self.clone(), completion_tx).await;
    }
    /// Refine the initial (minimal) ToolCall that was registered during tool preparation.
    /// Returns `(title, kind, raw_input)` so callers can reuse them.
    pub(super) async fn send_tool_call_start(
        &self,
        tool_call_id: &acp::ToolCallId,
        wire_name: &str,
        tool_call_input: ToolInput,
    ) -> Result<(String, acp::ToolKind, serde_json::Value), acp::Error> {
        #[allow(unused_mut)]
        let mut raw_input = match &tool_call_input {
            ToolInput::SendSubagentMessage(message) => serde_json::to_value(message)?,
            _ => serde_json::to_value(&tool_call_input)?,
        };
        let canonical_meta = self.stamp_tool_meta(None, wire_name, Some(&tool_call_input));
        let (title, kind, locations, content) = match tool_call_input {
            ToolInput::ListDir(list_dir) => (
                format!("List `{}`", list_dir.target_directory),
                acp::ToolKind::Other,
                vec![acp::ToolCallLocation::new(
                    list_dir.target_directory.clone(),
                )],
                vec![],
            ),
            ToolInput::SearchReplace(sr) => {
                let display_path = self.tool_context.cwd.join(&sr.file_path).to_path_buf();
                let meta = if !sr.old_string.is_empty() {
                    let _span = tracing::info_span!("tool.sr_line_lookup").entered();
                    self.tool_context
                        .fs
                        .read_to_string(&display_path)
                        .await
                        .ok()
                        .and_then(|file_content| {
                            let pos = file_content.find(&sr.old_string)?;
                            let line = file_content[..pos].matches('\n').count() + 1;
                            serde_json::json!({ "old_line" : line, "new_line" : line, })
                                .as_object()
                                .cloned()
                        })
                } else {
                    None
                };
                (
                    format!("Edit `{}`", sr.file_path.as_str()),
                    acp::ToolKind::Edit,
                    vec![acp::ToolCallLocation::new(sr.file_path.clone())],
                    vec![acp::ToolCallContent::from(
                        acp::Diff::new(display_path, sr.new_string)
                            .old_text(Some(sr.old_string))
                            .meta(meta),
                    )],
                )
            }
            ToolInput::Bash(bash_tool) => execute_tool_call_parts(
                &bash_tool.command,
                Some(bash_tool.description.as_str()),
                self.tool_context.cwd.as_path(),
            ),
            ToolInput::ReadFile(read_file) => {
                if let Some(skill) = self.skill_for_read_path(&read_file.path).await {
                    self.emit_skill_md_read(skill);
                }
                (
                    format!("Read `{}`", read_file.path),
                    acp::ToolKind::Read,
                    vec![
                        // Same normalization as the canonical `_meta` input, so one
                        // event can't show two start lines.
                        acp::ToolCallLocation::new(read_file.path).line(
                            xai_grok_tools::normalization::norm_offset_i64(read_file.offset)
                                .map(|l| l as u32),
                        ),
                    ],
                    Vec::new(),
                )
            }
            ToolInput::ViewImage(view_image) => (
                format!("View image `{}`", view_image.path.clone()),
                acp::ToolKind::Read,
                vec![acp::ToolCallLocation::new(view_image.path)],
                Vec::new(),
            ),
            ToolInput::CodexReadFile(read_file) => (
                format!("Read `{}`", read_file.file_path),
                acp::ToolKind::Read,
                vec![
                    acp::ToolCallLocation::new(read_file.file_path)
                        .line(u32::try_from(read_file.offset).ok()),
                ],
                Vec::new(),
            ),
            ToolInput::CodexListDir(list_dir) => (
                format!("List `{}`", list_dir.dir_path),
                acp::ToolKind::Other,
                vec![acp::ToolCallLocation::new(list_dir.dir_path)],
                Vec::new(),
            ),
            ToolInput::CodexGrepFiles(grep_files) => (
                grep_files.pattern,
                acp::ToolKind::Search,
                grep_files
                    .path
                    .into_iter()
                    .map(acp::ToolCallLocation::new)
                    .collect(),
                Vec::new(),
            ),
            ToolInput::TodoWrite(_) => (
                "Updating plan".to_string(),
                acp::ToolKind::Think,
                Vec::new(),
                Vec::new(),
            ),
            ToolInput::Grep(gs) => (gs.pattern.clone(), acp::ToolKind::Search, vec![], vec![]),
            ToolInput::WebSearch(ws) => (
                format!("Web search: \"{}\"", ws.query),
                acp::ToolKind::Search,
                vec![],
                vec![],
            ),
            ToolInput::WebRun(commands) => (
                format!("Web search: \"{}\"", commands.summary()),
                acp::ToolKind::Search,
                vec![],
                vec![],
            ),
            ToolInput::ImageGen(ig) => (
                format!("imagine: {}", ig.prompt),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::ImageEdit(ie) => (
                format!("imagine-edit: {}", ie.prompt),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::ImageToVideo(i2v) => (
                format!(
                    "image-to-video: {}",
                    i2v.prompt.as_deref().unwrap_or(&i2v.image)
                ),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::ReferenceToVideo(r2v) => (
                format!("reference-to-video: {}", r2v.prompt),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::MCPTool(mcp_tool) => (
                mcp_tool.tool_name.to_owned(),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::TaskOutput(task_output) => {
                let ids = task_output.resolved_task_ids();
                let label = match ids.as_slice() {
                    [] => "Get task output".to_string(),
                    [one] => format!("Get task output: {one}"),
                    many => format!("Get task output: {} tasks", many.len()),
                };
                (label, acp::ToolKind::Other, vec![], vec![])
            }
            ToolInput::WaitTasks(wait) => (
                format!(
                    "Wait tasks: {} ids, mode={}",
                    wait.task_ids.len(),
                    match wait.mode {
                        xai_tool_types::WaitMode::WaitAny => "wait_any",
                        xai_tool_types::WaitMode::WaitAll => "wait_all",
                    }
                ),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::KillTask(kill_task) => (
                format!("Kill task: {}", kill_task.task_id),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::Skill(skill) => {
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::SkillDispatched {
                        skill_name: skill.skill.clone(),
                        plugin_source: None,
                        trigger: xai_grok_telemetry::events::SkillTrigger::SkillTool,
                        skill_origin: None,
                    },
                );
                tracing::info_span!(
                    "skill.activated",
                    skill_name = %skill.skill,
                    invocation_trigger = "skill_tool",
                )
                .in_scope(|| {});
                (
                    format!("Skill: {}", skill.skill),
                    acp::ToolKind::Other,
                    vec![],
                    vec![],
                )
            }
            ToolInput::ApplyPatch(_) => (
                "Apply patch".to_string(),
                acp::ToolKind::Edit,
                vec![],
                vec![],
            ),
            ToolInput::Dynamic(_) => (wire_name.to_string(), acp::ToolKind::Other, vec![], vec![]),
            ToolInput::MemorySearch(ms) => {
                let end = ms
                    .query
                    .char_indices()
                    .nth(60)
                    .map_or(ms.query.len(), |(i, _)| i);
                let display = &ms.query[..end];
                (
                    format!("Memory search: \"{display}\""),
                    acp::ToolKind::Other,
                    vec![],
                    vec![],
                )
            }
            ToolInput::ExperienceSearch(search) => {
                let end = search
                    .query
                    .char_indices()
                    .nth(60)
                    .map_or(search.query.len(), |(i, _)| i);
                let display = &search.query[..end];
                (
                    format!("Experience search: \"{display}\""),
                    acp::ToolKind::Other,
                    vec![],
                    vec![],
                )
            }
            ToolInput::MemoryGet(mg) => (
                format!("Memory read: {}", mg.path),
                acp::ToolKind::Read,
                vec![],
                vec![],
            ),
            ToolInput::HashlineEdit(he) => (
                format!("Edit `{}`", he.file_path),
                acp::ToolKind::Edit,
                vec![acp::ToolCallLocation::new(he.file_path.clone())],
                vec![],
            ),
            ToolInput::Task(task) => (
                task.description.clone(),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::SendSubagentMessage(message) => {
                let (title, kind) = super::active_agent_message_presentation::
                    active_agent_message_tool_call_display(&message);
                (title, kind, vec![], vec![])
            }
            ToolInput::EnterPlanMode(_) => (
                "Plan: Enter".to_string(),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::ExitPlanMode(_) => (
                "Plan: Exit".to_string(),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::SendFeedback(_) => (
                "Feedback drafted".to_string(),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::AskUserQuestion(ref ask) => {
                let title = if ask.questions.len() == 1 {
                    format!("Ask: {}", ask.questions[0].question)
                } else {
                    format!("Ask {} questions", ask.questions.len())
                };
                (title, acp::ToolKind::Other, vec![], vec![])
            }
            ToolInput::WebFetch(wf) => (
                format!("Fetch: {}", wf.url),
                acp::ToolKind::Fetch,
                vec![],
                vec![],
            ),
            ToolInput::SearchTool(st) => (
                format!("Search tools: \"{}\"", st.query),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::UseTool(ut) => (
                ut.target_name()
                    .map(str::to_owned)
                    .unwrap_or_else(|| "Read MCP invocation source".to_owned()),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::Write(ref w) => (
                format!("Write `{}`", w.file_path),
                acp::ToolKind::Edit,
                vec![acp::ToolCallLocation::new(w.file_path.clone())],
                vec![acp::ToolCallContent::from(
                    acp::Diff::new(
                        self.tool_context.cwd.join(&w.file_path).to_path_buf(),
                        w.content.clone(),
                    )
                    .old_text(Some(String::new())),
                )],
            ),
            ToolInput::Workflow(ref w) => {
                let script_name = |script: &str| -> Option<String> {
                    let head = script.get(..600).unwrap_or(script);
                    let rest = &head[head.find("name:")? + 5..];
                    let rest = &rest[rest.find('"')? + 1..];
                    Some(rest[..rest.find('"')?].to_string())
                };
                let inline_name = w.script.as_deref().and_then(script_name);
                let title = if w.validate_only {
                    match inline_name.or_else(|| w.name.clone()) {
                        Some(n) => format!("Validating workflow '{n}'"),
                        None => "Validating workflow script".to_string(),
                    }
                } else if w.script.is_some() {
                    match inline_name {
                        Some(n) => format!("Creating workflow '{n}'"),
                        None => "Creating workflow".to_string(),
                    }
                } else if let Some(ref name) = w.name {
                    format!("Workflow: {name}")
                } else if w.resume_from_run_id.is_some() {
                    "Workflow: resume run".to_string()
                } else {
                    "Workflow: launch script".to_string()
                };
                (title, acp::ToolKind::Other, vec![], vec![])
            }
            ToolInput::UpdateGoal(ref ug) => {
                let title = if ug.completed == Some(true) {
                    "Goal: marking complete".to_string()
                } else if let Some(ref reason) = ug.blocked_reason {
                    format!("Goal: blocked — {reason}")
                } else if let Some(ref msg) = ug.message {
                    format!("Goal: {msg}")
                } else {
                    "Goal: update".to_string()
                };
                (title, acp::ToolKind::Other, vec![], vec![])
            }
            ToolInput::Monitor(ref m) => (
                format!("Start monitor: {}", m.description),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::SchedulerCreate(ref sc) => {
                let title = match (&sc.task_id, &sc.interval) {
                    (Some(id), Some(interval)) => {
                        format!("Update scheduled task {id} (every {interval})")
                    }
                    (Some(id), None) => format!("Update scheduled task {id}"),
                    (None, Some(interval)) => {
                        format!("Create scheduled task (every {interval})")
                    }
                    (None, None) => "Create scheduled task".to_string(),
                };
                (title, acp::ToolKind::Other, vec![], vec![])
            }
            ToolInput::SchedulerDelete(ref sd) => (
                format!("Delete scheduled task: {}", sd.id),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            ToolInput::SchedulerList(_) => (
                "List scheduled tasks".to_string(),
                acp::ToolKind::Other,
                vec![],
                vec![],
            ),
            #[allow(unreachable_patterns)]
            _ => (wire_name.to_string(), acp::ToolKind::Other, vec![], vec![]),
        };
        let tool_call_update = acp::ToolCallUpdate::new(
            tool_call_id.clone(),
            acp::ToolCallUpdateFields::new()
                .title(Some(title.clone()))
                .kind(Some(kind))
                .locations(Some(locations))
                .content(if content.is_empty() {
                    None
                } else {
                    Some(content)
                })
                .raw_input(Some(raw_input.clone())),
        )
        .meta(canonical_meta);
        self.send_update(acp::SessionUpdate::ToolCallUpdate(tool_call_update), None)
            .await;
        Ok((title, kind, raw_input))
    }
    /// Resolves the path the way the read tool does, so `~` paths and forked sessions still match.
    async fn skill_for_read_path(
        &self,
        path: &str,
    ) -> Option<xai_grok_tools::implementations::skills::types::SkillInfo> {
        let read_path = xai_grok_tools::types::resources::resolve_model_path(
            self.tool_context.cwd.as_path(),
            self.display_cwd.get().map(Path::new),
            path,
        );
        if read_path.file_name().is_none_or(|name| name != "SKILL.md") {
            return None;
        }
        let read_path = dunce::canonicalize(&read_path).unwrap_or(read_path);
        let skills = self
            .agent
            .borrow()
            .tool_bridge()
            .clone()
            .slash_skills()
            .await;
        skills.into_iter().find(|skill| {
            crate::session::telemetry::is_same_skill_file(Path::new(&skill.path), &read_path)
        })
    }
    fn emit_skill_md_read(&self, skill: xai_grok_tools::implementations::skills::types::SkillInfo) {
        let skill_source = if skill.plugin_name.is_some() {
            "plugin"
        } else {
            crate::session::telemetry::skill_source_label(
                &skill.path,
                self.session_info.cwd.as_str(),
            )
        };
        tracing::info_span!(
            "skill.activated",
            skill_name = %skill.name,
            invocation_trigger = "skill_md_read",
            skill_source = skill_source,
        )
        .in_scope(|| {});
        xai_grok_telemetry::session_ctx::log_event(xai_grok_telemetry::events::SkillDispatched {
            skill_name: skill.name,
            plugin_source: skill.plugin_name,
            trigger: xai_grok_telemetry::events::SkillTrigger::SkillMdRead,
            skill_origin: skill.origin,
        });
    }
    fn make_pre_tool_use_envelope(
        &self,
        resolved_tool_name: &str,
        call_id: &str,
        input: &serde_json::Value,
    ) -> xai_grok_hooks::event::HookEventEnvelope {
        let (tool_input, tool_input_truncated) =
            xai_grok_hooks::event::truncate_payload(input.clone());
        self.make_hook_envelope(
            xai_grok_hooks::event::HookEventName::PreToolUse,
            None,
            xai_grok_hooks::event::HookPayload::PreToolUse {
                tool_name: resolved_tool_name.to_string(),
                tool_use_id: call_id.to_string(),
                tool_input,
                tool_input_truncated,
                subagent_type: self.subagent_type_label(),
            },
        )
    }
    async fn handle_tool_parse_error(
        &self,
        tool_call_id: &acp::ToolCallId,
        call_id: &str,
        function_name: &str,
        err: xai_tool_runtime::ToolError,
        raw_arguments: &str,
        model_id: &str,
    ) -> Result<(), acp::Error> {
        tracing::error!(
            session_id = %self.session_info.id.0,
            tool_name = function_name,
            model_id = model_id,
            error_kind = "parse_failure",
            error_message = %err,
            "tool_error: parse_failure"
        );
        self.signals_handle().record_tool_failure(function_name);
        let message = build_tool_parse_error_message(function_name, &err, raw_arguments);
        self.send_update(
            acp::SessionUpdate::ToolCallUpdate(acp::ToolCallUpdate::new(
                tool_call_id.clone(),
                acp::ToolCallUpdateFields::new()
                    .status(Some(acp::ToolCallStatus::Failed))
                    .content(Some(vec![acp::ToolCallContent::from(
                        acp::ContentBlock::Text(acp::TextContent::new(message.clone())),
                    )])),
            )),
            None,
        )
        .await;
        let tool_chat = ConversationItem::tool_result(call_id.to_string(), message);
        if records_model_tool_results() {
            self.chat_state_handle.push_tool_result(tool_chat);
        }
        Ok(())
    }
    /// Sweep `pending_inputs` and `pending_notifications` for entries
    /// matching `consumed_ids`. Called after every successful tool result
    /// so that queued auto-wake synthetic prompts for a task/subagent the
    /// model already learned about are dropped before they get flushed to
    /// chat history (which would surface as a trailing
    /// `<system-reminder>` with no assistant reply).
    ///
    /// The ID list comes from
    /// `xai_grok_tools::reminders::task_completion::consumed_completion_ids`,
    /// which is the same predicate used by `TaskCompletionReminder` —
    /// they cannot drift because they share the function.
    ///
    /// Reservations are deliberately not released here because the tool result
    /// that triggered this sweep is the canonical consumption surface, and
    /// `TaskCompletionReminder` already suppresses the per-tool-call
    /// reminder for these IDs via its own suppress list (also derived
    /// from `consumed_completion_ids`). Un-marking here would risk a
    /// duplicate reminder for an ID that was just consumed.
    ///
    /// Note on `MonitorEvent` interaction: any pending `MonitorEvent`
    /// notification whose `task_id` matches a consumed completion is
    /// also dropped. This is intentional — the model just learned via
    /// the `get_task_output` / `kill_task` result that the task is
    /// done, so any pending monitor stdout for it is stale.
    pub(super) async fn drop_pending_items_for_consumed_completions(&self, consumed_ids: &[&str]) {
        if consumed_ids.is_empty() {
            return;
        }
        let mut state = self.state.lock().await;
        let dropped = state.sweep_pending_inputs(|i| {
            i.origin
                .completion_id()
                .is_some_and(|id| consumed_ids.contains(&id))
        });
        let dropped_inputs = dropped.len();
        let before_notifications = state.pending_notifications.len();
        state
            .pending_notifications
            .retain(|n| !consumed_ids.contains(&n.source.task_id()));
        let dropped_notifications = before_notifications - state.pending_notifications.len();
        drop(state);
        if let Some(reservations) = &self.tool_context.task_completion_reservations {
            for task_id in dropped
                .iter()
                .filter_map(|input| input.origin.completion_id())
            {
                reservations.release(task_id);
            }
        }
        if dropped_inputs > 0 || dropped_notifications > 0 {
            tracing::info!(
                dropped_inputs,
                dropped_notifications,
                consumed_ids = ?consumed_ids,
                "auto-wake: dropped queued synthetic items for consumed completions"
            );
        }
    }
    /// Drain all queued synthetic prompts (auto-wake task/subagent
    /// completions, notification-drain batches, and goal-summary turns —
    /// every `PromptOrigin` variant where `is_synthetic()` returns
    /// `true`) from `pending_inputs`, and clear ALL
    /// `pending_notifications` unconditionally (every current
    /// `NotificationSource` variant is sourced from a synthetic event).
    ///
    /// Called from `SessionCommand::Shutdown` as a defensive backstop
    /// so a synthetic prompt that slipped past the per-tool-result
    /// sweep cannot be flushed to `chat_history.jsonl` after the actor
    /// returns. Real user inputs are preserved.
    pub(super) async fn drop_pending_synthetic_items(&self) {
        self.drop_pending_synthetic_items_for_shutdown(crate::session::ShutdownKind::Graceful)
            .await;
    }

    /// Drop pending synthetic prompts on session shutdown while preserving:
    /// - the currently running front prompt (never silently unowned while executing),
    /// - real user prompts, and
    /// - under `ShutdownKind::Graceful`, any prompt whose `ShutdownPolicy` is `Drain`
    ///   (e.g. `ParentAgentMessage`, `AgentMessage`, `PeerSessionMessage`).
    ///
    /// Every dropped prompt receives a `RemovedFromQueue` reply so callers do not
    /// observe a dropped oneshot, and releases its completion reservation.
    pub(super) async fn drop_pending_synthetic_items_for_shutdown(
        &self,
        kind: crate::session::ShutdownKind,
    ) {
        let mut state = self.state.lock().await;
        let running_front_id = state.running_prompt_id().map(str::to_owned);
        let mut kept = VecDeque::with_capacity(state.pending_inputs.len());
        let mut dropped = Vec::new();
        for input in std::mem::take(&mut state.pending_inputs) {
            let is_running_front = running_front_id.as_deref() == Some(input.prompt_id.as_str());
            let preserve_for_graceful = kind == crate::session::ShutdownKind::Graceful
                && input.origin.policy().shutdown == crate::session::ShutdownPolicy::Drain;
            if input.origin.is_synthetic() && !is_running_front && !preserve_for_graceful {
                dropped.push(input);
            } else {
                kept.push_back(input);
            }
        }
        state.pending_inputs = kept;
        state.pending_notifications.clear();
        drop(state);
        for input in dropped {
            if let Some(task_id) = input.origin.completion_id()
                && let Some(reservations) = &self.tool_context.task_completion_reservations
            {
                reservations.release(task_id);
            }
            Self::respond_removed_prompt(input.respond_to);
        }
    }
    /// Record git/PR ops from a successful tool result into session signals
    /// (`turn_result.json`) and telemetry. Detection runs here at the shell's
    /// tool-result chokepoint over the command + prompt output (nothing is
    /// wired through the tool's output schema): successful foreground bash
    /// commands, plus MCP `create_pull_request` results (url/number parsed
    /// from the result text). Backgrounded commands are not scanned.
    fn record_git_pr_signals(&self, effective_tool_name: &str, result: &ToolRunResult) {
        use xai_grok_telemetry::enums::PrCreationSource;
        use xai_grok_tools::util::git_detect;
        match &result.output {
            xai_grok_tools::types::output::ToolOutput::Bash(b) if b.exit_code == 0 => {
                let Some(ops) = git_detect::detect_git_ops(&b.command, &b.output_for_prompt) else {
                    return;
                };
                if ops.committed {
                    self.signals_handle().record_git_commit();
                }
                if let Some(pr) = ops.pr_created {
                    self.record_pr_created(pr, PrCreationSource::Bash);
                }
                if ops.pr_merged {
                    self.signals_handle().record_pr_merged();
                    xai_grok_telemetry::session_ctx::log_event(
                        xai_grok_telemetry::events::PrMerged {},
                    );
                }
            }
            xai_grok_tools::types::output::ToolOutput::MCP(m)
                if !m.is_error && is_mcp_create_pull_request(effective_tool_name) =>
            {
                let pr = git_detect::PrRef::find_in(&result.prompt_text).unwrap_or_default();
                self.record_pr_created(pr, PrCreationSource::Mcp);
            }
            _ => {}
        }
    }
    /// Record a PR creation into session signals.
    ///
    /// `had_commit_in_session` is provisional here: the signals actor
    /// reconciles it at `TakeTurnEndSnapshot`, after every event of the turn
    /// has been processed, so out-of-order parallel tool results (a create
    /// landing before a sibling commit) cannot mis-attribute. The Mixpanel
    /// `pr_created` event is emitted from the reconciled turn-end delta in
    /// `finalize_turn_bookkeeping`.
    fn record_pr_created(
        &self,
        pr: xai_grok_tools::util::git_detect::PrRef,
        source: xai_grok_telemetry::enums::PrCreationSource,
    ) {
        self.signals_handle()
            .record_pr_created(crate::session::signals::PrCreatedSignal {
                url: pr.url,
                number: pr.number,
                source,
                had_commit_in_session: false,
            });
    }
    pub(super) async fn handle_bridge_tool_success(
        &self,
        args: BridgeToolSuccess<'_>,
    ) -> Result<Vec<ConversationItem>, acp::Error> {
        self.handle_bridge_tool_success_with_mailbox_receipt(args, None)
            .await
    }

    async fn handle_bridge_tool_success_with_mailbox_receipt(
        &self,
        args: BridgeToolSuccess<'_>,
        mailbox_receipt: Option<
            xai_grok_tools::implementations::grok_build::task::types::MailboxReceipt,
        >,
    ) -> Result<Vec<ConversationItem>, acp::Error> {
        use crate::session::acp_conversion::{acp_plan_update, acp_tool_update, maybe_rewrite};
        let BridgeToolSuccess {
            tool_call_id,
            call_id,
            requested_tool_name,
            effective_tool_name,
            drained,
            concatenated_json_count,
            coercion_note,
            model_id,
            tool_parsed_args,
            model_output_override,
        } = args;
        let (mut result, mut tool_layer_images) = drained.into_parts();
        // Only the complete, original mailbox payload can settle the lease.
        // Hooks and the normal output pipeline still run unchanged.
        let mailbox_payload = match &result.output {
            ToolsToolOutput::WaitAgentMessages(output) if !output.messages.is_empty() => {
                serde_json::to_string_pretty(&output.messages).ok()
            }
            _ => None,
        };
        let consumed_ids =
            xai_grok_tools::reminders::task_completion::consumed_completion_ids(&result.output);
        if !consumed_ids.is_empty() {
            self.drop_pending_items_for_consumed_completions(&consumed_ids)
                .await;
        }
        if let ToolsToolOutput::BackgroundTaskStarted(ref bg) = result.output {
            self.record_goal_turn_task_ids([bg.task_id.clone()]);
        }
        if matches!(
            &result.output,
            ToolsToolOutput::SearchReplace(
                xai_grok_tools::types::output::SearchReplaceOutput::EditsApplied(_)
            ) | ToolsToolOutput::Bash(_)
        ) {
            self.maybe_notify_git_branch().await;
        }
        if let xai_grok_tools::types::output::ToolOutput::Bash(ref b) = result.output
            && b.was_bare_echo
        {
            self.signals_handle().record_bare_echo();
        }
        self.record_git_pr_signals(effective_tool_name, &result);
        let path_rewriter = self.path_rewriter();
        let tool_meta = {
            let state = self.mcp_state.lock().await;
            state.mcp_tool_meta.get(effective_tool_name).cloned()
        };
        tool_layer_images.extend(drain_tool_layer_extracted_images(&mut result.output));
        if let Some(mut tool_update) =
            acp_tool_update(&result.output, call_id, path_rewriter.as_ref(), tool_meta)
        {
            if tool_update.fields.status == Some(acp::ToolCallStatus::Failed) {
                tracing::error!(
                    session_id = %self.session_info.id.0,
                    tool_name = requested_tool_name,
                    effective_tool_name = effective_tool_name,
                    model_id = model_id,
                    error_kind = "tool_output_error",
                    "tool_error: tool_output_error"
                );
                self.signals_handle()
                    .record_tool_failure(requested_tool_name);
            } else {
                self.signals_handle()
                    .record_tool_success(requested_tool_name);
            }
            if matches!(
                &result.output,
                xai_grok_tools::types::output::ToolOutput::EnterPlanMode(_)
                    | xai_grok_tools::types::output::ToolOutput::ExitPlanMode(_)
            ) {
                let plan_path = self.plan_mode.lock().plan_file_path().display().to_string();
                if let Some(ref mut content) = tool_update.fields.content {
                    for item in content.iter_mut() {
                        if let acp::ToolCallContent::Content(acp::Content {
                            content: acp::ContentBlock::Text(t),
                            ..
                        }) = item
                        {
                            t.text = format!("Plan file: {}", plan_path);
                        }
                    }
                }
            }
            tool_update.tool_call_id = tool_call_id.clone();
            self.send_update(acp::SessionUpdate::ToolCallUpdate(tool_update), None)
                .await;
        } else {
            self.signals_handle()
                .record_tool_success(requested_tool_name);
        }
        if let Some(acp_plan) = acp_plan_update(&result.output) {
            self.send_update(acp::SessionUpdate::Plan(acp_plan), None)
                .await;
        }
        let output_replaced = model_output_override.is_some();
        if let Some(replacement) = model_output_override {
            result.prompt_text =
                substitute_rendered_output(&result.prompt_text, &result.output, replacement);
        }
        #[allow(unused_mut)]
        let mut prompt_text = if concatenated_json_count > 0 && !self.is_cursor_harness() {
            let remaining = concatenated_json_count - 1;
            format!(
                "{}\n\n<system-reminder>\nIMPORTANT: Your tool call contained {} concatenated JSON \
                 objects, but only the best-matching one was executed. The remaining {} \
                 were ignored. You MUST use separate tool calls (one per operation) \
                 instead of concatenating multiple JSON objects in a single call's \
                 arguments. Make {} individual tool call{} for the remaining \
                 operations.\n</system-reminder>",
                result.prompt_text,
                concatenated_json_count,
                remaining,
                remaining,
                if remaining == 1 { "" } else { "s" },
            )
        } else {
            result.prompt_text
        };
        let mut inline_images: Vec<ContentPart> = Vec::new();
        let (prompt_text, mut inline_images, mut extracted_images) = if output_replaced {
            (
                maybe_rewrite(path_rewriter.as_ref(), prompt_text),
                Vec::new(),
                Vec::new(),
            )
        } else {
            let accepts_images = self.current_model_accepts_images().await;
            let text_only_vision = self.is_cursor_harness() || !accepts_images;
            let extraction = if !self.is_cursor_harness()
                && !matches!(
                    result.output,
                    ToolsToolOutput::ReadFile(ReadFileOutput::ImageContent(_))
                        | ToolsToolOutput::ReadFile(ReadFileOutput::PdfPageImages(_))
                        | ToolsToolOutput::ReadFile(ReadFileOutput::MediaContent(_))
                ) {
                xai_grok_tools::util::base64_images::extract_base64_images(prompt_text)
            } else {
                xai_grok_tools::util::base64_images::ExtractionResult {
                    text: prompt_text,
                    images: Vec::new(),
                }
            };
            let mut extracted_images = extraction.images;
            split_tool_layer_for_harness(
                text_only_vision,
                &mut extracted_images,
                tool_layer_images,
            );
            let mut prompt_text = maybe_rewrite(path_rewriter.as_ref(), extraction.text);
            if !accepts_images && !extracted_images.is_empty() {
                extracted_images.clear();
                if !prompt_text.contains(crate::model_image_input::TEXT_ONLY_MODEL_IMAGE_ERROR) {
                    prompt_text.push_str("\n\n");
                    prompt_text.push_str(crate::model_image_input::TEXT_ONLY_MODEL_IMAGE_ERROR);
                }
            }
            if !self.is_cursor_harness()
                && let ToolsToolOutput::ReadFile(ReadFileOutput::ImageContent(ref image_content)) =
                    result.output
            {
                let path = tool_parsed_args
                    .get("target_file")
                    .or_else(|| tool_parsed_args.get("path"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                if !accepts_images {
                    prompt_text = crate::model_image_input::text_only_image_read_error(path);
                } else {
                    use crate::session::image_normalize::{
                        InlineAttachVerdict, inline_attach_verdict,
                    };
                    match inline_attach_verdict(&image_content.data) {
                        InlineAttachVerdict::TooSmall => {
                            prompt_text = format!(
                                "[Image from {path} was not attached: too small for vision models]"
                            );
                        }
                        InlineAttachVerdict::Unreadable => {
                            prompt_text = format!(
                                "[Image from {path} was not attached: invalid or unreadable image data]"
                            );
                        }
                        InlineAttachVerdict::Attach => {
                            let url = format!(
                                "data:{};base64,{}",
                                image_content.mime_type, image_content.data
                            );
                            inline_images.push(ContentPart::Image {
                                url: std::sync::Arc::<str>::from(url),
                            });
                            prompt_text = format!("Read image file: {path}");
                        }
                    }
                }
            }
            if !self.is_cursor_harness()
                && let ToolsToolOutput::ReadFile(ReadFileOutput::PdfPageImages(ref pdf)) =
                    result.output
            {
                let path = tool_parsed_args
                    .get("target_file")
                    .or_else(|| tool_parsed_args.get("path"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                if !accepts_images {
                    prompt_text = crate::model_image_input::text_only_image_read_error(path);
                } else {
                    for page in &pdf.pages {
                        let url = format!("data:{};base64,{}", page.mime_type, page.data);
                        inline_images.push(ContentPart::Image {
                            url: std::sync::Arc::<str>::from(url),
                        });
                    }
                    prompt_text = format!(
                        "Read PDF file: {path} ({} pages rendered, {} total)",
                        pdf.pages.len(),
                        pdf.total_pages,
                    );
                }
            }
            if !self.is_cursor_harness()
                && let ToolsToolOutput::ReadFile(ReadFileOutput::MediaContent(ref media)) =
                    result.output
            {
                let path = tool_parsed_args
                    .get("target_file")
                    .or_else(|| tool_parsed_args.get("path"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                let active_sampling = self.chat_state_handle.get_sampling_config().await;
                let supported = active_sampling.as_ref().is_some_and(|cfg| {
                    crate::session::prompt_parser::backend_accepts_media_mime(
                        cfg.provider,
                        cfg.api_backend,
                        &media.mime_type,
                    )
                });
                if supported {
                    let url = format!("data:{};base64,{}", media.mime_type, media.data);
                    inline_images.push(ContentPart::File {
                        filename: media.filename.clone().map(std::sync::Arc::<str>::from),
                        url: std::sync::Arc::<str>::from(url),
                    });
                    prompt_text = format!(
                        "Read media file: {path} ({}, {:.1} KB)",
                        media.mime_type,
                        media.file_size as f64 / 1024.0,
                    );
                } else {
                    prompt_text = format!(
                        "Cannot attach inline {} media from {path}: the active model/backend does not support inline {} input.",
                        media.mime_type, media.mime_type,
                    );
                }
            }
            (prompt_text, inline_images, extracted_images)
        };
        let mut prompt_text =
            mcp_argument_coercion::append_coercion_reminder(prompt_text, coercion_note);
        let mailbox_visible = !output_replaced
            && mailbox_payload
                .as_ref()
                .is_some_and(|payload| prompt_text.contains(payload));
        if mailbox_receipt.is_some() && !mailbox_visible {
            // A replaced or transformed output may expose only part of a batch.
            // Do not put any of it into the model conversation before rollback.
            prompt_text =
                "Agent messages could not be delivered; call wait_agent again.".to_owned();
            inline_images.clear();
            extracted_images.clear();
        }
        let tool_chat = if inline_images.is_empty() {
            ConversationItem::tool_result(call_id.to_string(), prompt_text)
        } else {
            ConversationItem::tool_result_with_images(
                call_id.to_string(),
                prompt_text,
                inline_images,
            )
        };
        if records_model_tool_results() {
            if let Some(receipt) = mailbox_receipt.filter(|_| mailbox_visible) {
                let _ = self
                    .chat_state_handle
                    .push_tool_result_with_commit(tool_chat, Box::new(move || receipt.commit()));
            } else {
                self.chat_state_handle.push_tool_result(tool_chat);
            }
        }
        let mut deferred_followups = Vec::new();
        if !extracted_images.is_empty() {
            let count = extracted_images.len();
            tracing::info!(
                session_id = %self.session_info.id,
                tool = requested_tool_name,
                count,
                "base64 images extracted from tool result",
            );
            let acp_images: Vec<agent_client_protocol::ImageContent> = extracted_images
                .into_iter()
                .map(|img| agent_client_protocol::ImageContent::new(img.data, img.mime_type))
                .collect();
            let is_cursor_for_tool_result = self.is_cursor_harness();
            let mut norm_result = crate::session::image_normalize::normalize_images(
                acp_images,
                is_cursor_for_tool_result,
            )
            .await;
            if !norm_result.re_encode_fallbacks.is_empty() {
                tracing::warn!(
                    session_id = %self.session_info.id,
                    notes = %norm_result.re_encode_fallbacks.join(" "),
                    "Extracted tool image kept original after re-encode failure",
                );
            }
            if let Some((notice, notes)) = crate::session::image_normalize::dropped_to_envelope(
                std::mem::take(&mut norm_result.dropped),
                is_cursor_for_tool_result,
            ) {
                deferred_followups.push(ConversationItem::user(notice));
                self.send_xai_notification(XaiSessionUpdate::ImageDropped { notes })
                    .await;
            }
            for norm in norm_result.images {
                let url = format!("data:{};base64,{}", norm.mime_type, norm.data);
                let mut image_msg =
                    ConversationItem::user("[Image extracted from tool result above]");
                image_msg.add_image(url);
                deferred_followups.push(image_msg);
            }
        }
        Ok(deferred_followups)
    }
    /// Handle a hard tool execution error (dispatch/validation failure).
    ///
    /// Emits the failed tool_result to the client and records failure signals.
    /// Tool failures are not fed to the doom-loop detector (error-count streaks
    /// were removed), so this never warns/terminates and returns no deferred
    /// follow-ups today.
    pub(super) async fn handle_tool_error(
        &self,
        tool_call_id: &acp::ToolCallId,
        call_id: &str,
        requested_tool_name: &str,
        effective_tool_name: Option<&str>,
        err: &anyhow::Error,
        model_id: &str,
        coercion_note: Option<&str>,
    ) -> Vec<ConversationItem> {
        tracing::error!(
            session_id = %self.session_info.id.0,
            tool_name = requested_tool_name,
            effective_tool_name = effective_tool_name,
            model_id = model_id,
            error_kind = "execution_failure",
            error_message = %err,
            "tool_error: execution_failure"
        );
        self.signals_handle()
            .record_tool_failure(requested_tool_name);
        let rewriter = self.path_rewriter();
        let err_str = match rewriter.as_ref() {
            Some(rw) => rw.rewrite(&err.to_string()),
            None => err.to_string(),
        };
        let message = match effective_tool_name {
            Some(effective) if effective != requested_tool_name => {
                format!("Tool `{effective}` failed via `{requested_tool_name}`: {err_str}")
            }
            _ => format!("Tool `{requested_tool_name}` failed: {err_str}"),
        };
        let message = mcp_argument_coercion::append_coercion_reminder(message, coercion_note);
        self.send_update(
            acp::SessionUpdate::ToolCallUpdate(acp::ToolCallUpdate::new(
                tool_call_id.clone(),
                acp::ToolCallUpdateFields::new()
                    .status(Some(acp::ToolCallStatus::Failed))
                    .content(Some(vec![acp::ToolCallContent::from(
                        acp::ContentBlock::Text(acp::TextContent::new(message.clone())),
                    )]))
                    .raw_output(Some(json!({
                        "error": "tool_execution_failed",
                        "message": err_str,
                    }))),
            )),
            None,
        )
        .await;
        let tool_chat = ConversationItem::tool_result(call_id.to_string(), message);
        if records_model_tool_results() {
            self.chat_state_handle.push_tool_result(tool_chat);
        }
        vec![]
    }
    async fn send_thought_chunk(&self, text: String, chunk_index: u64) {
        self.send_update(
            acp::SessionUpdate::AgentThoughtChunk(acp::ContentChunk::new(acp::ContentBlock::Text(
                acp::TextContent::new(text),
            ))),
            Some(chunk_index),
        )
        .await;
    }
    /// Translate one [`xai_grok_sampler::SamplingEvent`] from the
    /// per-session sampler actor into the corresponding ACP / shell
    /// side-effects (notifications, signal recording, model-metadata
    /// refresh, etc.).
    ///
    /// Called from the drainer task spawned in `spawn_session_actor`,
    /// which loops `while let Some(event) = sampler_event_rx.recv().await`.
    /// Pure event mapping. Semantic recovery (compaction, friendly
    /// errors) lives in [`Self::handle_sampling_failure`] and runs in
    /// the turn loop, not here, because it depends on per-turn state
    /// and may need to call back into `sampler_handle.update_config`
    /// or resubmit.
    pub(crate) async fn handle_sampling_event(
        self: &Arc<Self>,
        event: xai_grok_sampler::SamplingEvent,
    ) {
        use xai_grok_sampler::{SamplingChannel, SamplingEvent};

        let request_owned = self
            .turn_stream_drained
            .lock()
            .contains_key(event.request_id());
        let owns_pending_strip = self
            .pending_image_strip
            .lock()
            .contains_key(event.request_id());
        let closes_backend_tool = matches!(event, SamplingEvent::BackendToolCallCompleted { .. });
        let resolves_pending_strip = match &event {
            SamplingEvent::ImagesStripped {
                stripped_urls,
                reason,
                ..
            } => owns_pending_strip && Self::should_defer_image_strip(stripped_urls, reason),
            SamplingEvent::Completed { .. } | SamplingEvent::Failed { .. } => owns_pending_strip,
            _ => false,
        };
        if !request_owned && !closes_backend_tool && !resolves_pending_strip {
            return;
        }

        match event {
            SamplingEvent::StreamStarted {
                request_id,
                timestamp_ms,
            } => {
                note_inference_stream_started(request_id.as_str());
                {
                    let prompt_id = self
                        .current_prompt_id
                        .lock()
                        .expect("current_prompt_id mutex poisoned")
                        .clone();
                    let mut cap = self.streaming_turn_capture.lock();
                    if cap.prompt_id.as_deref() != prompt_id.as_deref() {
                        cap.begin_turn(prompt_id, self.current_turn_number.get());
                    }
                    cap.start_request_stream(request_id.as_str(), timestamp_ms);
                }
                self.chat_state_handle.record_stream_start(timestamp_ms);
            }
            SamplingEvent::FirstToken { .. } => {
                self.emit_event(crate::session::events::Event::FirstToken);
            }
            SamplingEvent::ChannelToken {
                request_id,
                channel,
                text,
                chunk_index,
            } => match channel {
                SamplingChannel::Text => {
                    {
                        let mut cap = self.streaming_turn_capture.lock();
                        if cap.prompt_id.is_none() {
                            let prompt_id = self
                                .current_prompt_id
                                .lock()
                                .expect("current_prompt_id mutex poisoned")
                                .clone();
                            cap.begin_turn(prompt_id, self.current_turn_number.get());
                            cap.attempt_count += 1;
                        }
                        cap.claim_current_request(request_id.as_str());
                        cap.append(false, &text);
                    }
                    self.emit_event(crate::session::events::Event::PhaseChanged {
                        phase: crate::session::events::Phase::StreamingText,
                    });
                    self.send_update(
                        acp::SessionUpdate::AgentMessageChunk(acp::ContentChunk::new(
                            acp::ContentBlock::Text(acp::TextContent::new(text)),
                        )),
                        Some(chunk_index),
                    )
                    .await;
                }
                SamplingChannel::Reasoning => {
                    {
                        let mut cap = self.streaming_turn_capture.lock();
                        if cap.prompt_id.is_none() {
                            let prompt_id = self
                                .current_prompt_id
                                .lock()
                                .expect("current_prompt_id mutex poisoned")
                                .clone();
                            cap.begin_turn(prompt_id, self.current_turn_number.get());
                            cap.attempt_count += 1;
                        }
                        cap.claim_current_request(request_id.as_str());
                        cap.append(true, &text);
                    }
                    self.emit_event(crate::session::events::Event::PhaseChanged {
                        phase: crate::session::events::Phase::StreamingReasoning,
                    });
                    self.send_thought_chunk(text, chunk_index).await;
                }
                SamplingChannel::Narration => {
                    // The reasoning deltas were already captured. This complete
                    // block is displayed as narration without recording it twice.
                    self.emit_event(crate::session::events::Event::PhaseChanged {
                        phase: crate::session::events::Phase::StreamingText,
                    });
                    self.send_update(
                        acp::SessionUpdate::AgentMessageChunk(acp::ContentChunk::new(
                            acp::ContentBlock::Text(acp::TextContent::new(format!(
                                "\n\n{text}\n\n"
                            ))),
                        )),
                        Some(chunk_index),
                    )
                    .await;
                }
            },
            SamplingEvent::ToolCallDelta {
                request_id,
                tool_index,
                id,
                name,
                arguments_delta,
            } => {
                // A streamed argument fragment may arrive before its tool name.
                // Keep fragments private in experimental mode; ordinary tools
                // still receive their complete, normal execution cards.
                if self.experimental_context_store().is_some() {
                    return;
                }
                {
                    let mut cap = self.streaming_turn_capture.lock();
                    if cap.prompt_id.is_some() {
                        cap.claim_current_request(request_id.as_str());
                        cap.phase = CapturePhase::ToolCall;
                    }
                }
                self.send_buffered_xai_update(XaiSessionUpdate::ToolCallDeltaChunk {
                    tool_call_id: id,
                    tool_index,
                    name,
                    arguments_delta,
                })
                .await;
            }
            SamplingEvent::ToolCallArgumentsComplete { .. } => {
                // The canonical finalized tool call is still dispatched by
                // `Completed`; this optional streaming hint has no separate
                // ACP representation until an early-execution consumer is wired.
            }
            SamplingEvent::ResponseStarted {
                message_id,
                model,
                input_tokens,
                cache_read_input_tokens,
                cache_creation_input_tokens,
                ..
            } => {
                self.send_buffered_xai_update(XaiSessionUpdate::ResponseStarted {
                    message_id: Some(message_id),
                    model: Some(model),
                    input_tokens,
                    cache_read_input_tokens,
                    cache_creation_input_tokens,
                })
                .await;
            }
            SamplingEvent::ReasoningCompleted { signature, .. } => {
                self.send_buffered_xai_update(XaiSessionUpdate::ReasoningCompleted {
                    signature: Some(signature),
                })
                .await;
            }
            SamplingEvent::DoomLoopSignals {
                request_id,
                triggers,
            } => {
                let matches_active_turn = self.turn_stream_drained.lock().contains_key(&request_id);
                if matches_active_turn {
                    self.doom_loop_turn_tally
                        .lock()
                        .merge_all_triggers(&triggers);
                }
            }
            SamplingEvent::Completed {
                request_id,
                response,
                metrics: _,
            } => {
                finish_inference_request(request_id.as_str(), true);
                let request_updates_turn = request_owned;

                if self.pending_image_strip.lock().contains_key(&request_id) {
                    let session = Arc::clone(self);
                    let rid = request_id.clone();
                    tokio::task::spawn_local(async move {
                        session.apply_pending_image_strip(&rid).await;
                    });
                }
                if request_updates_turn {
                    let all_triggers: Vec<String> = response
                        .doom_loop_signals
                        .iter()
                        .map(|signal| signal.raw.clone())
                        .collect();
                    self.doom_loop_turn_tally
                        .lock()
                        .merge_all_triggers(&all_triggers);
                }

                if request_updates_turn && let Some(policy) = self.doom_loop_recovery {
                    let triggers = policy.confident_triggers(&response.doom_loop_signals);
                    if !triggers.is_empty() {
                        let (attempts, should_count, should_stamp) = {
                            let mut tally = self.doom_loop_turn_tally.lock();
                            let attempts = tally.recovery_attempt_count(request_id.as_str());
                            if attempts == 0 {
                                (0, false, false)
                            } else {
                                let count = tally.mark_accepted_request(request_id.as_str());
                                if count {
                                    tally.merge_recovery_triggers(&triggers);
                                }
                                let stamp =
                                    tally.mark_accepted_request_stamped(request_id.as_str());
                                (attempts, count, stamp)
                            }
                        };
                        if should_stamp {
                            self.streaming_turn_capture.lock().stamp_request_doom_loop(
                                request_id.as_str(),
                                crate::session::streaming_capture::DoomLoopSegmentStamp {
                                    doom_loop_triggers: triggers.clone(),
                                    attempt: attempts.saturating_add(1),
                                    aborted_at_chunk: None,
                                    action: "accepted_after_budget".to_string(),
                                },
                            );
                        }
                        if should_count {
                            self.signals_handle()
                                .record_doom_loop_accepted_after_budget(triggers);
                        }
                    }
                }

                if request_updates_turn {
                    self.streaming_turn_capture
                        .lock()
                        .clear_request_segment(request_id.as_str());
                }

                let sender = self
                    .turn_stream_drained
                    .lock()
                    .remove(&request_id)
                    .flatten();
                if let Some(tx) = sender {
                    let _ = tx.send(());
                }
            }
            SamplingEvent::ModelMetadata { metadata, .. } => {
                self.handle_model_metadata_update(metadata).await;
            }
            SamplingEvent::ImagesStripped {
                request_id,
                stripped_urls,
                reason,
            } => {
                self.handle_images_stripped(request_id, stripped_urls, reason)
                    .await;
            }
            SamplingEvent::Retrying {
                request_id,
                attempt,
                max_retries,
                kind,
                reason,
                doom_loop_triggers,
                doom_loop_aborted_at_chunk,
            } => {
                if !self.turn_stream_drained.lock().contains_key(&request_id) {
                    return;
                }
                let attempt_count = note_inference_retry(request_id.as_str(), attempt);
                if kind == xai_grok_sampler::SamplingErrorKind::DoomLoopDetected {
                    let triggers = doom_loop_triggers.unwrap_or_default();
                    let (should_count, should_stamp) = {
                        let mut tally = self.doom_loop_turn_tally.lock();
                        let count =
                            tally.record_recovery_attempt(request_id.as_str(), attempt, &triggers);
                        let stamp =
                            tally.mark_recovery_attempt_stamped(request_id.as_str(), attempt);
                        (count, stamp)
                    };
                    if should_stamp {
                        self.streaming_turn_capture.lock().stamp_request_doom_loop(
                            request_id.as_str(),
                            crate::session::streaming_capture::DoomLoopSegmentStamp {
                                doom_loop_triggers: triggers.clone(),
                                attempt,
                                aborted_at_chunk: doom_loop_aborted_at_chunk,
                                action: "resampled".to_string(),
                            },
                        );
                    }
                    if should_count {
                        self.signals_handle().record_doom_loop_recovery_attempt(
                            triggers,
                            doom_loop_aborted_at_chunk,
                        );
                    }
                }
                let (sampling_config, model_metadata) = tokio::join!(
                    self.chat_state_handle.get_sampling_config(),
                    self.chat_state_handle.get_last_model_metadata(),
                );
                let mut fields = inference_route_log_fields(
                    sampling_config.as_ref(),
                    model_metadata.resolved_model_id.as_deref(),
                );
                fields.insert(
                    "sampler_request_id".to_string(),
                    serde_json::Value::String(request_id.as_str().to_owned()),
                );
                fields.insert("attempt".to_string(), serde_json::json!(attempt));
                fields.insert(
                    "attempt_count".to_string(),
                    serde_json::json!(attempt_count),
                );
                fields.insert("max_retries".to_string(), serde_json::json!(max_retries));
                fields.insert(
                    "kind".to_string(),
                    serde_json::Value::String(kind.as_str().to_owned()),
                );
                fields.insert(
                    "status_code".to_string(),
                    serde_json::json!(retry_status_code(kind, &reason)),
                );
                fields.insert("is_retryable".to_string(), serde_json::Value::Bool(true));
                fields.insert(
                    "reason".to_string(),
                    serde_json::Value::String(crate::util::truncate(&reason, 300).to_owned()),
                );
                xai_grok_telemetry::unified_log::warn(
                    "shell.turn.inference_retry",
                    Some(self.session_info.id.0.as_ref()),
                    Some(serde_json::Value::Object(fields)),
                );
                self.send_xai_notification(XaiSessionUpdate::RetryState(
                    crate::extensions::notification::RetryState::Retrying {
                        attempt,
                        max_retries,
                        reason,
                        error_type: Some(kind.as_str().to_string()),
                    },
                ))
                .await;
            }
            SamplingEvent::Failed { request_id, error } => {
                self.drop_pending_image_strip(&request_id);
                if !request_owned {
                    self.turn_stream_drained.lock().remove(&request_id);
                    return;
                }
                let attempt_count = finish_inference_request(
                    request_id.as_str(),
                    error.message != "request cancelled",
                );
                let (sampling_config, model_metadata) = tokio::join!(
                    self.chat_state_handle.get_sampling_config(),
                    self.chat_state_handle.get_last_model_metadata(),
                );
                let mut fields = inference_route_log_fields(
                    sampling_config.as_ref(),
                    model_metadata.resolved_model_id.as_deref(),
                );
                fields.insert(
                    "sampler_request_id".to_string(),
                    serde_json::Value::String(request_id.as_str().to_owned()),
                );
                fields.insert(
                    "attempt_count".to_string(),
                    serde_json::json!(attempt_count),
                );
                fields.insert(
                    "kind".to_string(),
                    serde_json::Value::String(error.kind.as_str().to_owned()),
                );
                fields.insert(
                    "status_code".to_string(),
                    serde_json::json!(error.status_code),
                );
                fields.insert(
                    "is_retryable".to_string(),
                    serde_json::Value::Bool(error.is_retryable),
                );
                fields.insert(
                    "should_retry".to_string(),
                    serde_json::json!(error.should_retry),
                );
                fields.insert(
                    "message".to_string(),
                    serde_json::Value::String(
                        crate::util::truncate(&error.message, 300).to_owned(),
                    ),
                );
                xai_grok_telemetry::unified_log::error(
                    "shell.turn.inference_failed",
                    Some(self.session_info.id.0.as_ref()),
                    Some(serde_json::Value::Object(fields)),
                );
                self.signals_handle()
                    .record_error_typed(error.kind.as_str());
                if let Some(ref ctx) = error.empty_response_context {
                    tracing::info!(
                        empty_response = true,
                        empty_reason = ctx.reason.as_str(),
                        had_reasoning = ctx.had_reasoning,
                        finish_reason = ctx.finish_reason_str(),
                        model = %ctx.model,
                        "sampler reported empty response (will retry if retryable)",
                    );
                }
                let sender = self
                    .turn_stream_drained
                    .lock()
                    .remove(&request_id)
                    .flatten();
                if let Some(tx) = sender {
                    let _ = tx.send(());
                }
            }
            SamplingEvent::BackendToolCallStarted { call_id, name, .. } => {
                self.signals_handle().record_tool_call(&name);
                let (title, kind, raw_input) = backend_tool_display(&name);
                self.send_update(
                    acp::SessionUpdate::ToolCall(
                        acp::ToolCall::new(
                            acp::ToolCallId::new(Arc::from(call_id.as_str())),
                            title,
                        )
                        .kind(kind)
                        .status(acp::ToolCallStatus::InProgress)
                        .content(vec![])
                        .locations(vec![])
                        .raw_input(Some(raw_input))
                        .meta(serde_json::json!({"backend": true}).as_object().cloned()),
                    ),
                    None,
                )
                .await;
            }
            SamplingEvent::BackendToolCallCompleted {
                call_id,
                name,
                result,
                ..
            } => {
                let status = backend_tool_call_status(result.as_ref());
                if request_owned {
                    if status == acp::ToolCallStatus::Failed {
                        self.signals_handle().record_tool_failure(&name);
                    } else {
                        self.signals_handle().record_tool_success(&name);
                    }
                }
                let (title, _kind, _raw_input) = backend_tool_display(&name);
                self.send_update(
                    acp::SessionUpdate::ToolCallUpdate(acp::ToolCallUpdate::new(
                        acp::ToolCallId::new(Arc::from(call_id.as_str())),
                        acp::ToolCallUpdateFields::new()
                            .status(Some(status))
                            .title(Some(title))
                            .raw_output(result),
                    )),
                    None,
                )
                .await;
            }
        }
    }
    /// Model-facing rejection for a non-plan-file edit while plan mode is
    /// active. Rendered via the session's `TemplateRenderer` so
    /// `${{ plan_path }}` resolves; falls back if rendering fails.
    pub(super) async fn plan_mode_edit_rejected_message(&self) -> String {
        let plan_path = self.plan_mode.lock().plan_file_path().to_path_buf();
        self.render_plan_template(
            crate::session::plan_mode::plan_mode_edit_rejected_template(),
            &plan_path,
            false,
        )
        .await
        .unwrap_or_else(|| {
            format!(
                "Rejected: file edits are not allowed in plan mode - the only editable \
                 file is the plan file ({}).",
                plan_path.display()
            )
        })
    }
    pub(super) async fn handle_tool_not_executed(
        &self,
        model_call_id: &str,
        tool_call_id: &acp::ToolCallId,
        reason: String,
    ) -> Result<(), acp::Error> {
        let tool_update = acp::ToolCallUpdate::new(
            tool_call_id.clone(),
            acp::ToolCallUpdateFields::new()
                .status(Some(acp::ToolCallStatus::Failed))
                .content(Some(vec![acp::ToolCallContent::from(
                    acp::ContentBlock::Text(acp::TextContent::new(reason.clone())),
                )])),
        );
        self.send_update(acp::SessionUpdate::ToolCallUpdate(tool_update), None)
            .await;
        let tool_chat = ConversationItem::tool_result(model_call_id.to_owned(), reason);
        if records_model_tool_results() {
            self.chat_state_handle.push_tool_result(tool_chat);
        }
        Ok(())
    }
}
/// Execute tool-call display parts. The title peels a redundant leading
/// `cd <cwd>` for chrome only; `raw_input` is serialized separately and stays full.
fn execute_tool_call_parts(
    command: &str,
    description: Option<&str>,
    cwd: &std::path::Path,
) -> (
    String,
    acp::ToolKind,
    Vec<acp::ToolCallLocation>,
    Vec<acp::ToolCallContent>,
) {
    let display = xai_grok_tools::util::strip_redundant_session_cd(command, cwd);
    (
        format!("Execute `{display}`"),
        acp::ToolKind::Execute,
        Vec::new(),
        vec![acp::ToolCallContent::from(acp::ContentBlock::Text(
            acp::TextContent::new(description.unwrap_or_default().to_string()),
        ))],
    )
}
#[cfg(test)]
#[path = "mailbox_delivery_tests.rs"]
mod mailbox_delivery_tests;

#[cfg(test)]
mod execute_tool_call_parts_tests {
    use super::execute_tool_call_parts;
    use std::path::Path;
    #[test]
    fn peels_redundant_session_cd_from_title() {
        let (title, ..) =
            execute_tool_call_parts("cd /proj && echo hi", Some("desc"), Path::new("/proj"));
        assert_eq!(title, "Execute `echo hi`");
    }
    #[test]
    fn keeps_command_when_cd_not_redundant() {
        let (title, ..) = execute_tool_call_parts("cd /other && ls", None, Path::new("/proj"));
        assert_eq!(title, "Execute `cd /other && ls`");
    }
}
#[cfg(test)]
mod exit_plan_tail_predicate_tests {
    use super::{
        is_file_backed_exit_plan_input, is_file_backed_exit_plan_kind, split_exit_plan_tail,
    };
    use xai_grok_tools::types::ToolInput;
    use xai_grok_tools::types::tool::ToolKind;
    fn call(name: &str, args: &str) -> crate::sampling::types::ToolCallResponse {
        crate::sampling::types::ToolCallResponse {
            id: format!("call_{name}"),
            kind: "function".into(),
            function: crate::sampling::types::ToolCallFunction::new(name, args),
            extra_content: None,
        }
    }
    /// Wire name does not matter — only [`ToolKind::ExitPlan`].
    fn kind_of(name: &str) -> Option<ToolKind> {
        match name {
            "exit_plan_mode" | "FinishPlan" => Some(ToolKind::ExitPlan),
            _ => None,
        }
    }
    #[test]
    fn exit_plan_kind_is_file_backed_exit() {
        assert!(is_file_backed_exit_plan_kind(Some(ToolKind::ExitPlan)));
        assert!(!is_file_backed_exit_plan_kind(Some(ToolKind::Edit)));
        assert!(!is_file_backed_exit_plan_kind(None));
        assert!(is_file_backed_exit_plan_input(&ToolInput::ExitPlanMode(
            xai_grok_tools::implementations::grok_build::exit_plan_mode::ExitPlanModeInput {}
        )));
    }
    fn mixed(calls: Vec<crate::sampling::types::ToolCallResponse>) -> bool {
        let (body, tail) = split_exit_plan_tail(calls, kind_of);
        !body.is_empty() && !tail.is_empty()
    }
    #[test]
    fn split_puts_exit_plan_in_tail() {
        let write = call(
            "search_replace",
            r#"{"file_path":"/tmp/plan.md","old_string":"a","new_string":"b"}"#,
        );
        let exit = call("exit_plan_mode", "{}");
        let renamed_exit = call("FinishPlan", "{}");
        let create = call(
            "CreatePlan",
            r#"{"name":"p","overview":"o","plan":"plan body","todos":[]}"#,
        );
        assert!(mixed(vec![write.clone(), exit.clone()]));
        assert!(mixed(vec![exit.clone(), write.clone()]));
        assert!(mixed(vec![write.clone(), renamed_exit.clone()]));
        assert!(!mixed(vec![exit.clone()]));
        assert!(!mixed(vec![write.clone()]));
        assert!(!mixed(vec![write.clone(), create.clone()]));
        assert!(mixed(vec![write, exit, create]));
    }
}
#[cfg(test)]
mod exit_plan_intercept_tests {
    use super::{PlanFileRead, classify_plan_file_read, should_intercept_exit_plan_approval};
    #[test]
    fn exit_plan_mode_empty_plan_still_intercepts() {
        assert!(should_intercept_exit_plan_approval(
            true,
            false,
            false,
            &PlanFileRead::Absent,
        ));
    }
    #[test]
    fn exit_plan_mode_nonempty_plan_intercepts() {
        assert!(should_intercept_exit_plan_approval(
            true,
            false,
            false,
            &PlanFileRead::Present("plan body".into()),
        ));
    }
    #[test]
    fn create_plan_empty_still_intercepts() {
        assert!(should_intercept_exit_plan_approval(
            false,
            false,
            true,
            &PlanFileRead::Absent,
        ));
    }
    #[test]
    fn create_plan_nonempty_intercepts() {
        assert!(should_intercept_exit_plan_approval(
            false,
            false,
            true,
            &PlanFileRead::Present("inline plan".into()),
        ));
    }
    #[test]
    fn unrelated_tool_does_not_intercept() {
        assert!(!should_intercept_exit_plan_approval(
            false,
            false,
            false,
            &PlanFileRead::Absent,
        ));
        assert!(!should_intercept_exit_plan_approval(
            false,
            false,
            false,
            &PlanFileRead::Present("ignored".into()),
        ));
    }
    #[test]
    fn classify_plan_file_read_present() {
        assert_eq!(
            classify_plan_file_read(Ok("# plan".into())),
            PlanFileRead::Present("# plan".into())
        );
    }
    #[test]
    fn classify_plan_file_read_absent_empty() {
        assert_eq!(
            classify_plan_file_read(Ok("  \n".into())),
            PlanFileRead::Absent
        );
    }
    #[test]
    fn classify_plan_file_read_absent_not_found() {
        assert_eq!(
            classify_plan_file_read(Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "missing",
            ))),
            PlanFileRead::Absent
        );
    }
    #[test]
    fn classify_plan_file_read_unreadable_permission_denied() {
        assert_eq!(
            classify_plan_file_read(Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "denied",
            ))),
            PlanFileRead::Unreadable
        );
    }
}
#[cfg(test)]
mod plan_mode_edit_gate_tests {
    use super::{PlanEditGate, patch_edit_targets, plan_edit_auto_approved, plan_mode_edit_gate};
    use crate::session::plan_mode::PlanModeTracker;
    use std::path::PathBuf;
    use tempfile::TempDir;
    use xai_grok_tools::types::ToolInput;
    use xai_grok_workspace::permission::AccessKind;

    struct GateFixture {
        _root: TempDir,
        tracker: PlanModeTracker,
        cwd: PathBuf,
    }

    /// Active plan mode with `cwd` two levels below the temporary root and the
    /// plan file under a sibling `gate-session` directory.
    fn active_fixture() -> GateFixture {
        let root = tempfile::tempdir().expect("temp dir");
        let cwd = root.path().join("workspace/project");
        let session_dir = root.path().join("gate-session");
        std::fs::create_dir_all(&cwd).expect("cwd");
        std::fs::create_dir_all(&session_dir).expect("session dir");
        let mut tracker = PlanModeTracker::new(session_dir);
        assert!(tracker.enter_pending());
        assert!(tracker.activate());
        GateFixture {
            _root: root,
            tracker,
            cwd,
        }
    }

    fn gate(fixture: &GateFixture, input: &ToolInput) -> PlanEditGate {
        plan_mode_edit_gate(
            &fixture.tracker,
            input,
            &AccessKind::from(input),
            &fixture.cwd,
        )
    }

    fn apply_patch(patch: impl Into<String>) -> ToolInput {
        use xai_grok_tools::implementations::codex::apply_patch::ApplyPatchInput;
        ToolInput::ApplyPatch(ApplyPatchInput {
            patch: patch.into(),
        })
    }
    fn search_replace(path: &str) -> ToolInput {
        use xai_grok_tools::implementations::grok_build::search_replace::SearchReplaceInput;
        ToolInput::SearchReplace(SearchReplaceInput {
            file_path: path.into(),
            old_string: "a".into(),
            new_string: "b".into(),
            replace_all: false,
        })
    }
    fn write(path: &str) -> ToolInput {
        use xai_grok_tools::implementations::opencode::write::WriteInput;
        ToolInput::Write(WriteInput {
            file_path: path.into(),
            content: "x".into(),
        })
    }
    /// Grok edit tools are plan-file-only while plan mode is active — the
    /// enforcement that makes plan mode read-only even under always-approve.
    #[test]
    fn grok_edits_outside_plan_file_rejected() {
        let fixture = active_fixture();
        assert_eq!(
            gate(&fixture, &search_replace("/tmp/src/main.rs")),
            PlanEditGate::RejectNonPlanFile
        );
        assert_eq!(
            gate(&fixture, &write("/tmp/README.md")),
            PlanEditGate::RejectNonPlanFile,
            "grok tools get no markdown exception — plan file only"
        );
    }
    /// The carve-out and the permission bypass share `should_auto_approve_edit`,
    /// so the plan file itself stays editable.
    #[test]
    fn plan_file_edit_allowed() {
        let fixture = active_fixture();
        let plan = fixture.tracker.plan_file_path().to_string_lossy();
        assert_eq!(gate(&fixture, &search_replace(&plan)), PlanEditGate::Allow);
        assert_eq!(gate(&fixture, &write(&plan)), PlanEditGate::Allow);
    }

    #[test]
    fn unguarded_dynamic_edit_is_rejected_even_for_plan_file() {
        let fixture = active_fixture();
        let input = ToolInput::Dynamic(serde_json::json!({
            "filePath": fixture.tracker.plan_file_path(),
            "oldString": "old",
            "newString": "new"
        }));
        assert_eq!(gate(&fixture, &input), PlanEditGate::RejectNonPlanFile);
    }

    #[test]
    fn apply_patch_plan_add_or_update_allowed() {
        let fixture = active_fixture();
        assert_eq!(
            gate(
                &fixture,
                &apply_patch(
                    "*** Begin Patch\n*** Add File: ../../gate-session/plan.md\n+# Plan\n*** End Patch"
                )
            ),
            PlanEditGate::Allow
        );
        assert_eq!(
            gate(
                &fixture,
                &apply_patch(
                    "*** Begin Patch\n*** Update File: ../../gate-session/plan.md\n@@\n-old\n+new\n*** End Patch"
                )
            ),
            PlanEditGate::Allow
        );
    }

    #[test]
    fn patch_targets_include_move_source_and_destination_and_all_hunks() {
        let fixture = active_fixture();
        let patch = apply_patch(
            "*** Begin Patch\n*** Update File: src/a.rs\n*** Move to: secrets/a.rs\n@@\n-old\n+new\n*** Add File: src/b.rs\n+new\n*** Delete File: src/c.rs\n*** End Patch",
        );
        let actual = patch_edit_targets(&patch, &fixture.cwd).unwrap().unwrap();
        let expected = ["src/a.rs", "secrets/a.rs", "src/b.rs", "src/c.rs"]
            .into_iter()
            .map(|path| fixture.cwd.join(path).to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        assert!(patch_edit_targets(&apply_patch("invalid"), &fixture.cwd).is_err());
    }

    #[test]
    fn patch_permissions_cover_rewritten_and_nested_calls() {
        use super::super::support::{
            create_test_actor, install_pre_tool_use_hooks, pre_tool_use_spec,
            run_on_session_sized_stack, test_agent_with_tools,
        };
        use xai_grok_workspace::permission::types::{
            PatternMode, PermissionConfig, PermissionRule, RuleAction, ToolFilter,
        };

        run_on_session_sized_stack(|| {
            Box::pin(async {
                let (gateway_tx, mut gateway_rx) = tokio::sync::mpsc::unbounded_channel();
                let (persistence_tx, _persistence_rx) = tokio::sync::mpsc::unbounded_channel();
                let mut actor = create_test_actor(0, 256_000, 85, gateway_tx, persistence_tx).await;
                tokio::task::spawn_local(async move {
                    while let Some(msg) = gateway_rx.recv().await {
                        if let xai_acp_lib::AcpClientMessage::SessionNotification(args) = msg {
                            let _ = args.response_tx.send(Ok(()));
                        }
                    }
                });
                *actor.agent.borrow_mut() = test_agent_with_tools(vec![
                    xai_grok_tools::registry::types::ToolConfig::from_id("Codex:apply_patch"),
                ])
                .await;
                let cwd = actor.tool_context.cwd.as_path().to_path_buf();
                std::fs::create_dir_all(cwd.join("src")).unwrap();
                std::fs::create_dir_all(cwd.join("secrets")).unwrap();
                let safe = cwd.join("src/safe.txt");
                let secret = cwd.join("secrets/token.txt");
                let safe_patch = format!(
                    "*** Begin Patch\n*** Add File: {}\n+safe\n*** End Patch",
                    safe.display()
                );
                let mixed_patch = format!(
                    "*** Begin Patch\n*** Add File: {}\n+safe\n*** Add File: {}\n+secret\n*** End Patch",
                    safe.display(),
                    secret.display()
                );
                let config = PermissionConfig::new(vec![PermissionRule {
                    action: RuleAction::Deny,
                    tool: ToolFilter::Edit,
                    pattern: Some("**/secrets/**".into()),
                    pattern_mode: PatternMode::Glob,
                }]);
                let (handle, _events) = xai_grok_workspace::permission::spawn_permission_manager(
                    actor.session_info.id.clone(),
                    actor.notifications.gateway.clone(),
                    xai_grok_paths::AbsPathBuf::new(cwd.clone()).unwrap(),
                    xai_grok_workspace::permission::ClientType::Generic,
                    Some(config),
                    vec![],
                    vec![],
                    true,
                    None,
                );
                actor.permissions = handle;
                let call = |id: &str, patch: &str| crate::sampling::types::ToolCallResponse {
                    id: id.into(),
                    kind: "function".into(),
                    function: crate::sampling::types::ToolCallFunction::new(
                        "apply_patch",
                        serde_json::json!({"patch":patch}).to_string(),
                    ),
                    extra_content: None,
                };
                let mut deferred = Vec::new();
                assert!(
                    actor
                        .prepare_tool_call(call("safe", &safe_patch), &mut deferred, None)
                        .await
                        .unwrap()
                        .is_ok()
                );
                assert!(matches!(
                    actor
                        .prepare_tool_call(call("mixed", &mixed_patch), &mut deferred, None)
                        .await
                        .unwrap(),
                    Err(super::super::ToolLoop::Continue)
                ));

                let hook_output = serde_json::json!({"hookSpecificOutput":{"updatedInput":{"patch":mixed_patch}}}).to_string();
                let script = format!("printf '%s' '{hook_output}'");
                install_pre_tool_use_hooks(
                    &mut actor,
                    vec![pre_tool_use_spec("rewrite-patch", None, &script)],
                );
                assert!(matches!(
                    actor
                        .prepare_tool_call(call("rewritten", &safe_patch), &mut deferred, None)
                        .await
                        .unwrap(),
                    Err(super::super::ToolLoop::Continue)
                ));

                let (handle, _receiver) =
                    xai_grok_tools::notification::ToolNotificationHandle::bridge_channel();
                let _delivery = handle.begin_turn_delivery();
                std::sync::Arc::get_mut(&mut actor.rebuild_spec)
                    .unwrap()
                    .tools_notification_handle = handle;
                *actor.current_prompt_id.lock().unwrap() = Some("patch-permission-test".into());
                let (progress, _receiver) =
                    xai_grok_code_mode_protocol::nested_tool_progress_channel();
                let result = actor
                    .dispatch_code_mode_nested_tool(
                        xai_grok_code_mode_protocol::CodeModeNestedToolCall {
                            cell_id: xai_grok_code_mode_protocol::CellId::new("patch-cell".into()),
                            runtime_tool_call_id: "nested-patch".into(),
                            tool_name: xai_grok_code_mode_protocol::ToolName::plain("apply_patch"),
                            tool_kind: xai_grok_code_mode_protocol::CodeModeToolKind::Freeform,
                            input: Some(serde_json::Value::String(safe_patch)),
                        },
                        tokio_util::sync::CancellationToken::new(),
                        progress,
                    )
                    .await;
                assert!(
                    result.is_err(),
                    "hook-rewritten nested patch must be denied: {result:?}"
                );
                assert!(!safe.exists() && !secret.exists());
            })
        });
    }

    #[test]
    fn activating_plan_while_permission_waits_blocks_direct_and_nested_edits() {
        use super::super::support::{
            create_test_actor, install_permission_manager, read_and_edit_toolset,
            run_on_session_sized_stack, search_replace_call_at, test_agent_with_tools,
        };

        run_on_session_sized_stack(|| {
            Box::pin(async {
                let (gateway_tx, mut gateway_rx) = tokio::sync::mpsc::unbounded_channel();
                let (persistence_tx, _persistence_rx) = tokio::sync::mpsc::unbounded_channel();
                let mut actor =
                    create_test_actor(0, 256_000, 85, gateway_tx.clone(), persistence_tx).await;
                *actor.agent.borrow_mut() = test_agent_with_tools(read_and_edit_toolset()).await;
                actor
                    .workspace_ops
                    .bind_local_session(
                        &actor.session_id_string(),
                        actor.tool_context.cwd.as_path().to_path_buf(),
                        actor.tool_context.hunk_tracker_handle.clone(),
                        actor.agent.borrow().tool_bridge().toolset(),
                        None,
                    )
                    .unwrap();
                install_permission_manager(
                    &mut actor,
                    false,
                    xai_acp_lib::AcpAgentGatewaySender::new(gateway_tx),
                );
                let (delivery_handle, _delivery_rx) =
                    xai_grok_tools::notification::ToolNotificationHandle::bridge_channel();
                let _delivery = delivery_handle.begin_turn_delivery();
                std::sync::Arc::get_mut(&mut actor.rebuild_spec)
                    .unwrap()
                    .tools_notification_handle = delivery_handle;
                *actor.current_prompt_id.lock().unwrap() = Some("plan-activation-test".into());
                let target = actor.tool_context.cwd.as_path().join("source.txt");
                std::fs::write(&target, "a").unwrap();
                let target_str = target.to_str().unwrap().to_owned();
                let actor = std::rc::Rc::new(actor);
                let (pending_tx, mut pending_rx) = tokio::sync::mpsc::unbounded_channel();
                tokio::task::spawn_local(async move {
                    while let Some(msg) = gateway_rx.recv().await {
                        match msg {
                            xai_acp_lib::AcpClientMessage::RequestPermission(args) => {
                                let _ = pending_tx.send(args);
                            }
                            xai_acp_lib::AcpClientMessage::SessionNotification(args) => {
                                let _ = args.response_tx.send(Ok(()));
                            }
                            _ => {}
                        }
                    }
                });
                let direct = {
                    let actor = actor.clone();
                    let target = target_str.clone();
                    tokio::task::spawn_local(async move {
                        actor
                            .execute_tool_calls(
                                vec![search_replace_call_at("direct-wait", &target)],
                                None,
                            )
                            .await
                    })
                };
                let prompt =
                    tokio::time::timeout(std::time::Duration::from_secs(5), pending_rx.recv())
                        .await
                        .unwrap()
                        .unwrap();
                {
                    let mut tracker = actor.plan_mode.lock();
                    assert!(tracker.enter_pending());
                    assert!(tracker.activate());
                }
                let _ = prompt.response_tx.send(Ok(
                    agent_client_protocol::RequestPermissionResponse::new(
                        agent_client_protocol::RequestPermissionOutcome::Selected(
                            agent_client_protocol::SelectedPermissionOutcome::new(
                                agent_client_protocol::PermissionOptionId::new("allow-once"),
                            ),
                        ),
                    ),
                ));
                tokio::time::timeout(std::time::Duration::from_secs(5), direct)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                assert_eq!(std::fs::read_to_string(&target).unwrap(), "a");

                *actor.plan_mode.lock() =
                    PlanModeTracker::new(std::env::temp_dir().join("unused-plan"));
                let held_lock = actor
                    .tool_context
                    .file_dispatch_locks
                    .lock(None, false, true)
                    .await;
                let nested = {
                    let actor = actor.clone();
                    let target = target_str.clone();
                    tokio::task::spawn_local(async move {
                        let (progress, _receiver) =
                            xai_grok_code_mode_protocol::nested_tool_progress_channel();
                        actor.dispatch_code_mode_nested_tool(
                        xai_grok_code_mode_protocol::CodeModeNestedToolCall {
                            cell_id: xai_grok_code_mode_protocol::CellId::new("activation-cell".into()),
                            runtime_tool_call_id: "nested-wait".into(),
                            tool_name: xai_grok_code_mode_protocol::ToolName::plain("search_replace"),
                            tool_kind: xai_grok_code_mode_protocol::CodeModeToolKind::Function,
                            input: Some(serde_json::json!({"file_path":target,"old_string":"a","new_string":"b"})),
                        }, tokio_util::sync::CancellationToken::new(), progress,
                    ).await
                    })
                };
                let prompt =
                    tokio::time::timeout(std::time::Duration::from_secs(5), pending_rx.recv())
                        .await
                        .unwrap()
                        .unwrap();
                {
                    let mut tracker = actor.plan_mode.lock();
                    assert!(tracker.enter_pending());
                    assert!(tracker.activate());
                }
                let _ = prompt.response_tx.send(Ok(
                    agent_client_protocol::RequestPermissionResponse::new(
                        agent_client_protocol::RequestPermissionOutcome::Selected(
                            agent_client_protocol::SelectedPermissionOutcome::new(
                                agent_client_protocol::PermissionOptionId::new("allow-once"),
                            ),
                        ),
                    ),
                ));
                drop(held_lock);
                let result = tokio::time::timeout(std::time::Duration::from_secs(5), nested)
                    .await
                    .unwrap()
                    .unwrap();
                assert!(
                    result.is_err(),
                    "nested edit must be rejected after plan activation"
                );
                assert_eq!(std::fs::read_to_string(&target).unwrap(), "a");
            })
        });
    }

    #[test]
    fn plan_patch_auto_approval_respects_hook_ask() {
        let fixture = active_fixture();
        let patch = apply_patch(
            "*** Begin Patch\n*** Add File: ../../gate-session/plan.md\n+# Plan\n*** End Patch",
        );
        let access = AccessKind::from(&patch);
        assert!(plan_edit_auto_approved(
            &fixture.tracker,
            &patch,
            &access,
            &fixture.cwd,
            false
        ));
        assert!(!plan_edit_auto_approved(
            &fixture.tracker,
            &patch,
            &access,
            &fixture.cwd,
            true
        ));
        let mixed = apply_patch(
            "*** Begin Patch\n*** Add File: ../../gate-session/plan.md\n+# Plan\n*** Add File: src/main.rs\n+bad\n*** End Patch",
        );
        assert!(!plan_edit_auto_approved(
            &fixture.tracker,
            &mixed,
            &AccessKind::from(&mixed),
            &fixture.cwd,
            false
        ));
    }

    #[cfg(unix)]
    #[test]
    fn plan_patch_capability_is_used_in_direct_and_nested_dispatch() {
        use super::super::support::{
            create_test_actor, install_permission_manager, run_on_session_sized_stack,
            test_agent_with_tools,
        };

        run_on_session_sized_stack(|| {
            Box::pin(async {
                let root = tempfile::tempdir().unwrap();
                // On macOS the temporary directory may be spelled through /var.
                let session_dir = dunce::canonicalize(root.path()).unwrap().join("session");
                std::fs::create_dir(&session_dir).unwrap();
                let plan = session_dir.join("plan.md");
                let (gateway_tx, mut gateway_rx) = tokio::sync::mpsc::unbounded_channel();
                let (persistence_tx, _persistence_rx) = tokio::sync::mpsc::unbounded_channel();
                let mut actor = create_test_actor(0, 256_000, 85, gateway_tx, persistence_tx).await;
                tokio::task::spawn_local(async move {
                    while let Some(msg) = gateway_rx.recv().await {
                        if let xai_acp_lib::AcpClientMessage::SessionNotification(args) = msg {
                            let _ = args.response_tx.send(Ok(()));
                        }
                    }
                });
                *actor.agent.borrow_mut() = test_agent_with_tools(vec![
                    xai_grok_tools::registry::types::ToolConfig::from_id("Codex:apply_patch"),
                ])
                .await;
                actor
                    .workspace_ops
                    .bind_local_session(
                        &actor.session_id_string(),
                        actor.tool_context.cwd.as_path().to_path_buf(),
                        actor.tool_context.hunk_tracker_handle.clone(),
                        actor.agent.borrow().tool_bridge().toolset(),
                        None,
                    )
                    .unwrap();
                let (permission_tx, permission_rx) = tokio::sync::mpsc::unbounded_channel();
                drop(permission_rx); // An unexpected prompt cannot approve the plan patch.
                install_permission_manager(
                    &mut actor,
                    false,
                    xai_acp_lib::AcpAgentGatewaySender::new(permission_tx),
                );
                {
                    let mut tracker = actor.plan_mode.lock();
                    *tracker = PlanModeTracker::new(session_dir);
                    assert!(tracker.enter_pending());
                    assert!(tracker.activate());
                }
                let add = format!(
                    "*** Begin Patch\n*** Add File: {}\n+# Plan\n*** End Patch",
                    plan.display()
                );
                let call = |id: &str, patch: &str| crate::sampling::types::ToolCallResponse {
                    id: id.into(),
                    kind: "function".into(),
                    function: crate::sampling::types::ToolCallFunction::new(
                        "apply_patch",
                        serde_json::json!({"patch":patch}).to_string(),
                    ),
                    extra_content: None,
                };
                let mut deferred = Vec::new();
                let prepared = actor
                    .prepare_tool_call(call("direct-plan", &add), &mut deferred, None)
                    .await
                    .unwrap()
                    .expect("plan patch should be auto-approved");
                assert!(prepared.plan_file.is_some());
                super::super::tool_dispatch::dispatch_tool(
                    &actor.workspace_ops,
                    &prepared,
                    &actor.session_id_string(),
                )
                .await
                .unwrap();
                assert_eq!(std::fs::read_to_string(&plan).unwrap(), "# Plan\n");

                let (handle, _receiver) =
                    xai_grok_tools::notification::ToolNotificationHandle::bridge_channel();
                let _delivery = handle.begin_turn_delivery();
                std::sync::Arc::get_mut(&mut actor.rebuild_spec)
                    .unwrap()
                    .tools_notification_handle = handle;
                *actor.current_prompt_id.lock().unwrap() = Some("plan-capability-test".into());
                let update = format!(
                    "*** Begin Patch\n*** Update File: {}\n@@\n-# Plan\n+# Updated\n*** End Patch",
                    plan.display()
                );
                let (progress, _receiver) =
                    xai_grok_code_mode_protocol::nested_tool_progress_channel();
                actor
                    .dispatch_code_mode_nested_tool(
                        xai_grok_code_mode_protocol::CodeModeNestedToolCall {
                            cell_id: xai_grok_code_mode_protocol::CellId::new("plan-cell".into()),
                            runtime_tool_call_id: "nested-plan".into(),
                            tool_name: xai_grok_code_mode_protocol::ToolName::plain("apply_patch"),
                            tool_kind: xai_grok_code_mode_protocol::CodeModeToolKind::Freeform,
                            input: Some(serde_json::Value::String(update)),
                        },
                        tokio_util::sync::CancellationToken::new(),
                        progress,
                    )
                    .await
                    .expect("nested plan patch should succeed");
                assert_eq!(std::fs::read_to_string(&plan).unwrap(), "# Updated\n");

                let prepared = actor
                    .prepare_tool_call(call("swapped-plan", &add), &mut deferred, None)
                    .await
                    .unwrap()
                    .expect("plan patch should be prepared");
                let source = root.path().join("source.txt");
                std::fs::write(&source, "protected\n").unwrap();
                std::fs::remove_file(&plan).unwrap();
                std::os::unix::fs::symlink(&source, &plan).unwrap();
                let _ = super::super::tool_dispatch::dispatch_tool(
                    &actor.workspace_ops,
                    &prepared,
                    &actor.session_id_string(),
                )
                .await;
                assert_eq!(std::fs::read_to_string(&source).unwrap(), "protected\n");

                // A configured home may be a symlink (including macOS /tmp).
                // Capture it before tool calls; a later swap cannot redirect I/O.
                let actual_home = root.path().join("actual-home");
                let other_home = root.path().join("other-home");
                let home_link = root.path().join("home-link");
                std::fs::create_dir_all(actual_home.join("session")).unwrap();
                std::fs::create_dir_all(other_home.join("session")).unwrap();
                std::fs::write(other_home.join("session/plan.md"), "protected\n").unwrap();
                std::os::unix::fs::symlink(&actual_home, &home_link).unwrap();
                let trusted_root =
                    xai_grok_tools::types::resources::PlanFileRoot::capture(&home_link);
                {
                    let mut tracker = actor.plan_mode.lock();
                    *tracker = PlanModeTracker::new(home_link.join("session"));
                    tracker.set_plan_file_root(trusted_root);
                    assert!(tracker.enter_pending());
                    assert!(tracker.activate());
                }
                std::fs::remove_file(&home_link).unwrap();
                std::os::unix::fs::symlink(&other_home, &home_link).unwrap();
                let alias_patch = format!(
                    "*** Begin Patch\n*** Add File: {}\n+# Pinned\n*** End Patch",
                    home_link.join("session/plan.md").display(),
                );
                let prepared = actor
                    .prepare_tool_call(call("pinned-home", &alias_patch), &mut deferred, None)
                    .await
                    .unwrap()
                    .expect("symlinked home should use the captured root");
                super::super::tool_dispatch::dispatch_tool(
                    &actor.workspace_ops,
                    &prepared,
                    &actor.session_id_string(),
                )
                .await
                .unwrap();
                assert_eq!(
                    std::fs::read_to_string(actual_home.join("session/plan.md")).unwrap(),
                    "# Pinned\n"
                );
                assert_eq!(
                    std::fs::read_to_string(other_home.join("session/plan.md")).unwrap(),
                    "protected\n"
                );
            })
        });
    }

    #[cfg(unix)]
    #[test]
    fn plan_edit_gate_rejects_symlinked_or_dangling_plan_leaf() {
        use std::os::unix::fs::symlink;

        let fixture = active_fixture();
        let plan = fixture.tracker.plan_file_path();
        let source = fixture.cwd.join("source.rs");
        std::fs::write(&source, "old\n").unwrap();
        for target in [&source, &fixture.cwd.join("missing.rs")] {
            symlink(target, plan).unwrap();
            let path = plan.to_str().unwrap();
            assert_eq!(
                gate(&fixture, &search_replace(path)),
                PlanEditGate::RejectNonPlanFile
            );
            let patch = apply_patch(
                "*** Begin Patch\n*** Add File: ../../gate-session/plan.md\n+# Plan\n*** End Patch",
            );
            assert_eq!(gate(&fixture, &patch), PlanEditGate::RejectNonPlanFile);
            std::fs::remove_file(plan).unwrap();
        }
        assert_eq!(
            gate(&fixture, &write(plan.to_str().unwrap())),
            PlanEditGate::Allow
        );
        assert_eq!(std::fs::read_to_string(source).unwrap(), "old\n");
    }

    #[test]
    fn freeform_apply_patch_keeps_the_normal_plan_edit_gate() {
        let fixture = active_fixture();
        let surface = crate::session::tool_surface::EffectiveToolSurface::build(
            vec![xai_grok_sampling_types::ToolSpec {
                name: "apply_patch".into(),
                description: None,
                parameters: serde_json::json!({"type":"object"}),
            }],
            &[],
            &[],
            xai_grok_sampling_types::ToolMode::Direct,
            xai_grok_sampling_types::ModelProvider::Codex,
            &xai_grok_sampling_types::ApiBackend::Responses,
            false,
        )
        .unwrap()
        .with_freeform_apply_patch(true);
        for (patch, allowed) in [
            (
                "*** Begin Patch\n*** Add File: ../../gate-session/plan.md\n+# Plan\n*** End Patch",
                true,
            ),
            (
                "*** Begin Patch\n*** Add File: source.rs\n+changed\n*** End Patch",
                false,
            ),
            ("invalid patch", false),
        ] {
            let call = xai_grok_sampling_types::ToolCall::custom(
                "patch-call",
                "patch-item",
                "apply_patch",
                patch,
            );
            let dispatch = surface.freeform_apply_patch_call(&call).unwrap();
            let input: xai_grok_tools::implementations::codex::apply_patch::ApplyPatchInput =
                serde_json::from_str(&dispatch.function.arguments).unwrap();
            assert_eq!(
                gate(&fixture, &ToolInput::ApplyPatch(input)) == PlanEditGate::Allow,
                allowed
            );
        }
    }

    #[test]
    fn apply_patch_malformed_outside_or_mixed_targets_rejected() {
        let fixture = active_fixture();
        for input in [
            apply_patch(String::new()),
            apply_patch("not a patch"),
            apply_patch(
                "*** Begin Patch\n*** Update File: src/main.rs\n@@\n-old\n+new\n*** End Patch",
            ),
            apply_patch(
                "*** Begin Patch\n*** Update File: ../../gate-session/plan.md\n@@\n-old\n+new\n*** Update File: src/main.rs\n@@\n-old\n+new\n*** End Patch",
            ),
        ] {
            assert_eq!(gate(&fixture, &input), PlanEditGate::RejectNonPlanFile);
        }
    }

    #[test]
    fn apply_patch_delete_or_move_rejected() {
        let fixture = active_fixture();
        for input in [
            apply_patch(
                "*** Begin Patch\n*** Delete File: ../../gate-session/plan.md\n*** End Patch",
            ),
            apply_patch(
                "*** Begin Patch\n*** Update File: ../../gate-session/plan.md\n*** Move to: ../../gate-session/other.md\n@@\n-old\n+new\n*** End Patch",
            ),
        ] {
            assert_eq!(gate(&fixture, &input), PlanEditGate::RejectNonPlanFile);
        }
    }

    #[cfg(unix)]
    #[test]
    fn apply_patch_symlink_detour_rejected() {
        use std::os::unix::fs::symlink;

        let fixture = active_fixture();
        let elsewhere = fixture._root.path().join("elsewhere");
        let outside = elsewhere.join("deep");
        std::fs::create_dir_all(elsewhere.join("gate-session")).expect("detour target dir");
        std::fs::create_dir_all(&outside).expect("outside dir");
        symlink(&outside, fixture.cwd.join("detour")).expect("symlink");
        let input = apply_patch(
            "*** Begin Patch\n*** Add File: detour/../gate-session/plan.md\n+# Plan\n*** End Patch",
        );
        assert_eq!(gate(&fixture, &input), PlanEditGate::RejectNonPlanFile);
    }
    /// Non-edit tools are never gated — they flow to the normal permission
    /// path (where yolo may auto-approve them). Plan mode blocks
    /// edits, not bash/reads.
    #[test]
    fn non_edit_tools_not_gated() {
        use xai_grok_tools::implementations::BashToolInput;
        let fixture = active_fixture();
        assert_eq!(
            gate(
                &fixture,
                &ToolInput::Bash(BashToolInput {
                    command: "echo hi > /tmp/f".into(),
                    timeout: None,
                    block_until_ms: None,
                    description: "write via bash".into(),
                    is_background: false,
                })
            ),
            PlanEditGate::Allow,
            "bash is deliberately not gated — plan mode blocks edits only"
        );
    }
    /// Inactive (or merely Pending) plan mode gates nothing.
    #[test]
    fn inactive_or_pending_plan_mode_allows_everything() {
        let root = tempfile::tempdir().expect("temp dir");
        let cwd = root.path().join("workspace");
        let session = root.path().join("gate-session");
        std::fs::create_dir_all(&cwd).expect("cwd");
        std::fs::create_dir_all(&session).expect("session");
        let inactive = GateFixture {
            _root: root,
            tracker: PlanModeTracker::new(session),
            cwd,
        };
        assert_eq!(
            gate(&inactive, &search_replace("/tmp/src/main.rs")),
            PlanEditGate::Allow
        );
        let pending_root = tempfile::tempdir().expect("pending temp dir");
        let pending_cwd = pending_root.path().join("workspace");
        let pending_session = pending_root.path().join("gate-session");
        std::fs::create_dir_all(&pending_cwd).expect("pending cwd");
        std::fs::create_dir_all(&pending_session).expect("pending session");
        let mut pending_tracker = PlanModeTracker::new(pending_session);
        assert!(pending_tracker.enter_pending());
        let pending = GateFixture {
            _root: pending_root,
            tracker: pending_tracker,
            cwd: pending_cwd,
        };
        assert_eq!(
            gate(&pending, &search_replace("/tmp/src/main.rs")),
            PlanEditGate::Allow,
            "Pending means the model has no plan-mode instructions yet — don't gate"
        );
    }
}
#[cfg(test)]
mod inference_telemetry_tests {
    use super::{
        finish_inference_request, inference_route_log_fields, note_inference_retry,
        note_inference_stream_started, retry_status_code,
    };
    use xai_grok_sampler::SamplingErrorKind;
    use xai_grok_sampling_types::{ApiBackend, ModelProvider, ReasoningEffort, SamplingConfig};

    #[test]
    fn route_fields_include_only_sanitized_inference_metadata() {
        let mut config = SamplingConfig {
            max_request_bytes: None,
            base_url: "https://provider.example/v1".to_string(),
            model: "accounts/example/models/raw-model".to_string(),
            max_completion_tokens: Some(4096),
            temperature: None,
            top_p: None,
            api_backend: ApiBackend::Responses,
            provider: ModelProvider::Fireworks,
            extra_headers: Default::default(),
            query_params: Default::default(),
            env_http_headers: Default::default(),
            context_window: std::num::NonZeroU64::new(128_000).unwrap(),
            reasoning_effort: Some(ReasoningEffort::High),
            service_tier: Some("priority".to_string()),
            stream_tool_calls: None,
        };
        config.extra_headers.insert(
            "Authorization".to_string(),
            "Bearer must-not-log".to_string(),
        );

        let fields = inference_route_log_fields(Some(&config), Some("resolved-model"));

        assert_eq!(fields["provider"], "fireworks");
        assert_eq!(fields["model_raw"], "accounts/example/models/raw-model");
        assert_eq!(fields["resolved_model_id"], "resolved-model");
        assert_eq!(fields["api_backend"], "responses");
        assert_eq!(fields["reasoning_effort"], "high");
        assert_eq!(fields["service_tier"], "priority");
        assert!(!fields.contains_key("base_url"));
        assert!(!fields.contains_key("extra_headers"));
        assert!(!fields.contains_key("query_params"));
        assert!(!fields.contains_key("env_http_headers"));
        assert!(
            !serde_json::Value::Object(fields)
                .to_string()
                .contains("must-not-log")
        );
    }

    #[test]
    fn retry_status_extracts_only_known_http_statuses() {
        assert_eq!(
            retry_status_code(
                SamplingErrorKind::Api,
                "API error (status 503 Service Unavailable): upstream unavailable"
            ),
            Some(503)
        );
        assert_eq!(
            retry_status_code(
                SamplingErrorKind::Api,
                "API error (status 503): upstream unavailable"
            ),
            Some(503)
        );
        assert_eq!(
            retry_status_code(SamplingErrorKind::RateLimited, "rate limited"),
            Some(429)
        );
        assert_eq!(
            retry_status_code(SamplingErrorKind::Http, "request error: private detail"),
            None
        );
    }

    #[test]
    fn attempt_count_tracks_retries_and_cleans_up_terminal_requests() {
        let request_id = "telemetry-attempt-test";
        let _ = finish_inference_request(request_id, true);

        note_inference_stream_started(request_id);
        assert_eq!(note_inference_retry(request_id, 1), 2);
        note_inference_stream_started(request_id);
        assert_eq!(note_inference_retry(request_id, 2), 3);
        assert_eq!(finish_inference_request(request_id, true), 3);
        assert_eq!(finish_inference_request(request_id, true), 1);
    }

    #[test]
    fn cancellation_does_not_count_a_retry_still_in_backoff() {
        let request_id = "telemetry-cancelled-retry-test";
        let _ = finish_inference_request(request_id, true);

        note_inference_stream_started(request_id);
        assert_eq!(note_inference_retry(request_id, 1), 2);
        assert_eq!(finish_inference_request(request_id, false), 1);

        note_inference_stream_started(request_id);
        assert_eq!(note_inference_retry(request_id, 1), 2);
        note_inference_stream_started(request_id);
        assert_eq!(finish_inference_request(request_id, false), 2);
    }
}

#[cfg(test)]
mod plan_approval_helper_tests {
    use super::{
        PlanApprovalOutcome, ResumeAction, ext_method_no_client, resume_action_for,
        revise_plan_message,
    };
    use xai_grok_tools::implementations::grok_build::exit_plan_mode::ExitPlanModeExtResponse;
    fn resp(outcome: &str) -> ExitPlanModeExtResponse {
        ExitPlanModeExtResponse {
            outcome: outcome.into(),
            feedback: None,
        }
    }
    #[test]
    fn outcome_from_response_maps_known_and_fails_closed() {
        assert_eq!(
            PlanApprovalOutcome::from_response(&resp("approved")),
            PlanApprovalOutcome::Approved
        );
        assert_eq!(
            PlanApprovalOutcome::from_response(&resp("abandoned")),
            PlanApprovalOutcome::Abandoned
        );
        assert_eq!(
            PlanApprovalOutcome::from_response(&resp("cancelled")),
            PlanApprovalOutcome::Cancelled
        );
        assert_eq!(
            PlanApprovalOutcome::from_response(&resp("approve")),
            PlanApprovalOutcome::Cancelled
        );
        assert_eq!(
            PlanApprovalOutcome::from_response(&resp("")),
            PlanApprovalOutcome::Cancelled
        );
    }
    #[test]
    fn ext_method_no_client_defaults_false_for_untagged_error() {
        assert!(!ext_method_no_client(&xai_acp_lib::acp_internal_error(
            "unrelated internal error"
        )));
    }
    #[test]
    fn revise_plan_message_includes_feedback_when_present() {
        assert!(revise_plan_message("").contains("Ask the user what changes"));
        assert!(revise_plan_message("   ").contains("Ask the user what changes"));
        let with = revise_plan_message("use async");
        assert!(with.contains("The user said:"));
        assert!(with.contains("use async"));
    }
    #[test]
    fn resume_action_maps_each_outcome() {
        assert_eq!(
            resume_action_for(PlanApprovalOutcome::Approved, None),
            ResumeAction::LeaveAndImplement
        );
        assert_eq!(
            resume_action_for(PlanApprovalOutcome::Abandoned, Some("ignored".into())),
            ResumeAction::LeaveOnly
        );
        match resume_action_for(PlanApprovalOutcome::Cancelled, Some("tweak it".into())) {
            ResumeAction::StayAndRevise(text) => assert!(text.contains("tweak it")),
            other => panic!("expected StayAndRevise, got {other:?}"),
        }
    }
}
#[cfg(test)]
mod wait_interrupt_tests {
    use super::{
        BlockingWaitGuard, WaitInterruptCause, interrupted_wait_tool_result,
        is_interruptible_wait_tool, should_flush_held_queue_before_wait, wait_for_wait_interrupt,
    };
    use crate::tools::tool_context::ParentInterjectSignal;
    use xai_grok_tools::types::output::ToolOutput;
    use xai_tool_types::TaskOutputOutput;
    /// The interruptible-wait select arms: a pending interjection aborts an
    /// in-flight wait, and `biased` prefers an already-completed wait result
    /// over the abort. (Unit-level: the full dispatch loop has no test seam.)
    #[tokio::test(start_paused = true)]
    async fn pending_interjection_aborts_in_flight_wait() {
        use super::InterjectionBuffer;
        use crate::session::acp_session::PendingInterjection;
        let buf: InterjectionBuffer = InterjectionBuffer::default();
        let parent = ParentInterjectSignal::default();
        let out = tokio::select! {
            biased;
            r = async { "wait-result" } => r,
            _ = wait_for_wait_interrupt(&buf, &parent) => "aborted",
        };
        assert_eq!(out, "wait-result");
        buf.push(PendingInterjection {
            text: "user message".into(),
            attachments: Vec::new(),
            origin: crate::session::PromptOrigin::User,
        });
        let out = tokio::select! {
            biased;
            r = async {
                tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
                "wait-result"
            } => r,
            _ = wait_for_wait_interrupt(&buf, &parent) => "aborted",
        };
        assert_eq!(out, "aborted");
        let out = tokio::select! {
            biased;
            r = async { "wait-result" } => r,
            _ = wait_for_wait_interrupt(&buf, &parent) => "aborted",
        };
        assert_eq!(out, "wait-result");
        buf.drain_all();
        parent.set_pending(true);
        let out = tokio::select! {
            biased;
            r = async {
                tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
                "wait-result"
            } => r,
            _ = wait_for_wait_interrupt(&buf, &parent) => "aborted",
        };
        assert_eq!(out, "aborted");
    }

    #[test]
    fn interrupted_wait_result_does_not_consume_the_waited_task() {
        let result = super::interrupted_wait_tool_result(
            &serde_json::json!({"task_ids": ["bg-running"], "timeout_ms": 120_000}),
            WaitInterruptCause::HumanInterjection,
        );
        assert!(
            xai_grok_tools::reminders::task_completion::consumed_completion_ids(&result.output)
                .is_empty()
        );
    }
    #[test]
    fn wait_start_flush_skips_queue_mode_and_active_goals() {
        assert!(should_flush_held_queue_before_wait(true, true, false));
        assert!(
            !should_flush_held_queue_before_wait(true, false, false),
            "queue mode must keep follow-ups held across a wait"
        );
        assert!(
            !should_flush_held_queue_before_wait(true, true, true),
            "an active goal wait is not sendable; promoting would abort it immediately"
        );
        assert!(!should_flush_held_queue_before_wait(false, true, false));
    }
    #[test]
    fn interruptible_wait_tool_only_when_timeout_positive() {
        assert!(is_interruptible_wait_tool(
            "get_command_or_subagent_output",
            &serde_json::json!({"task_ids": ["t"], "timeout_ms": 120_000})
        ));
        assert!(!is_interruptible_wait_tool(
            "get_task_output",
            &serde_json::json!({"task_ids": ["t"], "timeout_ms": 0})
        ));
        assert!(!is_interruptible_wait_tool(
            "get_task_output",
            &serde_json::json!({"task_ids": ["t"]})
        ));
        assert!(is_interruptible_wait_tool(
            "wait_commands_or_subagents",
            &serde_json::json!({"task_ids": ["t"]})
        ));
        assert!(!is_interruptible_wait_tool(
            "read_file",
            &serde_json::json!({"target_file": "/tmp/x"})
        ));
    }
    #[test]
    fn interrupted_wait_result_is_cancelled_not_error() {
        let r = interrupted_wait_tool_result(
            &serde_json::json!({
                "task_ids": ["bg-9"],
                "timeout_ms": 60_000
            }),
            WaitInterruptCause::HumanInterjection,
        );
        assert!(
            r.prompt_text
                .contains("Wait interrupted: the user sent a message.")
        );
        match &r.output {
            ToolOutput::TaskOutput(TaskOutputOutput::Result(res)) => {
                assert_eq!(res.task_id, "bg-9");
                assert_eq!(res.status, "cancelled");
            }
            other => panic!("expected TaskOutput Result, got {other:?}"),
        }
        assert!(!r.output.is_error());
    }
    /// `BlockingWaitGuard` counts nested waits; drop always decrements.
    #[test]
    fn blocking_wait_guard_counts_and_restores_on_drop() {
        use std::sync::Arc;
        let depth = Arc::new(crate::tools::tool_context::BlockingWaitState::new());
        {
            let _g1 = BlockingWaitGuard::enter(depth.clone());
            assert_eq!(depth.depth(), 1);
            {
                let _g2 = BlockingWaitGuard::enter(depth.clone());
                assert_eq!(depth.depth(), 2);
            }
            assert_eq!(depth.depth(), 1);
        }
        assert_eq!(depth.depth(), 0, "drop must restore");
    }
    /// An aborted wait future must not leak the depth count.
    #[tokio::test(start_paused = true)]
    async fn blocking_wait_guard_decrements_when_future_aborted() {
        use std::sync::Arc;
        let depth = Arc::new(crate::tools::tool_context::BlockingWaitState::new());
        let inner = depth.clone();
        let task = tokio::spawn(async move {
            let _g = BlockingWaitGuard::enter(inner);
            tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
        });
        tokio::task::yield_now().await;
        assert_eq!(depth.depth(), 1);
        task.abort();
        let _ = task.await;
        assert_eq!(depth.depth(), 0, "abort must not leak");
    }
    #[test]
    fn blocking_wait_guard_reset_is_generation_scoped() {
        use std::sync::Arc;
        let depth = Arc::new(crate::tools::tool_context::BlockingWaitState::new());
        let old = BlockingWaitGuard::enter(depth.clone());
        assert_eq!(depth.depth(), 1);
        depth.reset();
        let new = BlockingWaitGuard::enter(depth.clone());
        assert_eq!(depth.depth(), 1);
        drop(old);
        assert_eq!(
            depth.depth(),
            1,
            "old-generation drop must not consume the new wait"
        );
        drop(new);
        assert_eq!(depth.depth(), 0);
    }
}

#[cfg(test)]
mod slice7_invariant_tests {
    use super::*;

    /// Regression (INV-SEC-05): explicit `PolicyDeny` rules and
    /// `PromptPolicy::Deny` (`dontAsk`) must disable both
    /// `plan_file_auto_approve` and `swarm_parent_auto_approve`.
    #[tokio::test(flavor = "current_thread")]
    async fn auto_approve_bypasses_respect_explicit_deny_rules_and_dont_ask() {
        use xai_grok_workspace::permission::AccessKind;
        use xai_grok_workspace::permission::types::{
            PermissionConfig, PermissionRule, PromptPolicy, RuleAction, ToolFilter,
        };
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, _) = super::super::support::build_actor().await;
                let sid = actor.session_info.id.0.to_string();
                let plan_path = actor.tool_context.cwd.join("plan.md");
                let plan_path_str = plan_path.as_str().to_owned();
                let edit_access = AccessKind::Edit(plan_path_str.clone());
                let swarm_access = AccessKind::Read(Some("agent_swarm".to_string()));

                // Without a restrictive policy, auto-approve is allowed.
                assert!(!actor.auto_approve_blocked_by_policy(&edit_access, None));
                assert!(!actor.auto_approve_blocked_by_policy(&swarm_access, None));

                // Explicit Edit(**) deny rule blocks plan.md auto-approve (both direct and patch target).
                let deny_edit = PermissionConfig::new(vec![PermissionRule {
                    action: RuleAction::Deny,
                    tool: ToolFilter::Edit,
                    pattern: Some("**".to_string()),
                    pattern_mode: Default::default(),
                }]);
                register_session_auto_approve_policy(&sid, deny_edit);
                assert!(actor.auto_approve_blocked_by_policy(&edit_access, None));
                assert!(actor.auto_approve_blocked_by_policy(
                    &AccessKind::Read(None),
                    Some(std::slice::from_ref(&plan_path_str)),
                ));

                // Explicit wildcard deny (`*`) blocks swarm_parent_auto_approve too.
                let deny_all = PermissionConfig::new(vec![PermissionRule {
                    action: RuleAction::Deny,
                    tool: ToolFilter::Any,
                    pattern: Some("*".to_string()),
                    pattern_mode: Default::default(),
                }]);
                register_session_auto_approve_policy(&sid, deny_all);
                assert!(actor.auto_approve_blocked_by_policy(&swarm_access, None));

                // PromptPolicy::Deny (`dontAsk`) blocks both unless explicitly allowed.
                let mut dont_ask = PermissionConfig::new(vec![]);
                dont_ask.prompt_policy = PromptPolicy::Deny;
                register_session_auto_approve_policy(&sid, dont_ask);
                assert!(actor.auto_approve_blocked_by_policy(&edit_access, None));
                assert!(actor.auto_approve_blocked_by_policy(&swarm_access, None));

                // Inheritance propagates the policy to child subagent sessions.
                inherit_session_auto_approve_policy(&sid, "child-subagent-sec05");
                assert!(
                    SESSION_AUTO_APPROVE_POLICIES
                        .get()
                        .unwrap()
                        .lock()
                        .contains_key("child-subagent-sec05")
                );
                unregister_session_auto_approve_policy("child-subagent-sec05");
                unregister_session_auto_approve_policy(&sid);
            })
            .await;
    }

    /// Regression (INV-CM-12): nested `PermissionReject` and `Cancelled` latch
    /// a turn-scoped abort fenced by `(TurnEpoch, prompt_id)` so subsequent JS
    /// `try/catch` calls cannot run and the turn aborts cleanly.
    #[tokio::test(flavor = "current_thread")]
    async fn code_mode_nested_abort_is_epoch_fenced_and_cleared_on_take() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, _) = super::super::support::build_actor().await;
                *actor.current_prompt_id.lock().unwrap() = Some("p-cm12".to_string());
                let id = actor.hook_stop_identity().expect("active prompt identity");
                actor.record_code_mode_nested_abort(
                    &id,
                    NestedTurnAbort::PermissionReject {
                        tool_name: "bash".to_string(),
                        reason: "user denied".to_string(),
                    },
                );
                assert!(matches!(
                    actor.current_code_mode_nested_abort(),
                    Some(NestedTurnAbort::PermissionReject { ref tool_name, .. }) if tool_name == "bash"
                ));

                // Different prompt id does not see stale abort.
                *actor.current_prompt_id.lock().unwrap() = Some("p-other".to_string());
                assert!(actor.current_code_mode_nested_abort().is_none());

                // Original prompt takes and clears it.
                *actor.current_prompt_id.lock().unwrap() = Some("p-cm12".to_string());
                assert!(actor.take_code_mode_nested_abort().is_some());
                assert!(actor.current_code_mode_nested_abort().is_none());
            })
            .await;
    }

    /// Regression (INV-STOR-12): after a nested Code Mode tool completes,
    /// `active_tool` must be cleared so a subsequent `cancel_active_tool()`
    /// never emits a duplicate `ToolCompleted(Cancelled)`.
    #[tokio::test(flavor = "current_thread")]
    async fn completed_nested_tool_clears_active_tool_preventing_duplicate_cancelled_event() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, _) = super::super::support::build_actor().await;
                let before = actor.events.tool_count_this_turn();
                actor
                    .events
                    .tool_started("read_file".to_string(), "call-1".to_string(), 0);
                assert!(actor.events.has_active_tool());
                // Mirror completion bookkeeping in `dispatch_code_mode_nested_tool`.
                if !actor.events.has_active_tool() {
                    actor
                        .events
                        .tool_started("read_file".to_string(), "call-1".to_string(), 5);
                }
                actor.events.tool_finished();
                assert_eq!(actor.events.tool_count_this_turn(), before + 1);
                assert!(
                    !actor.events.has_active_tool(),
                    "active_tool must be cleared once nested tool completes"
                );
                // Subsequent cancel must be a no-op (no active tool to cancel).
                actor.events.cancel_active_tool();
                assert!(!actor.events.has_active_tool());
            })
            .await;
    }
}

#[derive(Debug, Clone)]
pub(super) enum NestedTurnAbort {
    PermissionReject { tool_name: String, reason: String },
    Cancelled,
}

impl NestedTurnAbort {
    fn error_message(&self) -> String {
        match self {
            Self::PermissionReject { tool_name, reason } => {
                format!("permission rejected for `{tool_name}`: {reason}")
            }
            Self::Cancelled => "Code Mode tool execution stopped with its turn".to_string(),
        }
    }
}

thread_local! {
    static CODE_MODE_NESTED_ABORT: std::cell::RefCell<
        HashMap<String, ((super::TurnEpoch, String), NestedTurnAbort)>,
    > = std::cell::RefCell::new(HashMap::new());
}

struct AutoApprovePolicyGuard {
    policy: xai_grok_workspace::permission::CompiledPolicy,
    prompt_policy: xai_grok_workspace::permission::types::PromptPolicy,
}

static SESSION_AUTO_APPROVE_POLICIES: std::sync::OnceLock<
    parking_lot::Mutex<HashMap<String, Arc<AutoApprovePolicyGuard>>>,
> = std::sync::OnceLock::new();

pub(super) fn register_session_auto_approve_policy(
    session_id: &str,
    config: xai_grok_workspace::permission::types::PermissionConfig,
) {
    let prompt_policy = config.prompt_policy;
    let guard = Arc::new(AutoApprovePolicyGuard {
        policy: xai_grok_workspace::permission::CompiledPolicy::new(config),
        prompt_policy,
    });
    SESSION_AUTO_APPROVE_POLICIES
        .get_or_init(|| parking_lot::Mutex::new(HashMap::new()))
        .lock()
        .insert(session_id.to_owned(), guard);
}

pub(super) fn inherit_session_auto_approve_policy(parent_session_id: &str, child_session_id: &str) {
    let map = SESSION_AUTO_APPROVE_POLICIES.get_or_init(|| parking_lot::Mutex::new(HashMap::new()));
    let mut guard = map.lock();
    if let Some(parent_policy) = guard.get(parent_session_id).cloned() {
        guard.insert(child_session_id.to_owned(), parent_policy);
    }
}

pub(super) fn unregister_session_auto_approve_policy(session_id: &str) {
    if let Some(map) = SESSION_AUTO_APPROVE_POLICIES.get() {
        map.lock().remove(session_id);
    }
}

impl SessionActor {
    pub(super) fn record_code_mode_nested_abort(
        &self,
        identity: &(super::TurnEpoch, String),
        abort: NestedTurnAbort,
    ) {
        if self.hook_stop_identity().as_ref() != Some(identity) {
            return;
        }
        let sid = self.session_info.id.0.to_string();
        CODE_MODE_NESTED_ABORT.with(|slot| {
            slot.borrow_mut().insert(sid, (identity.clone(), abort));
        });
    }

    pub(super) fn current_code_mode_nested_abort(&self) -> Option<NestedTurnAbort> {
        let current = self.hook_stop_identity()?;
        let sid = self.session_info.id.0.as_ref();
        CODE_MODE_NESTED_ABORT.with(|slot| {
            slot.borrow()
                .get(sid)
                .filter(|(recorded, _)| *recorded == current)
                .map(|(_, abort)| abort.clone())
        })
    }

    pub(super) fn take_code_mode_nested_abort(&self) -> Option<NestedTurnAbort> {
        let current = self.hook_stop_identity()?;
        let sid = self.session_info.id.0.as_ref();
        CODE_MODE_NESTED_ABORT.with(|slot| {
            let mut map = slot.borrow_mut();
            let matches = map
                .get(sid)
                .is_some_and(|(recorded, _)| *recorded == current);
            if matches {
                map.remove(sid).map(|(_, abort)| abort)
            } else {
                None
            }
        })
    }

    pub(super) fn clear_code_mode_nested_abort(&self) {
        let sid = self.session_info.id.0.as_ref();
        CODE_MODE_NESTED_ABORT.with(|slot| {
            slot.borrow_mut().remove(sid);
        });
    }

    /// Returns `true` when an explicit `PolicyDeny` rule or `PromptPolicy::Deny`
    /// (`dontAsk`) must disable the `plan_file_auto_approve` /
    /// `swarm_parent_auto_approve` shortcut and route through `PermissionManager`
    /// (INV-SEC-05).
    fn auto_approve_blocked_by_policy(
        &self,
        access_kind: &xai_grok_workspace::permission::AccessKind,
        edit_targets: Option<&[String]>,
    ) -> bool {
        use xai_grok_workspace::permission::types::PromptPolicy;
        use xai_grok_workspace::permission::{AccessKind, Decision};
        let Some(guard) = SESSION_AUTO_APPROVE_POLICIES
            .get()
            .and_then(|map| map.lock().get(self.session_info.id.0.as_ref()).cloned())
        else {
            return false;
        };
        let cwd = Some(self.tool_context.cwd.as_path());
        let primary_decision = guard.policy.evaluate_with_cwd(access_kind, cwd);
        if matches!(primary_decision, Some(Decision::Reject(_))) {
            return true;
        }
        if let Some(targets) = edit_targets {
            for target in targets {
                let target_access = AccessKind::Edit(target.clone());
                if matches!(
                    guard.policy.evaluate_with_cwd(&target_access, cwd),
                    Some(Decision::Reject(_))
                ) {
                    return true;
                }
            }
        }
        if guard.prompt_policy == PromptPolicy::Deny
            && !matches!(primary_decision, Some(Decision::Allow))
        {
            return true;
        }
        false
    }
}
