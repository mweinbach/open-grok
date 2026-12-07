//! Turn-scoped verification. Only typed first-party outcomes can support a
//! check. Never execute a suggested command here or persist command text.
use super::{PreparedToolCall, SessionActor, ToolRunResult, TurnEpoch};
use crate::session::memory::experience_ledger::{
    extract_command, is_trusted_registered_tool, structured_process_status,
};
use crate::tools::todo::TodoState;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Component, Path, PathBuf};
use xai_grok_tools::types::output::{ApplyPatchOutput, SearchReplaceOutput, ToolOutput};
use xai_grok_tools::types::tool::{ToolKind, ToolNamespace};
use xai_grok_workspace::file_system::FileRevision;

#[cfg(test)]
#[path = "verification/tests.rs"]
mod tests;

const MAX_PATHS: usize = 64;
const MAX_CHECKS: usize = 16;
type Revisions = BTreeMap<PathBuf, FileRevision>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Status {
    Passed,
    Stale,
    Failed,
    Unknown,
}
impl Status {
    fn reason(self) -> &'static str {
        match self {
            Self::Passed => "The observed checks passed on the last observed revision.",
            Self::Stale => "The workspace changed during or after a check.",
            Self::Failed => "A check failed on the latest observed revision.",
            Self::Unknown => "A check was interrupted or its scope could not be confirmed.",
        }
    }
}

#[derive(Debug)]
struct Check {
    key: blake3::Hash,
    call_id: String,
    revision: u64,
    outcome: Status,
    exit_code: Option<i32>,
}

/// A check in the same batch as a write cannot certify the post-write state,
/// whatever the drain order. Epoch also disqualifies a late result after cancel.
pub(super) struct Window {
    epoch: TurnEpoch,
    revision: u64,
    uncertainty: u64,
    files: Option<Revisions>,
}

#[derive(Default, Debug)]
pub(super) struct TurnVerification {
    revision: u64,
    uncertainty: u64,
    /// Relative paths of successful edits with their expected existence.
    paths: BTreeMap<PathBuf, bool>,
    incomplete: bool,
    checks: VecDeque<Check>,
    checked_files: Option<Revisions>,
    repair_used: bool,
    pub(super) repair_blocked: bool,
    pub(super) observe_only: bool,
    pub(super) revised: bool,
    pub(super) accepted: bool,
    pub(super) provisional: bool,
}

impl TurnVerification {
    fn write(&mut self, root: &Path, path: &Path, present: bool) {
        self.revision += 1;
        let path = path.strip_prefix(root).unwrap_or(path);
        if !relative_path(path) || (self.paths.len() >= MAX_PATHS && !self.paths.contains_key(path))
        {
            self.incomplete = true;
            return;
        }
        self.paths.insert(path.to_owned(), present);
    }

    fn record_check(
        &mut self,
        window: &Window,
        call_id: &str,
        cwd: &str,
        command: &str,
        exit: Option<i32>,
    ) {
        let key = blake3::Hasher::new()
            .update(cwd.as_bytes())
            .update(&[0])
            .update(command.trim().as_bytes())
            .finalize();
        self.checks.retain(|check| check.key != key);
        if self.checks.len() == MAX_CHECKS {
            self.checks.pop_front();
            self.incomplete = true;
        }
        let outcome = match exit {
            None => Status::Unknown,
            Some(0) if window.files.is_none() || self.uncertainty != window.uncertainty => {
                Status::Unknown
            }
            Some(0) => Status::Passed,
            Some(_) => Status::Failed,
        };
        if window.revision == self.revision {
            if let (Some(old), Some(now)) = (&self.checked_files, &window.files)
                && old != now
            {
                for check in &mut self.checks {
                    check.outcome = Status::Stale;
                }
            }
            self.checked_files.clone_from(&window.files);
        }
        self.checks.push_back(Check {
            key,
            call_id: if call_id.len() <= 256 {
                call_id.to_owned()
            } else {
                String::new()
            },
            revision: window.revision,
            outcome,
            exit_code: exit,
        });
    }

    fn status(&self) -> Option<Status> {
        if self.checks.is_empty() {
            return None;
        }
        if self
            .checks
            .iter()
            .any(|c| c.revision != self.revision || c.outcome == Status::Stale)
        {
            return Some(Status::Stale);
        }
        if self.checks.iter().any(|c| c.outcome == Status::Failed) {
            return Some(Status::Failed);
        }
        if self.incomplete || self.checks.iter().any(|c| c.outcome == Status::Unknown) {
            return Some(Status::Unknown);
        }
        Some(Status::Passed)
    }

    fn reconcile(&mut self, files: Option<Revisions>) {
        if let Some(expected) = &self.checked_files {
            match files {
                Some(actual) if &actual != expected => {
                    self.revision += 1;
                    self.checked_files = None;
                }
                None => self.uncertain(),
                _ => {}
            }
        }
    }

    fn uncertain(&mut self) {
        self.uncertainty += 1;
        for check in &mut self.checks {
            if check.outcome == Status::Passed {
                check.outcome = Status::Unknown;
            }
        }
    }

    pub(super) fn summary(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "status": self.status()?,
            "revision": self.revision,
            "checkedRevision": self.checks.back()?.revision,
            "lastExitCode": self.checks.back()?.exit_code,
            "checkCount": self.checks.len(),
            "repairRequested": self.repair_used,
        }))
    }

    fn reminder(&self, todos: &TodoState) -> Option<String> {
        // Identifiers are data supplied by providers and tools. Keep them
        // short and never re-inject arbitrary output into the next turn.
        let safe_id = |id: &str| {
            !id.is_empty()
                && id.len() <= 96
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_-.:".contains(&b))
        };
        let mut lines = Vec::new();
        if let Some(status) = self.status() {
            lines.push(format!(
                "Verification at compaction (revision {}, {} observed checks). {} Only checks after the latest relevant change support a verification claim.{}",
                self.revision, self.checks.len(), status.reason(),
                if self.repair_used { " The verification repair has already been requested." } else { "" }
            ));
            let ids: Vec<_> = self
                .checks
                .iter()
                .filter(|c| {
                    (c.outcome != Status::Passed || c.revision != self.revision)
                        && safe_id(&c.call_id)
                })
                .take(8)
                .map(|c| c.call_id.as_str())
                .collect();
            if !ids.is_empty() {
                lines.push(format!("Unresolved check IDs are {}.", ids.join(", ")));
            }
        }
        for (id, job) in todos
            .todo_items_with_ids()
            .filter_map(|(id, _)| Some((id, todos.task_id_for(id)?)))
            .filter(|(id, job)| safe_id(id) && safe_id(job))
            .take(8)
        {
            lines.push(format!(
                "Todo {id} was linked to job {job}. Confirm its current status."
            ));
        }
        (!lines.is_empty()).then(|| lines.join("\n"))
    }

    fn take_repair(&mut self, claim: &str) -> Option<String> {
        let status = self.status()?;
        if self.observe_only
            || self.repair_blocked
            || self.repair_used
            || self.paths.is_empty()
            || status == Status::Passed
            || self.incomplete
            || (status == Status::Unknown && self.checked_files.is_none())
            || !claims_verification(claim)
        {
            return None;
        }
        self.repair_used = true;
        self.revised = true;
        Some(format!(
            "Final-state verification. {} The previous reply claimed success. Check the final result using only relevant, permitted tools. Respect the user's scope and any instruction to skip tests. If needed, repair once and recheck. If verification is unavailable or still failing, describe the limitation without claiming success.",
            status.reason()
        ))
    }

    /// A validated JSON shape alone cannot establish that a child edited a
    /// file. Only match paths already observed by this host. Never read a
    /// model-supplied path to investigate a claim.
    fn validate_report(
        &self,
        report: &serde_json::Value,
        current: Option<&Revisions>,
    ) -> Result<(), String> {
        let paths = report["changed_paths"]
            .as_array()
            .ok_or("missing changed_paths")?;
        for path in paths {
            let path = Path::new(path.as_str().ok_or("invalid changed path")?);
            let Some(&present) = self.paths.get(path).filter(|_| relative_path(path)) else {
                return Err("changed_paths includes a path without a successful edit".into());
            };
            if !current
                .and_then(|files| files.get(path))
                .is_some_and(|stamp| present == matches!(stamp, FileRevision::Regular { .. }))
            {
                return Err(
                    "an edited artifact could not be confirmed in the final workspace".into(),
                );
            }
        }
        for id in report["check_ids"].as_array().ok_or("missing check_ids")? {
            let id = id.as_str().ok_or("invalid check ID")?;
            if id.is_empty()
                || !self.checks.iter().any(|c| {
                    c.call_id == id && c.revision == self.revision && c.outcome == Status::Passed
                })
            {
                return Err("check_ids includes a missing, failed or stale check".into());
            }
        }
        if report["status"] == "completed"
            && (self.incomplete
                || self.status().is_some_and(|s| s != Status::Passed)
                || !report["unresolved"].as_array().is_some_and(Vec::is_empty)
                || self.paths.keys().any(|p| {
                    !paths
                        .iter()
                        .any(|s| s.as_str().is_some_and(|s| Path::new(s) == p))
                }))
        {
            return Err("completed report omits changes or has unresolved verification".into());
        }
        Ok(())
    }
}

fn relative_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && path
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
}

/// This recognizer is solely for attribution. It never grants permission or
/// runs a command. Compound commands can mask a failed exit status.
fn check_command(command: &str) -> bool {
    let command = command.trim();
    if command.contains(['\n', ';', '|', '&', '>', '<', '$', '\x60'])
        || command.split_whitespace().any(|part| {
            matches!(
                part,
                "--help" | "-h" | "--version" | "--list" | "--collect-only"
            )
        })
    {
        return false;
    }
    let mut parts = command.split_whitespace();
    let program = parts
        .next()
        .unwrap_or_default()
        .rsplit('/')
        .next()
        .unwrap_or_default();
    let arg = parts.next().unwrap_or_default();
    match program {
        "cargo" => {
            matches!(arg, "test" | "check" | "clippy")
                || (arg == "nextest" && parts.next() == Some("run"))
        }
        "npm" | "pnpm" | "yarn" | "bun" | "go" | "dotnet" | "deno" => arg == "test",
        "python" | "python3" => arg == "-m" && matches!(parts.next(), Some("pytest" | "unittest")),
        "pytest" | "jest" | "vitest" | "ctest" => !matches!(arg, "--help" | "--version"),
        "grep" => {
            arg == "--quiet"
                || (arg.starts_with('-') && !arg.starts_with("--") && arg.contains('q'))
        }
        "test" => !arg.is_empty(),
        _ => false,
    }
}

fn claims_verification(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    let words = text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    (words
        .into_iter()
        .any(|word| matches!(word, "passed" | "verified"))
        || [
            "all green",
            "checks succeeded",
            "tests succeeded",
            "tests pass",
            "check passes",
        ]
        .iter()
        .any(|s| text.contains(s)))
        && ![
            "not verified",
            "unverified",
            "could not verify",
            "couldn't verify",
            "no longer",
            "before the last",
            "before the final",
            "not rerun",
            "did not rerun",
            "didn't rerun",
            "not all",
            "passed earlier",
            "still failing",
            "verification failed",
            "tests failed",
            "check failed",
            "checks failed",
            "not been verified",
            "not yet verified",
        ]
        .iter()
        .any(|s| text.contains(s))
}

pub(super) fn skip_repairs(prompt: &str) -> bool {
    let text = prompt.to_ascii_lowercase();
    [
        "skip tests",
        "skip testing",
        "don't run",
        "do not run",
        "no tests",
        "don't test",
        "do not test",
        "without running",
        "skip verification",
    ]
    .iter()
    .any(|s| text.contains(s))
}

impl SessionActor {
    /// Ungated plain-text answers still stream without waiting for finalization.
    pub(super) fn mark_answer_mode(&self) {
        use xai_grok_hooks::event::HookEventName;
        let stop = if self.startup_hints.is_subagent {
            HookEventName::SubagentStop
        } else {
            HookEventName::Stop
        };
        let gated = self.has_enabled_hooks_for(stop)
            || self.goal_loop_active()
            || self.todo_gate_policy().is_some();
        let mut state = self.turn_report.verification.borrow_mut();
        state.provisional = gated || state.revised || !state.checks.is_empty();
    }

    async fn verification_files(&self) -> Option<Revisions> {
        let paths: Vec<_> = self
            .turn_report
            .verification
            .borrow()
            .paths
            .keys()
            .cloned()
            .collect();
        let fs = self.tool_context.fs.inner();
        let mut stamps = BTreeMap::new();
        for path in paths {
            let stamp = fs.file_revision(&fs.root().join(&path)).await?;
            stamps.insert(path, stamp);
        }
        Some(stamps)
    }

    pub(super) async fn verification_window(&self, batch: &[PreparedToolCall]) -> Window {
        let epoch = self.turn_report.epoch();
        let (revision, uncertainty) = {
            let state = self.turn_report.verification.borrow();
            (state.revision, state.uncertainty)
        };
        let files = if batch
            .iter()
            .any(|p| extract_command(&p.parsed_args).is_some_and(check_command))
        {
            self.verification_files().await
        } else {
            None
        };
        Window {
            epoch,
            revision,
            uncertainty,
            files,
        }
    }

    pub(super) fn observe_tool(
        &self,
        window: &Window,
        call: &PreparedToolCall,
        result: Option<&ToolRunResult>,
    ) {
        if self.turn_report.epoch() != window.epoch {
            return;
        }
        let bridge = self.tool_bridge_handle();
        let toolset = bridge.toolset();
        let Some(metadata) = toolset.get_tool_metadata(&call.tool_name) else {
            return;
        };
        let kind = metadata.kind();
        let namespace = metadata.tool_namespace();
        let mut state = self.turn_report.verification.borrow_mut();
        if namespace == ToolNamespace::MCP
            || matches!(kind, ToolKind::Task | ToolKind::Delete | ToolKind::Move)
        {
            // A child or a remote tool may have changed the workspace. Its
            // own claims must never turn a parent check into a pass.
            state.uncertain();
            return;
        }
        let effective = result
            .and_then(|r| r.effective_tool_name.as_deref())
            .or(call.dispatch_target_name.as_deref())
            .unwrap_or(&call.tool_name);
        if !is_trusted_registered_tool(&call.tool_name, effective, kind, namespace) {
            if matches!(kind, ToolKind::Edit | ToolKind::Write | ToolKind::Execute) {
                state.uncertain();
            }
            return;
        }
        let root = self.tool_context.cwd.as_path();
        match result.map(|r| &r.output) {
            Some(ToolOutput::SearchReplace(SearchReplaceOutput::EditsApplied(edit))) => {
                state.write(root, &edit.absolute_path, true);
            }
            Some(ToolOutput::ApplyPatch(ApplyPatchOutput::Success { files, .. })) => {
                for file in files {
                    state.write(
                        root,
                        &file.path,
                        file.action != "deleted" && file.move_to.is_none(),
                    );
                    if let Some(dest) = &file.move_to {
                        state.write(root, dest, true);
                    }
                }
            }
            Some(ToolOutput::Bash(bash)) if check_command(&bash.command) => {
                let exit = (!bash.timed_out && bash.signal.is_none()).then_some(bash.exit_code);
                state.record_check(
                    window,
                    &call.call_id,
                    &bash.current_dir,
                    &bash.command,
                    exit,
                );
            }
            Some(ToolOutput::Dynamic(output)) if kind == ToolKind::Execute => {
                if let Some(cmd) =
                    extract_command(&call.parsed_args).filter(|cmd| check_command(cmd))
                {
                    let exit = structured_process_status(&output.value, 0)
                        .and_then(|(exit, _)| exit)
                        .filter(|_| output.value.get("signal").is_none_or(|v| v.is_null()));
                    let cwd = call
                        .parsed_args
                        .get("workdir")
                        .or_else(|| call.parsed_args.get("cwd"))
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default();
                    state.record_check(window, &call.call_id, cwd, cmd, exit);
                } else {
                    state.uncertain();
                }
            }
            Some(ToolOutput::Bash(bash))
                if matches!(
                    bash.command.trim(),
                    "git status" | "git diff" | "git diff --check"
                ) => {}
            _ if kind == ToolKind::Execute => state.uncertain(),
            Some(ToolOutput::ApplyPatch(ApplyPatchOutput::ApplicationError(_))) => {
                state.uncertain()
            }
            _ => {}
        }
    }

    /// Reconcile external changes without holding a borrow across filesystem
    /// or chat-state calls. The existing stop gate remains authoritative.
    pub(super) async fn verification_feedback(&self, allow_repair: bool) -> Option<String> {
        let status = self.turn_report.verification.borrow().status()?;
        let _claim = self.turn_report.claim_for_gate()?;
        if status == Status::Passed {
            let files = self.verification_files().await;
            self.turn_report.verification.borrow_mut().reconcile(files);
        }
        if !allow_repair {
            self.turn_report.verification.borrow_mut().repair_blocked = true;
            return None;
        }
        if self.turn_report.verification.borrow().status() == Some(Status::Passed) {
            return None;
        }
        let answer = self
            .chat_state_handle
            .get_trailing_assistant_report()
            .await?;
        self.turn_report
            .verification
            .borrow_mut()
            .take_repair(&answer)
    }

    pub(super) async fn validate_child_report(
        &self,
        value: &serde_json::Value,
    ) -> Result<(), String> {
        let current = self.verification_files().await;
        let mut state = self.turn_report.verification.borrow_mut();
        state.reconcile(current.clone());
        state.validate_report(value, current.as_ref())
    }

    /// Reuse the existing terminal agent_result field for a revised draft.
    /// A cancelled, forced, or stale completion must never promote a draft.
    pub(super) async fn accepted_answer(&self) -> Option<String> {
        let (revised, guard_claim, recheck) = {
            let state = self.turn_report.verification.borrow();
            if !state.accepted || !state.provisional {
                return None;
            }
            (
                state.revised,
                !state.observe_only && !state.paths.is_empty(),
                state.status() == Some(Status::Passed),
            )
        };
        // The Stop hook itself, or an external writer during the hook, can
        // invalidate a passing result after the repair budget was evaluated.
        if recheck {
            let current = self.verification_files().await;
            self.turn_report
                .verification
                .borrow_mut()
                .reconcile(current);
        }
        let answer = match self.chat_state_handle.get_trailing_assistant_report().await {
            Some(answer) => answer,
            None if revised => String::new(),
            None => return None,
        };
        if guard_claim
            && let Some(status) = self.turn_report.verification.borrow().status()
            && status != Status::Passed
            && claims_verification(&answer)
        {
            return Some(format!(
                "Verification remains incomplete. {}",
                status.reason()
            ));
        }
        Some(answer)
    }

    pub(crate) async fn append_recovery_context(
        &self,
        history: &mut Vec<super::ConversationItem>,
    ) -> TodoState {
        use xai_grok_tools::types::resources::State;
        let active = self
            .tool_bridge_handle()
            .read_resource::<State<TodoState>>()
            .await
            .map(|s| s.0.into_active())
            .unwrap_or_default();
        if let Some(text) = self.turn_report.verification.borrow().reminder(&active) {
            let tag = self.reminder_wrapper_tag();
            history.push(super::ConversationItem::system_reminder(format!(
                "<{tag}>\n{text}\n</{tag}>"
            )));
        }
        active
    }
}
