//! Turn-completion concern for `SessionActor`: completion handling
//! and turn-error classification.

use super::turn_end_hooks::{cancel_details, cancel_reason_for_completion};
use super::*;

fn completion_cancel_trigger(result: &PromptTurnResult) -> Option<&str> {
    match result.as_ref().ok()?.completion_kind {
        PromptCompletionKind::Cancelled {
            context: Some(ref ctx),
            ..
        } => ctx.trigger.as_deref(),
        _ => None,
    }
}

impl SessionActor {
    /// Emit a cosmetic `Plan` update at turn end to clear stale spinners.
    ///
    /// When the model produces its final text response without a cleanup
    /// `todo_write` call, any remaining `in_progress` items leave stale
    /// spinners in the UI.
    ///
    /// This method **does not mutate** the underlying `TodoState` — the
    /// persisted resource state and the model's view of the todo list
    /// are unchanged.  It only emits a transient (non-persisted) `Plan`
    /// notification where `in_progress` entries are mapped to `completed`
    /// for display.
    ///
    /// Uses the canonical `plan_entry_from_todo_item` helper to preserve
    /// cancelled metadata, priorities, and other semantics.
    ///
    /// No-op if no `in_progress` items exist.
    pub(super) async fn emit_turn_end_plan_cleanup(&self) {
        use crate::tools::todo::{TodoState, TodoStatus, plan_entry_from_todo_item};
        use xai_grok_tools::types::resources::State;

        // Read the current TodoState (no mutation).
        let (entries, stale_count) = {
            let res = self
                .agent
                .borrow()
                .tool_bridge()
                .read_resource::<State<TodoState>>()
                .await;
            let Some(state) = res else {
                return; // No todo state at all.
            };

            let stale_count = state
                .0
                .todo_items()
                .filter(|t| t.status == TodoStatus::InProgress)
                .count();
            if stale_count == 0 {
                return;
            }

            // Build plan entries with in_progress → completed for display.
            // Uses the canonical `plan_entry_from_todo_item` helper to
            // preserve cancelled metadata, priority, and other semantics.
            let entries: Vec<_> = state
                .0
                .todo_items()
                .map(|item| {
                    let mut entry = plan_entry_from_todo_item(item.clone());
                    if item.status == TodoStatus::InProgress {
                        entry.status = acp::PlanEntryStatus::Completed;
                    }
                    entry
                })
                .collect();

            (entries, stale_count)
        };

        tracing::info!(
            stale_count,
            "emitting transient turn-end Plan cleanup — in_progress shown as completed"
        );

        // Use transient notification — this is a cosmetic UI update that
        // must NOT be persisted or replayed on session reload.  The real
        // TodoState in Resources is the source of truth.
        let notification = acp::SessionNotification::new(
            self.session_info.id.clone(),
            acp::SessionUpdate::Plan(acp::Plan::new(entries)),
        );
        self.emit_transient_notification(notification);
    }

    /// Emit `x.ai/git_head_changed` after an edit/shell command that may have
    /// moved HEAD (e.g. `git checkout`, `git commit`), so clients update their
    /// status bar and changes panel immediately rather than waiting for the
    /// debounced fs-watch refresh.
    pub(super) async fn maybe_notify_git_branch(&self) {
        if !self.git_head_enabled {
            return;
        }
        let cwd = self.tool_context.cwd.as_path();

        // `get_worktree_info` doubles as the "in a git repo?" probe (None when not).
        let (worktree_info, branch, commit) = tokio::join!(
            xai_grok_workspace::session::git::get_worktree_info(cwd),
            xai_grok_workspace::session::git::get_branch(cwd),
            xai_grok_workspace::session::git::get_current_commit(cwd),
        );
        let Some((is_worktree, main_repo)) = worktree_info else {
            return;
        };

        let dedup_key = git_head_dedup_key(
            branch.as_deref(),
            is_worktree,
            main_repo.as_deref(),
            commit.as_deref(),
        );
        {
            let mut last = self.last_reported_branch.lock();
            if last.as_deref() == Some(&dedup_key) {
                return;
            }
            *last = Some(dedup_key);
        }

        let params = xai_grok_workspace::session::git::GitHeadChanged {
            session_id: self.session_info.id.0.to_string(),
            branch,
            is_worktree,
            main_repo,
        };
        if let Ok(raw) = serde_json::value::to_raw_value(&params) {
            let notification = acp::ExtNotification::new("x.ai/git_head_changed", raw.into());
            self.notifications
                .gateway
                .forward_fire_and_forget(notification);
        }
    }

    /// Live subagents and sticky usage-not-applied. `None` if the query failed.
    pub(super) async fn outstanding_reply_for_prompt(
        &self,
        prompt_id: &str,
    ) -> Option<xai_grok_tools::implementations::grok_build::task::types::SubagentOutstandingReply>
    {
        let Some(tx) = &self.tool_context.subagent_event_tx else {
            return Some(Default::default());
        };
        use xai_grok_tools::implementations::grok_build::task::types::{
            SubagentEvent, SubagentOutstandingRequest,
        };
        let (respond_to, rx) = tokio::sync::oneshot::channel();
        if tx
            .send(SubagentEvent::Outstanding(SubagentOutstandingRequest {
                parent_session_id: self.session_id_string(),
                prompt_id: prompt_id.to_string(),
                respond_to,
            }))
            .is_err()
        {
            return None;
        }
        rx.await.ok()
    }

    /// Report-level incomplete (error-path attach, tests). Same OR as
    /// [`super::turn::UsageDrainOutcome::report_incomplete`].
    pub(super) fn usage_incomplete_from_reply(
        reply: Option<
            &xai_grok_tools::implementations::grok_build::task::types::SubagentOutstandingReply,
        >,
    ) -> bool {
        super::turn::UsageDrainOutcome::from_outstanding_reply(reply).report_incomplete()
    }

    pub(super) fn clear_subagent_usage_not_applied(&self, prompt_id: &str) {
        let Some(tx) = &self.tool_context.subagent_event_tx else {
            return;
        };
        use xai_grok_tools::implementations::grok_build::task::types::{
            SubagentClearUsageNotAppliedRequest, SubagentEvent,
        };
        let _ = tx.send(SubagentEvent::ClearUsageNotApplied(
            SubagentClearUsageNotAppliedRequest {
                parent_session_id: self.session_id_string(),
                prompt_id: prompt_id.to_string(),
            },
        ));
    }

    /// Returns whether this handler OWNED the completion (it matched and
    /// dequeued the front prompt). `false` means a stale completion for a
    /// turn another path (e.g. Cancel) already finalized — callers must not
    /// treat it as a turn ending now.
    pub(super) async fn handle_completion(
        &self,
        prompt_id: String,
        epoch: TurnEpoch,
        task_identity: &TaskIdentity,
        result: PromptTurnResult,
        elapsed_ms: Option<u64>,
    ) -> bool {
        let Some(mut lease) =
            self.state
                .lock()
                .await
                .claim_task_finalization(&prompt_id, epoch, task_identity)
        else {
            tracing::warn!(%prompt_id, "dropping stale turn completion");
            return false;
        };
        let result = result.map(|mut ok| {
            ok.tool_overrides = self.effective_tool_overrides();
            ok
        });
        let should_flush_reminders = self
            .current_prompt_id
            .lock()
            .expect("current_prompt_id mutex poisoned")
            .as_deref()
            .is_none_or(|current| current == prompt_id);
        if should_flush_reminders {
            self.flush_pending_skill_reminders().await;
        }

        // Read before the lock: the report below runs under it and cannot await.
        let last_assistant_message = match result.as_ref().ok() {
            Some(ok) if cancel_reason_for_completion(&ok.completion_kind).is_some() => {
                self.last_assistant_message_for_cancel().await
            }
            _ => None,
        };
        let mut state = self.state.lock().await;
        // True only when this completion matched the front prompt and dequeued
        // it. The unknown-prompt branch below must NOT emit a terminal: a turn
        // the Cancel path already finalized can leave a stale completion here.
        let mut owned_completion = false;
        let mut broadcast_queue = false;
        let mut pending_respond_to = None;
        if state
            .pending_inputs
            .front()
            .is_some_and(|input| input.prompt_id == prompt_id)
        {
            let Some(input) = state.pending_inputs.pop_front() else {
                return false;
            };
            owned_completion = true;
            pending_respond_to = Some(input.respond_to);
            // The completed prompt left the queue; re-broadcast (below, after
            // `running_task` clears so the wire's `running_prompt_id` doesn't
            // advertise the finished turn) the authoritative queue.
            broadcast_queue = input.queue_meta.is_some();
        } else {
            tracing::warn!("Received completion for unknown prompt: {prompt_id}");
            xai_grok_telemetry::unified_log::warn(
                "shell.turn.stale_completion_dropped",
                Some(self.session_info.id.0.as_ref()),
                Some(serde_json::json!({
                    "prompt_id": prompt_id,
                    "running_prompt_id": state.running_prompt_id(),
                })),
            );
        }
        // Owned (dequeued at the front) only: the unknown-prompt branch above is a stale
        // completion the Cancel path already finalized, and `RemovedFromQueue` never ran.
        let finalizes_turn = owned_completion
            && !matches!(
                result,
                Ok(PromptTurnOk {
                    completion_kind: PromptCompletionKind::RemovedFromQueue,
                    ..
                })
            );
        // Under the lock that promotion needs and before the task is cleared, so this
        // completion's turn is still the current one.
        if finalizes_turn
            && let Ok(ok) = &result
            && let Some(reason) = cancel_reason_for_completion(&ok.completion_kind)
        {
            self.report_turn_end(
                &prompt_id,
                TurnEnd::Cancelled {
                    reason,
                    trigger: completion_cancel_trigger(&result).map(str::to_string),
                    reason_details: cancel_details(&ok.completion_kind),
                    last_assistant_message,
                },
            );
        }
        let held_rows = (finalizes_turn
            && state.hook_block_held()
            && !state.pending_inputs.is_empty()
            && matches!(
                &result,
                Ok(PromptTurnOk {
                    completion_kind: PromptCompletionKind::Cancelled {
                        category: Some(crate::session::events::CancellationCategory::HookDenied),
                        ..
                    },
                    ..
                })
            ))
        .then_some(state.pending_inputs.len());
        if broadcast_queue {
            self.broadcast_queue_changed(&state);
        }
        // Note: Auto-compact is now handled inline during process_conversation_turn,
        // so we no longer need to queue it here after turn completion.

        // If the user toggled plan mode off while this turn was in-flight
        // (state == ExitPending), complete the deferred exit now that the
        // turn is finished. The next handle_prompt() will inject the exit
        // reminder via has_pending_exit_reminder().
        {
            let mut tracker = self.plan_mode.lock();
            let transitioned =
                tracker.state() == crate::session::plan_mode::PlanModeState::ExitPending;
            tracker.complete_deferred_exit();
            drop(tracker);
            if transitioned {
                self.persist_plan_mode_state();
            }
        }
        // Drop the state guard before the async emit so the persist/broadcast
        // fork doesn't run under the state lock.
        drop(state);

        if let Some(held_rows) = held_rows {
            self.send_hook_annotation(&format!("{held_rows} queued prompt(s) on hold after the block. Edit or remove them, or send a prompt to resume.")).await;
        }

        // Durable twin of the fire-and-forget `prompt_complete` (emitted from
        // `MvpAgent::prompt`): publish the turn's terminal on the persisted +
        // replayed `_x.ai/session/update` rail so a viewer that re-attaches
        // mid-turn finalizes from replay instead of stranding on "Waiting…".
        // The caller flushed the replay buffer first, so this lands strictly
        // after the turn's last `session/update` delta.
        if finalizes_turn {
            let mapped = result
                .as_ref()
                .map(|ok| ok.stop_reason)
                .map_err(Clone::clone);
            let usage = match &result {
                Ok(ok) => ok.usage.clone(),
                Err(err) => {
                    if let Some(u) = crate::sampling::error::prompt_usage_from_error(err) {
                        Some(u)
                    } else {
                        self.error_path_usage_fallback(&prompt_id).await
                    }
                }
            };
            self.emit_turn_completed(
                prompt_id.clone(),
                &mapped,
                usage,
                completion_cancel_trigger(&result),
                result
                    .as_ref()
                    .ok()
                    .and_then(|ok| ok.completion_kind.cancellation_category_meta())
                    .as_deref(),
                result
                    .as_ref()
                    .ok()
                    .and_then(|ok| ok.completion_kind.cancellation_context_meta()),
                elapsed_ms,
            )
            .await;
        }
        // Only this exact turn may move its late-arriving messages. Keep the
        // lease held until they are queued so a successor cannot consume the
        // old turn's buffers or have its own buffers stolen by a stale result.
        if finalizes_turn {
            self.flush_native_agent_messages();
            if self.flush_stranded_interjections().await > 0 {
                tracing::info!("Flushed stranded interjection(s) into prompt turns");
            }
        }
        if !self.finish_finalization_lease(&mut lease).await {
            tracing::error!(%prompt_id, "turn finalization lease could not be released");
        }
        // Resolve the `session/prompt` caller strictly AFTER `emit_turn_completed`
        // has enqueued `TurnCompleted` on the gateway and the finalization lease
        // is released, preserving causal ordering (INV-CM-17).
        if let Some(respond_to) = pending_respond_to.take() {
            let _ = respond_to.send(result.clone()).ok();
        }
        owned_completion
    }

    /// Emit the durable, replayable `TurnCompleted` terminal — the single
    /// chokepoint shared by the completion (`handle_completion`) and cancel
    /// (`cancel_running_task`) sites. Shares stop reasons and errors with
    /// `prompt_complete`. Only this durable event carries an accepted answer
    /// after a gated turn and the host's verification summary.
    ///
    /// `cancel_trigger` (when `Some`) rides the `_meta` as `cancelTrigger`;
    /// `"send_now"` marks a cancel-and-send end (marker suppressed).
    ///
    /// Both callers queue the turn-end report before this, but the worker can dispatch first,
    /// so the terminal and the report race. The pager handles either order.
    pub(super) async fn emit_turn_completed(
        &self,
        prompt_id: String,
        mapped: &std::result::Result<acp::StopReason, acp::Error>,
        usage: Option<crate::extensions::notification::PromptUsage>,
        cancel_trigger: Option<&str>,
        cancellation_category: Option<&str>,
        cancellation_context: Option<serde_json::Value>,
        elapsed_ms: Option<u64>,
    ) {
        let (stop_reason, mut agent_result, error_kind) =
            crate::sampling::error::prompt_complete_fields(mapped);
        let mut extra = serde_json::Map::new();
        if matches!(mapped, Ok(acp::StopReason::EndTurn)) && cancellation_category.is_none() {
            if let Some(answer) = self.accepted_answer().await {
                agent_result = serde_json::Value::String(answer);
            }
            if let Some(verification) = self.turn_report.verification.borrow().summary() {
                extra.insert("verification".into(), verification);
            }
        }
        if let Some(trigger) = cancel_trigger {
            extra.insert("cancelTrigger".to_owned(), serde_json::json!(trigger));
        }
        if let Some(category) = cancellation_category {
            extra.insert(
                "cancellationCategory".to_owned(),
                serde_json::json!(category),
            );
        }
        if let Some(context) = cancellation_context {
            extra.insert("cancellationContext".to_owned(), context);
        }
        self.send_xai_notification_durable_with_extra_meta(
            crate::session::turn_completion::build_turn_completed(
                prompt_id,
                stop_reason,
                agent_result,
                error_kind,
                usage,
                elapsed_ms,
            ),
            (!extra.is_empty()).then_some(extra),
        )
        .await;
        self.emit_status_snapshot_detached();
    }

    async fn send_xai_notification_durable_with_extra_meta(
        &self,
        update: XaiSessionUpdate,
        extra_meta: Option<serde_json::Map<String, serde_json::Value>>,
    ) {
        self.close_rewind_window().await;
        let mut meta = self.build_notification_meta();
        if let (Some(meta), Some(extra)) = (meta.as_object_mut(), extra_meta) {
            meta.extend(extra);
        }
        let notification = XaiSessionNotification {
            session_id: self.session_info.id.clone(),
            update,
            meta: Some(meta),
        };
        let (respond_to, _) = oneshot::channel();
        let _ = self
            .notifications
            .persistence_tx
            .send(PersistenceMsg::AppendUpdateDurablyAndAck {
                update: SessionUpdate::Xai(Box::new(notification.clone())),
                respond_to,
            });
        if let Ok(params) = serde_json::value::to_raw_value(&notification) {
            self.notifications
                .gateway
                .forward_fire_and_forget(acp::ExtNotification::new(
                    "x.ai/session_notification",
                    params.into(),
                ));
        }
    }

    /// Telemetry error category; delegates to `stop_failure_error_type` so the
    /// two classifications cannot drift.
    pub(super) fn classify_turn_error(err: &acp::Error) -> String {
        use xai_grok_hooks::event::StopFailureKind as K;
        match Self::stop_failure_error_type(err) {
            K::RateLimit => "rate_limit",
            K::AuthenticationFailed => "auth",
            K::InvalidRequest => "invalid_request",
            K::ServerError => "internal",
            K::MaxOutputTokens => "max_tokens",
            K::Unknown => "unknown",
        }
        .to_string()
    }

    /// The `StopFailure` hook input's classified `error`. Structured markers win
    /// over the JSON-RPC code because they are more specific; anything the
    /// runtime cannot distinguish stays `Unknown`.
    pub(super) fn stop_failure_error_type(
        err: &acp::Error,
    ) -> xai_grok_hooks::event::StopFailureKind {
        use xai_grok_hooks::event::StopFailureKind as K;
        if crate::sampling::error::stop_reason_for_turn_error(err) == "MaxTokens" {
            return K::MaxOutputTokens;
        }
        // The data-carried HTTP status discriminates over the JSON-RPC code. 403
        // is content-safety, not auth: it folds into `invalid_request` on the turn
        // path (carries `http_status: 403`) and `server_error` on the setup path
        // (no status, so `-32603` below).
        match crate::sampling::error::http_status_from_error(err) {
            Some(401) => return K::AuthenticationFailed,
            Some(429) | Some(503) | Some(529) => return K::RateLimit,
            Some(s) if (400..500).contains(&s) => return K::InvalidRequest,
            Some(s) if s >= 500 => return K::ServerError,
            _ => {}
        }
        match i32::from(err.code) {
            crate::sampling::error::RATE_LIMITED_ERROR_CODE => K::RateLimit,
            -32000 => K::AuthenticationFailed,
            -32002 | -32600 | -32602 => K::InvalidRequest,
            -32603 => K::ServerError,
            _ => K::Unknown,
        }
    }

    /// Whether a turn error is transient infra worth a goal retry. Keys on the
    /// JSON-RPC code only (unlike `stop_failure_error_type`), so `-32603` counts
    /// as infra.
    pub(super) fn is_infra_turn_error(err: &acp::Error) -> bool {
        matches!(
            i32::from(err.code),
            crate::sampling::error::RATE_LIMITED_ERROR_CODE | -32000 | -32603
        )
    }

    /// `(turn_succeeded, suppress_goal_continuation, infra_pause_message)`.
    /// StationarityEnded is success for the streak but skips GoalSummary re-queue.
    /// `infra_pause_message` is extracted before `handle_completion` consumes `result`.
    pub(super) fn post_turn_goal_degradation_plan(
        result: &PromptTurnResult,
    ) -> (bool, bool, Option<String>) {
        let suppress_goal_continuation = result.as_ref().ok().is_some_and(|ok| {
            matches!(
                ok.completion_kind,
                crate::session::commands::PromptCompletionKind::StationarityEnded
            )
        });
        let turn_cancelled = result.as_ref().ok().is_some_and(|ok| {
            matches!(
                ok.completion_kind,
                crate::session::commands::PromptCompletionKind::Cancelled { .. }
                    | crate::session::commands::PromptCompletionKind::MaxTurnsReached { .. }
            )
        });
        let turn_succeeded = result
            .as_ref()
            .ok()
            .is_some_and(|ok| !turn_cancelled && ok.stop_reason != acp::StopReason::Refusal);
        let infra_pause_message = result
            .as_ref()
            .err()
            .filter(|err| Self::is_infra_turn_error(err))
            .map(Self::format_turn_error_message);
        (
            turn_succeeded,
            suppress_goal_continuation,
            infra_pause_message,
        )
    }

    pub(super) async fn apply_infra_pause_after_turn_err(&self, message: String) -> bool {
        let slash_detail = match message.strip_prefix("Turn failed: ") {
            Some(rest) => rest.to_owned(),
            None => message.clone(),
        };
        let paused = self
            .auto_pause_goal_if_active_with_message(
                crate::session::goal_tracker::GoalPauseReason::Infra,
                message,
            )
            .await;
        if paused {
            self.send_slash_command_output(&format!(
                "Goal paused due to turn error: {slash_detail}. Use /goal resume to retry."
            ))
            .await;
        }
        paused
    }

    /// Extract the best human-readable detail from an infra turn error.
    pub(super) fn turn_error_detail(err: &acp::Error) -> Option<String> {
        err.data
            .as_ref()
            .and_then(crate::sampling::error::error_detail_from_data)
            .or_else(|| {
                if !err.message.is_empty() {
                    Some(err.message.clone())
                } else {
                    None
                }
            })
    }

    pub(super) fn format_turn_error_message(err: &acp::Error) -> String {
        if let Some(detail) = Self::turn_error_detail(err) {
            format!("Turn failed: {detail}")
        } else {
            format!("Turn failed: {}", Self::classify_turn_error(err))
        }
    }

    pub(super) fn classify_install_error(
        err: &xai_grok_agent::plugins::install_registry::InstallError,
    ) -> String {
        crate::plugin::classify_install_error(err)
    }
}

#[cfg(test)]
mod turn_end_ordering_tests {
    use super::*;

    /// Regression (INV-CM-17): `TurnCompleted` must be enqueued on the ACP
    /// gateway strictly before `input.respond_to` resolves the `session/prompt`
    /// caller.
    #[tokio::test(flavor = "current_thread")]
    async fn turn_completed_enqueued_before_prompt_response_resolves() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, mut gateway_rx) = super::super::support::build_actor().await;
                let (tx, mut rx) = tokio::sync::oneshot::channel();
                let mut item = super::super::support::user_item("p-order", "owner");
                item.respond_to = tx;
                let task = super::super::support::running_task_stub("p-order");
                let epoch = task.epoch;
                let identity = task.identity.clone();
                {
                    let mut state = actor.state.lock().await;
                    state.pending_inputs.push_back(item);
                    state.running_task = Some(task);
                }

                // Spawn handle_completion and observe gateway_rx vs rx resolution.
                let actor_clone = Arc::clone(&actor);
                let handle = tokio::task::spawn_local(async move {
                    actor_clone
                        .handle_completion(
                            "p-order".to_string(),
                            epoch,
                            &identity,
                            Ok(PromptTurnOk {
                                stop_reason: acp::StopReason::EndTurn,
                                total_tokens: 10,
                                turn_snapshot: None,
                                completion_kind: PromptCompletionKind::Completed,
                                structured_output: None,
                                usage: None,
                                tool_overrides: Default::default(),
                            }),
                            Some(12),
                        )
                        .await
                });

                // Wait for prompt response to resolve; by that instant,
                // TurnCompleted must ALREADY be present in `gateway_rx`.
                let turn_result = (&mut rx).await.expect("prompt response sent");
                assert!(turn_result.is_ok());
                let mut saw_turn_completed = false;
                while let Ok(msg) = gateway_rx.try_recv() {
                    if let xai_acp_lib::AcpClientMessage::ExtNotification(args) = msg
                        && args.request.method.as_ref() == "x.ai/session_notification"
                        && let Ok(notification) =
                            serde_json::from_str::<serde_json::Value>(args.request.params.get())
                        && notification["update"]["sessionUpdate"] == "turn_completed"
                    {
                        saw_turn_completed = true;
                        break;
                    }
                }
                assert!(
                    saw_turn_completed,
                    "TurnCompleted must already be enqueued on gateway when prompt response resolves"
                );
                assert!(handle.await.unwrap());
            })
            .await;
    }
}
