//! Rewind concern for `SessionActor`: rewind points, cross-compaction
//! replay detection, and `handle_rewind`.

use super::*;

impl SessionActor {
    pub(super) async fn close_rewind_window(&self) {
        let mut state = self.state.lock().await;
        state.rewindable = false;
    }

    /// Returns the `prompt_index → num_file_snapshots` map from the on-disk
    /// snapshot index (independent of the chat-state prompt index). The bridge
    /// joins these onto the server's rewind points.
    pub(super) async fn rewind_file_counts(&self) -> std::collections::HashMap<usize, usize> {
        self.file_state_tracker
            .get_rewind_point_metas()
            .await
            .into_iter()
            .map(|m| (m.prompt_index, m.num_file_snapshots))
            .collect()
    }

    /// Get available rewind points for this session.
    ///
    /// Every prompt is a checkpoint — the list always contains `[0, 1, ..., N-1]`
    /// where N is the current prompt_index. File snapshots may or may not exist
    /// for each checkpoint (indicated by `has_file_changes`).
    pub(super) async fn get_rewind_points(&self) -> RewindPointsResponse {
        // Metadata only — don't materialize the (huge) file-content snapshots
        // just to render the picker.
        let file_metas = self.file_state_tracker.get_rewind_point_metas().await;

        // Query prompt state from the chat state actor.
        let snapshot = self.chat_state_handle.snapshot().await;
        let (prompts, current_prompt_index) = match snapshot {
            Some(ref s) => (s.prompt_texts.clone(), s.prompt_index),
            None => (vec![], 0),
        };

        // Build a lookup of which prompt indices have file snapshots.
        let file_meta_map: std::collections::HashMap<
            usize,
            &xai_grok_workspace::session::file_state::RewindPointMeta,
        > = file_metas.iter().map(|m| (m.prompt_index, m)).collect();

        // Generate a rewind point for every prompt 0..current_prompt_index.
        let rewind_points = (0..current_prompt_index)
            .map(|idx| {
                let prompt_preview = prompts
                    .get(idx)
                    .map(String::as_str)
                    .and_then(crate::session::helpers::rewind_preview::rewind_prompt_preview);

                let file_meta = file_meta_map.get(&idx);
                let num_file_snapshots = file_meta.map_or(0, |m| m.num_file_snapshots);
                let created_at = file_meta
                    .map(|m| m.created_at.to_rfc3339())
                    .unwrap_or_default();

                RewindPointInfo {
                    prompt_index: idx,
                    created_at,
                    num_file_snapshots,
                    has_file_changes: num_file_snapshots > 0,
                    prompt_preview,
                }
            })
            .collect();

        RewindPointsResponse { rewind_points }
    }

    /// Load user prompts from `updates.jsonl` in chronological order.
    ///
    /// Each `UserMessageChunk` sequence is merged into a single prompt string.
    /// `RewindMarker` entries truncate the list back to the marker's target so
    /// only prompts from the current timeline are returned.
    ///
    /// Uses [`PromptExtractIterator`] which peeks at the `update.sessionUpdate`
    /// discriminant field without fully deserialising every notification.  This
    /// avoids large `acp::SessionNotification` allocations for the many update
    /// types (tool calls, assistant chunks, etc.) that are irrelevant to prompt
    /// extraction.
    pub(super) fn load_user_prompts_from_updates(
        updates_path: &std::path::Path,
    ) -> std::io::Result<Vec<String>> {
        use crate::session::storage::{PromptExtractIterator, collect_prompts_from_events};

        let Some(mut iter) = PromptExtractIterator::open(updates_path)? else {
            return Ok(vec![]);
        };

        tracing::debug!(
            path = %updates_path.display(),
            "load_user_prompts_from_updates: starting selective scan"
        );

        let prompts = collect_prompts_from_events(iter.by_ref());
        iter.finish()?;

        tracing::debug!(
            prompt_count = prompts.len(),
            "load_user_prompts_from_updates: done"
        );

        Ok(prompts)
    }

    /// A compacted conversation needs checkpoint-aware truncation.
    async fn needs_compaction_replay(&self) -> bool {
        let last = self
            .chat_state_handle
            .snapshot()
            .await
            .and_then(|s| s.last_compaction_prompt_index);
        match last {
            Some(compaction_at) => {
                tracing::info!(
                    compaction_at,
                    "Compaction detected — validating rewind history"
                );
                true
            }
            None => false,
        }
    }

    /// Handle a rewind request with mode support.
    ///
    /// Semantics: "restore state before prompt N ran" — prompts 0..N-1 are kept.
    ///
    /// Modes:
    /// - `All`: roll back both conversation and files (full time-travel)
    /// - `ConversationOnly`: roll back conversation, leave files untouched
    /// - `FilesOnly`: roll back files, leave conversation untouched
    pub(super) async fn handle_rewind(
        &self,
        request: RewindRequest,
    ) -> anyhow::Result<RewindResponse> {
        struct RewindLifecycleDropGuard<'a> {
            session: &'a SessionActor,
            kind: LifecycleMutationKind,
            armed: bool,
        }
        impl<'a> RewindLifecycleDropGuard<'a> {
            fn new(session: &'a SessionActor, kind: LifecycleMutationKind) -> Self {
                Self {
                    session,
                    kind,
                    armed: true,
                }
            }
            fn disarm(&mut self) {
                self.armed = false;
            }
        }
        impl Drop for RewindLifecycleDropGuard<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                if let Ok(mut state) = self.session.state.try_lock()
                    && state.lifecycle_mutation == Some(self.kind)
                {
                    state.lifecycle_mutation = None;
                }
            }
        }

        let target_index = request.target_prompt_index;
        let mode = request.mode;
        let mut lifecycle_guard = if request.force {
            let kind = LifecycleMutationKind::Rewind;
            if let Err(blocked) = self.begin_lifecycle_mutation(kind).await {
                return Ok(RewindResponse {
                    success: false,
                    target_prompt_index: target_index,
                    mode,
                    reverted_files: vec![],
                    clean_files: vec![],
                    conflicts: vec![],
                    prompt_text: None,
                    error: Some(format!("Cannot rewind while {}.", blocked.message())),
                });
            }
            Some(RewindLifecycleDropGuard::new(self, kind))
        } else {
            None
        };

        let result = self.handle_rewind_inner(request).await;

        if let Some(guard) = lifecycle_guard.as_mut() {
            guard.disarm();
            self.end_lifecycle_mutation(LifecycleMutationKind::Rewind)
                .await;
        }

        result
    }

    async fn handle_rewind_inner(&self, request: RewindRequest) -> anyhow::Result<RewindResponse> {
        let target_index = request.target_prompt_index;
        let mode = request.mode;
        let wants_file_revert = matches!(mode, RewindMode::All | RewindMode::FilesOnly);
        let wants_conversation_rewind =
            matches!(mode, RewindMode::All | RewindMode::ConversationOnly);
        let _strip_guard = if request.force && wants_conversation_rewind {
            Some(self.prepare_image_strips_for_rewind().await)
        } else {
            None
        };

        // Validate: target must be less than current prompt_index. FilesOnly
        // reverts the on-disk snapshot index (bounded by `get_rewind_points`,
        // not the conversation), so it is exempt — the chat-state prompt index
        // is empty in bridge mode, where the conversation lives server-side.
        let current_prompt_index = self.chat_state_handle.get_prompt_index().await;
        if mode != RewindMode::FilesOnly && target_index >= current_prompt_index {
            return Ok(RewindResponse {
                success: false,
                target_prompt_index: target_index,
                mode,
                reverted_files: vec![],
                clean_files: vec![],
                conflicts: vec![],
                prompt_text: None,
                error: Some(format!(
                    "Cannot rewind to prompt #{} — current prompt index is {}. \
                     Valid targets: 0..{}",
                    target_index,
                    current_prompt_index,
                    current_prompt_index.saturating_sub(1)
                )),
            });
        }

        // ── Build file revert preview (for All and FilesOnly modes) ─────
        let mut clean_files = Vec::new();
        let mut conflicts = Vec::new();

        // Collect files that would be reverted and detect conflicts.
        // This is read-only — no mutations happen here.
        let mut files_to_revert: std::collections::HashMap<
            xai_grok_workspace::session::file_state::FlexiblePath,
            Option<String>,
        > = std::collections::HashMap::new();

        if wants_file_revert {
            let all_points = self.file_state_tracker.get_rewind_points().await;

            for point in all_points.iter().filter(|p| p.prompt_index >= target_index) {
                for (path, before_snapshot) in &point.file_snapshots {
                    // Only keep the earliest snapshot for each file
                    files_to_revert
                        .entry(path.clone())
                        .or_insert_with(|| before_snapshot.content.clone());
                }
            }

            // Build conflict/clean lists for the preview
            for path in files_to_revert.keys() {
                let current_content = self
                    .tool_context
                    .fs
                    .try_read_to_string(path)
                    .await
                    .unwrap_or(None);

                // Find the latest after_snapshot for this file (what the agent
                // most recently left it as) for conflict detection.
                let after_content = all_points
                    .iter()
                    .rev()
                    .find_map(|p| p.after_snapshots.get(path))
                    .and_then(|s| s.content.clone());

                let is_clean = current_content == after_content;

                if is_clean {
                    clean_files.push(path.to_string());
                } else {
                    let conflict_type = if current_content.is_none() && after_content.is_some() {
                        "deleted_externally"
                    } else if current_content.is_some() && after_content.is_none() {
                        "created_externally"
                    } else {
                        "modified_externally"
                    };
                    conflicts.push(RewindConflictInfo {
                        path: path.to_string(),
                        conflict_type: conflict_type.to_string(),
                    });
                }
            }
        }

        // ── Preview mode (force=false): pure dry run, no mutations ────
        // Return what WOULD happen so the TUI can show a confirmation
        // modal. Nothing is written, deleted, or truncated.
        if !request.force {
            let error = if !conflicts.is_empty() {
                Some("External modifications detected. Confirm to revert anyway.".to_string())
            } else {
                None
            };
            return Ok(RewindResponse {
                success: false,
                target_prompt_index: target_index,
                mode,
                reverted_files: vec![],
                clean_files,
                conflicts,
                prompt_text: None,
                error,
            });
        }

        // ── Commit mode (force=true): execute the rewind ─────────────

        // Execute conversation rewind
        let mut prompt_text: Option<String> = None;
        let mut prepared_conversation = None;
        let mut replay_compaction_marker: Option<Option<usize>> = None;
        if wants_conversation_rewind {
            let session_dir = crate::session::persistence::session_dir(&self.session_info);
            let updates_path = session_dir.join("updates.jsonl");

            if let Some(snap) = self.chat_state_handle.snapshot().await {
                prompt_text = snap.prompt_texts.get(target_index).cloned();
            }

            // Check cross-compaction before rewinding.
            let needs_replay = self.needs_compaction_replay().await;

            // Get conversation from the chat state actor for truncation logic.
            let mut conversation = self.chat_state_handle.get_conversation().await;

            if needs_replay {
                // Flush pending persistence messages so updates.jsonl and any
                // recently written compaction checkpoint artifacts are durable
                // on disk before reading them for replay.
                let (respond_to, ack) = tokio::sync::oneshot::channel();
                if self
                    .notifications
                    .persistence_tx
                    .send(PersistenceMsg::FlushAndAck { respond_to })
                    .is_ok()
                {
                    let flush_outcome =
                        tokio::time::timeout(std::time::Duration::from_secs(30), ack).await;
                    let flush_err = match flush_outcome {
                        Ok(Ok(Ok(()))) => None,
                        Ok(Ok(Err(e))) => Some(format!("persistence flush failed: {e}")),
                        Ok(Err(_)) => Some("persistence flush was interrupted".to_string()),
                        Err(_) => Some("persistence flush timed out".to_string()),
                    };
                    if let Some(detail) = flush_err {
                        tracing::warn!(
                            target_index,
                            detail = %detail,
                            "Persistence flush failed before cross-compaction rewind — aborting"
                        );
                        return Ok(RewindResponse {
                            success: false,
                            target_prompt_index: target_index,
                            mode,
                            reverted_files: vec![],
                            clean_files: vec![],
                            conflicts: vec![],
                            prompt_text: None,
                            error: Some(format!(
                                "Cannot rewind to prompt #{target_index} — failed to flush pending session state ({detail})."
                            )),
                        });
                    }
                }

                // The ACP transcript is a presentation stream, not the exact
                // model-facing conversation. Only truncate the current rich
                // history when its retained checkpoint is an exact prefix.
                let replay_updates = updates_path.clone();
                let replay_session_dir = session_dir.clone();
                let replay_target = target_index;
                let replay_result = tokio::task::spawn_blocking(move || {
                    let marker = crate::session::storage::jsonl::rewind_exact_checkpoint_chat(
                        &replay_updates,
                        &replay_session_dir,
                        &mut conversation,
                        replay_target,
                    )?;
                    Ok::<_, std::io::Error>((conversation, marker))
                })
                .await
                .map_err(|e| anyhow::anyhow!("spawn_blocking panicked: {e}"))?;
                match replay_result {
                    Ok((restored, marker)) => {
                        conversation = restored;
                        replay_compaction_marker = Some(marker);
                    }
                    Err(e) => {
                        tracing::warn!(
                            ?e,
                            target_index,
                            "Compacted history unavailable — rewind aborted"
                        );
                        return Ok(RewindResponse {
                            success: false,
                            target_prompt_index: target_index,
                            mode,
                            reverted_files: vec![],
                            clean_files: vec![],
                            conflicts: vec![],
                            prompt_text: None,
                            error: Some(format!(
                                "Cannot rewind to prompt #{} — compaction checkpoint data is unavailable ({e}). Try rewinding to a prompt after the compaction point instead.",
                                target_index
                            )),
                        });
                    }
                }
            } else {
                // Standard rewind: truncate in-memory conversation. "Rewind
                // to N" = restore state before prompt N ran, keeping 0..N-1;
                // target 0 keeps only the session preamble.
                let keep_count = conversation_truncate_for_prompt(&conversation, target_index);
                conversation.truncate(keep_count);
            }

            prepared_conversation = Some(conversation);
        }

        // Reset the persistent Code Mode runtime BEFORE mutating files or
        // conversation, and across ALL rewind modes (including FilesOnly) so
        // cached JS state/handles never survive a workspace or timeline rollback.
        if (wants_file_revert || wants_conversation_rewind)
            && let Err(error) = self.rebuild_spec.code_mode_runtime.reset().await
        {
            tracing::warn!(
                error = %error,
                target_index,
                ?mode,
                "Failed to reset Code Mode runtime during rewind — aborting before mutations"
            );
            return Ok(RewindResponse {
                success: false,
                target_prompt_index: target_index,
                mode,
                reverted_files: vec![],
                clean_files: vec![],
                conflicts: vec![],
                prompt_text: None,
                error: Some(format!(
                    "Cannot rewind to prompt #{target_index} — failed to reset Code Mode runtime ({error})."
                )),
            });
        }

        // Replay is validated before the first file mutation. A failed
        // checkpoint must leave both files and the conversation untouched.
        // Execute file revert
        let mut reverted_files = Vec::new();
        if wants_file_revert {
            for (rel_path, content) in files_to_revert {
                let result = match &content {
                    Some(data) => {
                        self.tool_context
                            .fs
                            .write_file(&rel_path, data.as_bytes())
                            .await
                    }
                    None => match self.tool_context.fs.exists(&rel_path).await {
                        Ok(true) => self.tool_context.fs.delete_file(&rel_path).await,
                        Ok(false) => Ok(()),
                        Err(error) => Err(error),
                    },
                };
                if let Err(error) = result {
                    tracing::warn!(?error, path = %rel_path, "Failed to revert file during rewind");
                    // Some files may already be restored. Report that partial
                    // result while preserving conversation and every snapshot
                    // so the user can correct the failure and retry.
                    return Ok(RewindResponse {
                        success: false,
                        target_prompt_index: target_index,
                        mode,
                        reverted_files,
                        clean_files: vec![],
                        conflicts: vec![],
                        prompt_text: None,
                        error: Some(format!(
                            "Could not revert {rel_path}: {error}. Earlier files may already have been restored; retry after resolving the error."
                        )),
                    });
                }
                reverted_files.push(rel_path.to_string());
            }
        }

        if let Some(conversation) = prepared_conversation {
            // Store for edit-and-retry detection only after validation.
            if let Ok(mut pending) = self.rewind_pending_prompt.lock() {
                *pending = prompt_text.clone();
            }

            // Cancel in-flight requests/strips before mutating history.
            self.cancel_active_sampling_requests();
            self.cancel_pending_image_strips_for_rewind();

            // Append RewindMarker to updates.jsonl BEFORE committing the
            // rewritten chat_history.jsonl so a crash between the two can never
            // leave chat_history rewound without its corresponding marker.
            self.persist_xai_update_only(XaiSessionUpdate::RewindMarker {
                target_prompt_index: target_index,
                created_at: chrono::Utc::now().to_rfc3339(),
            });

            // Atomically replace conversation, prompt_index, prompt_texts,
            // last_compaction_prompt_index, token estimate, and persist
            // ReplaceChatHistory in a single ChatState actor command.
            if let Some(mut snap) = self.chat_state_handle.snapshot().await {
                snap.conversation = conversation;
                snap.prompt_index = target_index;
                snap.prompt_texts.truncate(target_index);
                // Cross-compaction rewind recomputes the marker (the rebuilt
                // conversation may have dropped the summary); standard
                // truncation keeps the existing marker.
                let new_marker =
                    replay_compaction_marker.unwrap_or(snap.last_compaction_prompt_index);
                snap.last_compaction_prompt_index = new_marker;
                let _ = self.chat_state_handle.commit_rewind_snapshot(snap).await;
            }
            self.recap_epoch.set(self.recap_epoch.get().wrapping_add(1));
            let _ = self
                .notifications
                .persistence_tx
                .send(PersistenceMsg::LastRecap(None));
            self.rearm_failed_server_announcements().await;

            // Conversation shrank — clear budget-based (size/schema) and stale
            // per-turn suppression so compaction can run against the smaller context.
            // Account/credential-state suppression (credit/auth → SUPPRESS_UNTIL_SUCCESS
            // or SUPPRESS_AUTH) isn't budget-related, so it persists until recovery.
            let current_suppression = self
                .compaction
                .auto_compact_suppressed
                .load(std::sync::atomic::Ordering::Relaxed);
            if !matches!(
                current_suppression,
                crate::session::compaction_config::SUPPRESS_UNTIL_SUCCESS
                    | crate::session::compaction_config::SUPPRESS_AUTH
            ) {
                self.compaction.auto_compact_suppressed.store(
                    crate::session::compaction_config::SUPPRESS_NONE,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }

            // The summary describes turns the rewind just removed; an
            // in-flight generation would re-persist one for them.
            self.abort_turn_summary();
            self.abort_title_refresh();
            let _ = self
                .notifications
                .persistence_tx
                .send(PersistenceMsg::LastTurnSummary(None));

            let session_dir = crate::session::persistence::session_dir(&self.session_info);
            if !crate::session::persistence::title_is_manual_in_dir(&session_dir) {
                let post_rewind_turns = crate::session::helpers::session_recap::main_turn_count(
                    &self.chat_state_handle.get_conversation().await,
                );
                let checkpoint = crate::session::helpers::session_summary::checkpoints_reached(
                    post_rewind_turns,
                );
                self.next_title_refresh_idx.set(checkpoint);
                crate::session::helpers::session_summary::save_title_refresh_watermark(
                    &session_dir,
                    checkpoint,
                );
            }
        }

        // Update the file state tracker to reflect the rewind.
        if wants_file_revert {
            // All/FilesOnly: files were reverted, snapshots are stale — truncate.
            self.file_state_tracker.truncate_from(target_index).await;
            let _ = self
                .notifications
                .persistence_tx
                .send(PersistenceMsg::TruncateRewindPoints {
                    from_index: target_index,
                });
        } else if wants_conversation_rewind {
            // ConversationOnly: files are untouched but the conversation is rewound.
            self.merge_rewind_tracker_from(target_index).await;
        }

        if wants_file_revert || wants_conversation_rewind {
            crate::session::memory::experience_ledger::truncate_from_turn(
                self.memory.experience_run_id(),
                target_index as u64,
            );
        }

        self.signals_handle().mark_reverted();
        self.emit_status_snapshot_detached();

        Ok(RewindResponse {
            success: true,
            target_prompt_index: target_index,
            mode,
            reverted_files,
            clean_files: vec![],
            conflicts,
            prompt_text,
            error: None,
        })
    }

    /// `ConversationOnly` rewind-tracker bookkeeping: merge the discarded
    /// prompts' file effects (`>= target_index`) into the previous rewind point
    /// so that (a) `/rewind 0` can still undo all file changes, and (b) a new
    /// prompt at `target_index` gets a fresh rewind point whose before-snapshots
    /// reflect current disk state. Files and the conversation are left untouched.
    ///
    /// Updates the in-memory tracker, then persists via a disk-authoritative
    /// merge so a lazily-unloaded or partial tracker can't truncate history off
    /// disk. No normalize_to_relative needed: per-turn persistence already
    /// normalized the on-disk points (turn.rs, before PersistenceMsg::RewindPoint).
    ///
    /// Shared by local `handle_rewind` (ConversationOnly) and the bridge-mode
    /// ConversationOnly path, whose conversation rewind lands server-side
    /// (SessionCommand::ReconcileRewindTracker).
    pub(super) async fn merge_rewind_tracker_from(&self, target_index: usize) {
        self.file_state_tracker
            .merge_and_remove_from(target_index)
            .await;
        let _ = self
            .notifications
            .persistence_tx
            .send(PersistenceMsg::MergeRewindPointsFrom { target_index });
    }

    /// Out-of-band history repair (`x.ai/session/repair`) for a resident
    /// session: run `xai_chat_state::compaction_utils::repair_history` inside
    /// the chat-state actor, then flush persistence so `chat_history.jsonl`
    /// is rewritten on disk before the caller sees success.
    ///
    /// Refused while a turn is in flight (in-flight tool calls legitimately
    /// await their results). The refusal is enforced inside the chat-state
    /// actor's command handler — see `ChatStateCommand::RepairHistory` for
    /// why a caller-side check alone would race turn start; the check below
    /// is just a fast path.
    pub(super) async fn handle_repair_history(
        &self,
        dry_run: bool,
    ) -> anyhow::Result<xai_chat_state::compaction_utils::HistoryRepairReport> {
        // Per-session flag — NOT `tool_context.is_turn_active`, which is the
        // agent-wide coordinator flag shared by all sessions (using it would
        // refuse repair of an idle session while any other session runs a
        // turn, and another session's turn end could clear it mid-turn).
        let turn_flag = self.session_turn_active.clone();
        if turn_flag.load(std::sync::atomic::Ordering::SeqCst) {
            anyhow::bail!(xai_chat_state::commands::RepairHistoryBlocked);
        }

        let report = self
            .chat_state_handle
            .repair_history(dry_run, Some(turn_flag))
            .await
            .ok_or_else(|| anyhow::anyhow!("chat-state actor unavailable"))?
            .map_err(anyhow::Error::new)?;

        if report.changed() && !dry_run {
            // Flush barrier: success must mean the rewrite is on disk.
            let (flush_tx, flush_rx) = tokio::sync::oneshot::channel();
            if self
                .notifications
                .persistence_tx
                .send(PersistenceMsg::FlushAndAck {
                    respond_to: flush_tx,
                })
                .is_err()
                || !matches!(flush_rx.await, Ok(Ok(())))
            {
                anyhow::bail!("history repaired in memory but the persistence flush failed");
            }
            tracing::warn!(
                session_id = %self.session_info.id.0,
                duplicates_removed = report.duplicates_removed,
                stripped_tool_result_ids = ?report.stripped_tool_result_ids,
                synthetic_results_inserted = report.synthetic_results_inserted,
                "session history repaired"
            );
        }

        Ok(report)
    }
}

#[cfg(test)]
mod inv_stor_rewind_tests {
    use super::*;
    use crate::session::acp_session::support::*;
    use std::sync::atomic::Ordering;
    use tokio::sync::mpsc;

    #[tokio::test(flavor = "current_thread")]
    async fn inv_stor_36_rewind_rejected_while_turn_or_lifecycle_mutation_active() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let (gateway_tx, _gateway_rx) = mpsc::unbounded_channel();
                let (persistence_tx, persistence_rx) = mpsc::unbounded_channel();
                spawn_persistence_ack_drainer(persistence_rx);
                let actor = create_test_actor(0, 200_000, 80, gateway_tx, persistence_tx).await;

                // Seed two turns so prompt_index == 2.
                actor.chat_state_handle.replace_conversation(vec![
                    ConversationItem::system("sys"),
                    ConversationItem::user("p0"),
                    ConversationItem::assistant("a0"),
                    ConversationItem::user("p1"),
                    ConversationItem::assistant("a1"),
                ]);
                let mut snap = actor.chat_state_handle.snapshot().await.unwrap();
                snap.prompt_index = 2;
                snap.prompt_texts = vec!["p0".into(), "p1".into()];
                actor.chat_state_handle.restore_snapshot(snap);

                // 1) Active turn rejects committed rewind.
                actor.session_turn_active.store(true, Ordering::Release);
                let resp = actor
                    .handle_rewind(RewindRequest {
                        target_prompt_index: 1,
                        force: true,
                        mode: RewindMode::ConversationOnly,
                    })
                    .await
                    .unwrap();
                assert!(!resp.success, "rewind must fail while a turn is active");
                assert!(
                    resp.error
                        .as_deref()
                        .is_some_and(|e| e.contains("Cannot rewind while")),
                    "unexpected error: {:?}",
                    resp.error
                );
                actor.session_turn_active.store(false, Ordering::Release);

                // 2) Active lifecycle mutation (e.g. detached /compact) rejects committed rewind.
                actor
                    .begin_lifecycle_mutation(LifecycleMutationKind::ManualCompaction)
                    .await
                    .unwrap();
                let resp2 = actor
                    .handle_rewind(RewindRequest {
                        target_prompt_index: 1,
                        force: true,
                        mode: RewindMode::ConversationOnly,
                    })
                    .await
                    .unwrap();
                assert!(
                    !resp2.success,
                    "rewind must fail while manual compaction is in progress"
                );
                actor
                    .end_lifecycle_mutation(LifecycleMutationKind::ManualCompaction)
                    .await;

                // 3) Once idle, rewind succeeds and releases the lifecycle mutation gate.
                let resp3 = actor
                    .handle_rewind(RewindRequest {
                        target_prompt_index: 1,
                        force: true,
                        mode: RewindMode::ConversationOnly,
                    })
                    .await
                    .unwrap();
                assert!(resp3.success, "idle rewind must succeed: {:?}", resp3.error);
                assert!(
                    actor.state.lock().await.lifecycle_mutation.is_none(),
                    "rewind must release lifecycle_mutation gate on exit"
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn inv_stor_37_rewind_preserves_suppress_auth_and_commits_atomically() {
        use std::sync::Mutex as StdMutex;

        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let (gateway_tx, _gateway_rx) = mpsc::unbounded_channel();
                let (persistence_tx, mut persistence_rx) = mpsc::unbounded_channel();
                let events = Arc::new(StdMutex::new(Vec::<&'static str>::new()));
                let events_task = Arc::clone(&events);
                let drainer = tokio::task::spawn_local(async move {
                    while let Some(msg) = persistence_rx.recv().await {
                        match msg {
                            PersistenceMsg::FlushAndAck { respond_to } => {
                                events_task.lock().unwrap().push("flush");
                                let _ = respond_to.send(Ok(()));
                            }
                            PersistenceMsg::Update(
                                crate::session::storage::SessionUpdate::Xai(notif),
                            ) if matches!(notif.update, XaiSessionUpdate::RewindMarker { .. }) => {
                                events_task.lock().unwrap().push("rewind_marker");
                            }
                            _ => {}
                        }
                    }
                });

                let actor = create_test_actor(0, 200_000, 80, gateway_tx, persistence_tx).await;
                actor.chat_state_handle.replace_conversation(vec![
                    ConversationItem::system("sys"),
                    ConversationItem::user("<user_info>test</user_info>"),
                    ConversationItem::user("p0"),
                    ConversationItem::assistant("a0"),
                    ConversationItem::user("p1"),
                    ConversationItem::assistant("a1"),
                ]);
                let mut snap = actor.chat_state_handle.snapshot().await.unwrap();
                snap.prompt_index = 2;
                snap.prompt_texts = vec!["p0".into(), "p1".into()];
                actor.chat_state_handle.restore_snapshot(snap);

                // Set SUPPRESS_AUTH before rewind; rewind must preserve it.
                actor.compaction.auto_compact_suppressed.store(
                    crate::session::compaction_config::SUPPRESS_AUTH,
                    Ordering::Relaxed,
                );

                let resp = actor
                    .handle_rewind(RewindRequest {
                        target_prompt_index: 1,
                        force: true,
                        mode: RewindMode::ConversationOnly,
                    })
                    .await
                    .unwrap();
                assert!(resp.success, "rewind failed: {:?}", resp.error);
                assert_eq!(
                    actor
                        .compaction
                        .auto_compact_suppressed
                        .load(Ordering::Relaxed),
                    crate::session::compaction_config::SUPPRESS_AUTH,
                    "SUPPRESS_AUTH must survive rewind"
                );
                let post_snap = actor.chat_state_handle.snapshot().await.unwrap();
                assert_eq!(post_snap.prompt_index, 1);
                assert_eq!(post_snap.prompt_texts, vec!["p0".to_string()]);
                assert_eq!(post_snap.conversation.len(), 4);
                drop(actor);
                let _ = drainer.await;
                assert!(events.lock().unwrap().contains(&"rewind_marker"));
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn inv_cm_08_files_only_rewind_resets_code_mode_runtime_generation() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let (gateway_tx, _gateway_rx) = mpsc::unbounded_channel();
                let (persistence_tx, persistence_rx) = mpsc::unbounded_channel();
                spawn_persistence_ack_drainer(persistence_rx);
                let actor = create_test_actor(0, 200_000, 80, gateway_tx, persistence_tx).await;

                let gen_before = actor.rebuild_spec.code_mode_runtime.generation();
                let resp = actor
                    .handle_rewind(RewindRequest {
                        target_prompt_index: 0,
                        force: true,
                        mode: RewindMode::FilesOnly,
                    })
                    .await
                    .unwrap();
                assert!(
                    resp.success,
                    "FilesOnly rewind must succeed: {:?}",
                    resp.error
                );
                let gen_after = actor.rebuild_spec.code_mode_runtime.generation();
                assert_eq!(
                    gen_after,
                    gen_before + 1,
                    "FilesOnly rewind must reset Code Mode runtime generation"
                );
            })
            .await;
    }
}
