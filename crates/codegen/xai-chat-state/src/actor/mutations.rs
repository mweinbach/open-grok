//! Mutation handlers for the ChatStateActor.

use std::collections::HashMap;

use xai_grok_sampling_types::{
    ConversationItem, DanglingToolCallReason, dedup_duplicate_tool_results,
    repair_dangling_tool_calls_with, synthetic_dangling_result_text,
};

use super::ChatStateActor;
use crate::events::ChatStateEvent;
use crate::types::ChatStateSnapshot;

/// Static string label for tracing on `ConversationItem` (avoids pulling
/// the `Role` enum into the format string).
fn item_kind_str(item: &ConversationItem) -> &'static str {
    match item {
        ConversationItem::System(_) => "system",
        ConversationItem::User(_) => "user",
        ConversationItem::Assistant(_) => "assistant",
        ConversationItem::ToolResult(_) => "tool_result",
        ConversationItem::CustomToolOutput(_) => "custom_tool_output",
        ConversationItem::BackendToolCall(_) => "backend_tool_call",
        ConversationItem::Reasoning(_) => "reasoning",
    }
}

/// The derived-state matrix for in-place history rewrites: each kind picks
/// its turn-capture handling and persistence flavor here instead of
/// hand-rolling the sequence. Item-count-CHANGING rewrites (compaction,
/// rewind, …) use [`ChatStateActor::replace_conversation`] instead, which
/// also reseeds token totals.
#[derive(Clone, Copy, Debug)]
pub(super) enum HistoryRewrite {
    /// Dedup / dangling-tool-call repair: may add or remove items ahead of
    /// an active capture's boundary → snapshot + rebase. Token totals
    /// untouched.
    IntegrityRepair,
    /// Fresh-input tool-result prune (compaction / model swap): content
    /// shrinks, item count and ordering unchanged → capture offsets stay
    /// valid. Token totals untouched.
    RetainedPrune,
    /// Server-confirmed image strip: parts replaced in place
    /// (`strip_images_by_url`'s invariant), token totals untouched so the
    /// provider-reported total survives. Backup-gated, disk-acked persist.
    ImageStrip,
}

impl ChatStateActor {
    /// Apply `mutate` to the conversation and drive the derived-state matrix
    /// for `kind` (see [`HistoryRewrite`]). Persists only when `mutate`
    /// reports a nonzero change count. Returns that count plus, for the
    /// strip flavor, the disk acknowledgement.
    pub(super) fn rewrite_history(
        &mut self,
        kind: HistoryRewrite,
        mutate: impl FnOnce(&mut Vec<ConversationItem>) -> usize,
    ) -> (
        usize,
        Option<tokio::sync::oneshot::Receiver<std::io::Result<()>>>,
    ) {
        let snapshots_capture = matches!(kind, HistoryRewrite::IntegrityRepair);
        if snapshots_capture {
            self.snapshot_turn_slice();
        }
        let changed = mutate(&mut self.state.conversation);
        let mut disk_ack = None;
        if changed > 0 {
            match kind {
                HistoryRewrite::IntegrityRepair | HistoryRewrite::RetainedPrune => {
                    self.persistence.replace_history(&self.state.conversation);
                }
                HistoryRewrite::ImageStrip => {
                    disk_ack = Some(
                        self.persistence
                            .replace_history_for_strip_and_ack(&self.state.conversation),
                    );
                }
            }
        }
        if snapshots_capture {
            self.rebase_turn_capture_offset();
        }
        (changed, disk_ack)
    }

    /// Repair dangling tool calls and strip unowned tool results, then persist the fix.
    ///
    /// A "dangling" tool call is an assistant message with tool call IDs that
    /// lack matching `ToolResult` entries. This can happen when:
    /// - The user cancels (Ctrl+C) mid-tool-execution in a live session
    /// - The process crashes between pushing the assistant and tool results
    /// - The tokio task is aborted at an `.await` point
    ///
    /// This method repairs the state in-place and persists the fix to disk.
    /// It is idempotent and only persists a replacement when history changes.
    ///
    /// Only call at write boundaries where the previous turn is definitively
    /// over (`ChatState::new()`, `push_user_message()`, `BuildConversationRequest`).
    /// Do NOT call from read handlers — background tasks run concurrently with
    /// tool execution and would misidentify in-flight calls as dangling.
    pub(super) fn ensure_conversation_integrity(&mut self) {
        self.ensure_conversation_integrity_with_reason(DanglingToolCallReason::UserCancelled);
    }

    /// Like [`Self::ensure_conversation_integrity`] but takes an explicit reason.
    pub(super) fn ensure_conversation_integrity_with_reason(
        &mut self,
        reason: DanglingToolCallReason,
    ) {
        self.ensure_conversation_integrity_answering(reason, HashMap::new());
    }

    fn ensure_conversation_integrity_answering(
        &mut self,
        reason: DanglingToolCallReason,
        mut answers: HashMap<String, String>,
    ) {
        self.rewrite_history(HistoryRewrite::IntegrityRepair, |conversation| {
            let deduped = dedup_duplicate_tool_results(conversation);
            if deduped > 0 {
                tracing::info!(
                    deduped_count = deduped,
                    "Removed duplicate tool results in conversation"
                );
            }
            let stripped_orphans =
                xai_grok_sampling_types::strip_orphaned_tool_results(conversation);
            if stripped_orphans > 0 {
                tracing::warn!(
                    stripped_orphans,
                    "Stripped tool results with no owning tool call"
                );
            }
            let repaired = repair_dangling_tool_calls_with(conversation, |id, name| {
                answers
                    .remove(id)
                    .unwrap_or_else(|| synthetic_dangling_result_text(name, reason))
            });
            if repaired > 0 || deduped > 0 {
                tracing::info!(
                    repaired_count = repaired,
                    "Repaired dangling tool calls in conversation"
                );
            }
            repaired + deduped + stripped_orphans
        });
        if !answers.is_empty() {
            tracing::debug!(
                leftover = answers.len(),
                "answers for tool calls that already had a result were not written"
            );
        }
    }

    /// Repair dangling tool calls after a harness-initiated halt.
    pub(super) fn repair_dangling_after_harness_halt(
        &mut self,
        class: &'static str,
        answers: HashMap<String, String>,
    ) {
        self.pop_stranded_continue_reminder();
        self.ensure_conversation_integrity_answering(
            DanglingToolCallReason::HarnessHalted { class },
            answers,
        );
    }

    pub(super) fn pop_stranded_continue_reminder(&mut self) {
        if !matches!(
            self.state.conversation.last(),
            Some(ConversationItem::User(user))
                if user.synthetic_reason == Some(xai_grok_sampling_types::SyntheticReason::LengthContinue)
        ) {
            return;
        }
        self.rewrite_history(HistoryRewrite::IntegrityRepair, |conversation| {
            let mut stranded = 0;
            while matches!(
                conversation.last(),
                Some(ConversationItem::User(user))
                    if user.synthetic_reason == Some(xai_grok_sampling_types::SyntheticReason::LengthContinue)
            ) {
                conversation.pop();
                stranded += 1;
            }
            tracing::info!(stranded, "Dropped stranded length-continue reminder");
            stranded
        });
    }

    /// Same URL-scoped strip as the request's, as [`HistoryRewrite::ImageStrip`].
    /// `None` when nothing matched, else occurrence count + disk ack.
    pub(super) fn strip_conversation_images(
        &mut self,
        urls: &[std::sync::Arc<str>],
    ) -> Option<(usize, tokio::sync::oneshot::Receiver<std::io::Result<()>>)> {
        let (stripped, disk_ack) =
            self.rewrite_history(HistoryRewrite::ImageStrip, |conversation| {
                let stripped = xai_grok_sampling_types::strip_images_by_url(conversation, urls);
                if stripped > 0 {
                    tracing::warn!(
                        stripped,
                        "stripped server-rejected image(s) from stored conversation"
                    );
                }
                stripped
            });
        disk_ack.map(|ack| (stripped, ack))
    }

    /// Out-of-band history repair (`x.ai/session/repair`): run
    /// [`crate::compaction_utils::repair_history`] and persist changes via
    /// [`Self::replace_conversation`]. This also removes results displaced
    /// from the tool-output run of their declared call.
    /// `dry_run` only reports.
    pub(super) fn repair_history(
        &mut self,
        dry_run: bool,
    ) -> crate::compaction_utils::HistoryRepairReport {
        if dry_run {
            let mut copy = self.state.conversation.clone();
            return crate::compaction_utils::repair_history(&mut copy);
        }
        // Clone (items are `Arc`-backed) rather than `mem::take` so
        // `self.state.conversation` remains intact if `replace_conversation`
        // snapshots an active `turn_capture` slice (same invariant as
        // `replace_system_head`).
        let mut items = self.state.conversation.clone();
        let report = crate::compaction_utils::repair_history(&mut items);
        if report.changed() {
            tracing::warn!(
                duplicates_removed = report.duplicates_removed,
                stripped_tool_result_ids = ?report.stripped_tool_result_ids,
                synthetic_results_inserted = report.synthetic_results_inserted,
                "History repair modified the conversation"
            );
            // Full replace: persists atomically and re-bases token estimates.
            self.replace_conversation(items, false);
        }
        report
    }

    /// Make memory match the disk-authoritative switch for one generation.
    pub(super) fn converge_working_directory_switch(
        &mut self,
        generation: u64,
        authoritative: ConversationItem,
    ) {
        let existing = self
            .state
            .conversation
            .iter_mut()
            .find(|item| item.working_directory_switch_generation() == Some(generation));
        if let Some(existing) = existing {
            let old_tokens = super::state::estimate_item_tokens(existing);
            let new_tokens = super::state::estimate_item_tokens(&authoritative);
            self.state.estimated_tokens_since_model = if new_tokens >= old_tokens {
                self.state
                    .estimated_tokens_since_model
                    .saturating_add(new_tokens - old_tokens)
            } else {
                self.state
                    .estimated_tokens_since_model
                    .saturating_sub(old_tokens - new_tokens)
            };
            *existing = authoritative;
        } else {
            self.state.estimated_tokens_since_model +=
                super::state::estimate_item_tokens(&authoritative);
            self.state.conversation.push(authoritative);
        }
    }

    /// Push any conversation item (user, assistant, or tool result) and persist it.
    pub(super) fn push_message(&mut self, item: ConversationItem) {
        let count_in_delta = !matches!(item, ConversationItem::Assistant(_));
        if count_in_delta {
            let estimated_tokens = super::state::estimate_item_tokens(&item);
            self.state.estimated_tokens_since_model += estimated_tokens;
            tracing::debug!(
                item_kind = item_kind_str(&item),
                estimated_tokens_delta = estimated_tokens,
                estimated_total = self.state.total_tokens + self.state.estimated_tokens_since_model,
                model_reported_total = self.state.total_tokens,
                "ChatState: push_message updated estimated_tokens_since_model"
            );
        }
        self.persist_and_push_message(item);
    }

    pub(super) fn push_model_output(&mut self, item: ConversationItem) {
        self.persist_and_push_message(item);
    }

    pub(super) fn push_unreported_model_output(&mut self, item: ConversationItem) {
        self.state.estimated_tokens_since_model += super::state::estimate_item_tokens(&item);
        self.persist_and_push_message(item);
    }

    fn persist_and_push_message(&mut self, item: ConversationItem) {
        self.persistence.persist_message(&item);
        self.state.conversation.push(item);
    }

    /// Push a user message, ensuring conversation integrity first.
    ///
    /// When the user cancels a turn while the model was executing parallel
    /// tool calls, the conversation may have dangling tool call IDs. This
    /// method repairs them before appending the new message so the on-disk
    /// and in-memory state stay consistent.
    pub(super) fn push_user_message(&mut self, item: ConversationItem) {
        self.push_user_message_with_repair_reason(item, DanglingToolCallReason::UserCancelled);
    }

    /// Like [`Self::push_user_message`] but takes an explicit repair reason.
    pub(super) fn push_user_message_with_repair_reason(
        &mut self,
        item: ConversationItem,
        reason: DanglingToolCallReason,
    ) {
        {
            use xai_grok_sampling_types::SyntheticReason;
            if matches!(
                &item,
                ConversationItem::User(user)
                    if user.synthetic_reason.as_ref().is_none_or(|reason| reason.starts_prompt_turn())
                        || matches!(
                            user.synthetic_reason,
                            Some(
                                SyntheticReason::AutoRecovery
                                    | SyntheticReason::StopHookFeedback
                                    | SyntheticReason::GoalSummary
                                    | SyntheticReason::WorkingDirectorySwitch
                                    | SyntheticReason::Interjection
                            )
                        )
            ) {
                self.pop_stranded_continue_reminder();
            }
        }
        self.ensure_conversation_integrity_with_reason(reason);
        let estimated_tokens = super::state::estimate_item_tokens(&item);
        self.state.estimated_tokens_since_model += estimated_tokens;
        tracing::debug!(
            item_kind = item_kind_str(&item),
            estimated_tokens_delta = estimated_tokens,
            estimated_total = self.state.total_tokens + self.state.estimated_tokens_since_model,
            model_reported_total = self.state.total_tokens,
            "ChatState: push_user_message updated estimated_tokens_since_model"
        );
        self.persistence.persist_message(&item);
        self.state.conversation.push(item);
    }

    /// Apply tool-result prune in place because the next model request is
    /// already a cold prefix (compaction input or a model swap).
    ///
    /// Soft-trim plus hard-clear. Do **not** call this on the incremental
    /// request path — rewriting already-sent items busts the prompt cache.
    pub(super) fn prune_for_fresh_input(&mut self) -> usize {
        if !self.pruning_config.enabled {
            return 0;
        }
        let prompt_index = self.state.prompt_index;
        let config = self.pruning_config.clone();
        let (changed, _) = self.rewrite_history(HistoryRewrite::RetainedPrune, |conversation| {
            super::request_builder::prune_conversation(conversation, &config, prompt_index)
        });
        if changed > 0 {
            tracing::info!(
                pruned = changed,
                prompt_index,
                "ChatState: pruned tool results for a fresh-input request"
            );
        }
        changed
    }

    /// Return a pruned clone for a compact-model request without mutating
    /// retained history. Compact already uses a different prompt, so the
    /// prefix is cold; shrinking old tool results there only saves tokens.
    pub(super) fn pruned_conversation_clone(&self) -> Vec<ConversationItem> {
        let mut items = self.state.conversation.clone();
        if self.pruning_config.enabled {
            super::request_builder::prune_conversation(
                &mut items,
                &self.pruning_config,
                self.state.prompt_index,
            );
        }
        items
    }

    /// Record accumulated token usage and emit an event.
    pub(super) fn record_token_usage(&mut self, total_tokens: u64) {
        self.state.estimated_tokens_since_model = 0;
        self.state.estimate_at_last_response =
            super::state::estimate_conversation_tokens(&self.state.conversation);
        self.state.total_tokens = total_tokens;
        self.send_event(ChatStateEvent::TokensUpdated { total_tokens });
    }

    /// Stash the per-turn `TokenUsage` from the most recent model response.
    /// No event is emitted — this slot is read on demand at `PromptResponse`
    /// construction time, not pushed to subscribers.
    pub(super) fn record_last_turn_usage(&mut self, usage: xai_grok_sampling_types::TokenUsage) {
        self.state.last_turn_usage = Some(usage);
    }

    pub(super) fn record_model_call_usage(
        &mut self,
        model_id: Option<String>,
        usage: &xai_grok_sampling_types::TokenUsage,
        api_duration_ms: Option<u64>,
        cost_usd_ticks: Option<i64>,
    ) {
        let model_key = match model_id.as_deref() {
            Some(id) if !id.is_empty() => id,
            _ => self.state.sampling_config.model.as_str(),
        }
        .to_owned();
        self.state
            .prompt_usage
            .get_or_insert_default()
            .record_main_loop_call(&model_key, usage, api_duration_ms, cost_usd_ticks);
        self.state.session_usage.record_main_loop_call(
            &model_key,
            usage,
            api_duration_ms,
            cost_usd_ticks,
        );
    }

    pub(super) fn record_subagent_usage(
        &mut self,
        by_model: &[(String, crate::usage::UsageTotals)],
        attribute_to_prompt: bool,
        incomplete: bool,
    ) {
        if by_model.is_empty() && !incomplete {
            return;
        }
        if attribute_to_prompt {
            self.state
                .prompt_usage
                .get_or_insert_default()
                .record_subagent(by_model, incomplete);
        }
        // The session ledger always folds, even when the usage is not
        // attributable to the open prompt (its pin may belong to an earlier
        // prompt). Reporting that gap is the coordinator's sticky flag's job —
        // never mark a different live prompt's ledger.
        self.state
            .session_usage
            .record_subagent(by_model, incomplete);
    }

    pub(super) fn mark_usage_incomplete(&mut self, prompt: bool, session: bool) {
        if prompt {
            self.state
                .prompt_usage
                .get_or_insert_default()
                .mark_incomplete();
        }
        if session {
            self.state.session_usage.mark_incomplete();
        }
    }

    pub(super) fn increment_prompt_index(&mut self) {
        self.state.prompt_usage = None;
        self.state.prompt_index += 1;
        self.send_event(ChatStateEvent::PromptIndexChanged {
            new_index: self.state.prompt_index,
        });
    }

    pub(super) fn reseed_total_tokens(
        &self,
        base_estimate: u64,
        clamp_to_pre_replace: bool,
    ) -> u64 {
        let pre_replace_total = self.state.total_tokens;
        let mut estimated_tokens =
            if pre_replace_total > 0 && self.state.estimate_at_last_response > 0 {
                let ratio = pre_replace_total as f64 / self.state.estimate_at_last_response as f64;
                (base_estimate as f64 * ratio).round() as u64
            } else {
                base_estimate
            };
        if clamp_to_pre_replace && pre_replace_total > 0 {
            estimated_tokens = estimated_tokens.min(pre_replace_total);
        }
        estimated_tokens
    }

    pub(super) fn replace_conversation(
        &mut self,
        items: Vec<ConversationItem>,
        is_compaction: bool,
    ) {
        self.snapshot_turn_slice();
        if is_compaction && let Some(cap) = &mut self.state.turn_capture {
            cap.compaction_occurred = true;
        }
        // `harness_trace_buffer` / `harness_trace_turns` intentionally untouched:
        // the planner/verifier subagents ran, so their sealed trace turns survive
        // a conversation replace (same intent as the `TruncateToPromptIndex` arm).
        self.persistence.replace_history(&items);
        let base_estimate = super::state::estimate_conversation_tokens(&items);
        let estimated_tokens = self.reseed_total_tokens(base_estimate, is_compaction);
        self.state.conversation = items;
        self.state.estimated_tokens_since_model = 0;
        self.state.total_tokens = estimated_tokens;
        self.state.estimate_at_last_response = base_estimate;
        self.rebase_turn_capture_offset();
        self.send_event(ChatStateEvent::ConversationReset {
            new_len: self.state.conversation.len(),
        });
        self.send_event(ChatStateEvent::TokensUpdated {
            total_tokens: estimated_tokens,
        });
    }

    /// Atomically swap the leading `System` message with `prompt` (or insert one
    /// if absent), persisting when changed. Runs inside the actor's command loop
    /// so it serializes with turn pushes — no lost-update race on a mid-turn
    /// reconnect. Returns whether the conversation changed.
    ///
    /// The conversation is cloned (items are `Arc`-backed, so the clone is
    /// shallow) rather than `mem::take`n: `replace_conversation` snapshots the
    /// in-flight turn-capture tail from `state.conversation` before swapping,
    /// so the state must stay intact until then.
    pub(super) fn replace_system_head(&mut self, prompt: &str) -> bool {
        if let Some(ConversationItem::System(sys)) = self.state.conversation.first()
            && crate::conversation_util::canonical_system_prompt_eq(sys.content.as_ref(), prompt)
        {
            return false;
        }
        let mut conversation = self.state.conversation.clone();
        let changed =
            crate::conversation_util::replace_or_insert_system_head(&mut conversation, prompt);
        debug_assert!(changed, "head mismatch must produce a change");
        self.replace_conversation(conversation, false);
        changed
    }

    /// Restore all state fields from a snapshot.
    pub(super) fn restore_snapshot(&mut self, snap: ChatStateSnapshot) {
        self.snapshot_turn_slice();
        // Harness trace buffers are transient (not part of the snapshot) and
        // intentionally survive a restore — see `replace_conversation`.
        self.state.conversation = snap.conversation;
        self.rebase_turn_capture_offset();
        self.state.sampling_config = snap.sampling_config;
        self.state.prompt_index = snap.prompt_index;
        self.state.total_tokens = snap.total_tokens;
        self.state.estimated_tokens_since_model = 0;
        self.state.estimate_at_last_response = if snap.estimate_at_last_response > 0 {
            snap.estimate_at_last_response
        } else {
            super::state::estimate_conversation_tokens(&self.state.conversation)
        };
        self.state.agent_edited_paths = snap.agent_edited_paths;
        self.state.prompt_texts = snap.prompt_texts;
        self.state.stream_start_ms = snap.stream_start_ms;
        self.state.turn_start_ms = snap.turn_start_ms;
        self.state.last_compaction_prompt_index = snap.last_compaction_prompt_index;
        self.state.credentials = snap.credentials;
        // Drop abandoned prompt billing; session ledger is lifetime.
        self.state.prompt_usage = None;
    }

    /// Install a rewind snapshot as a new canonical timeline.
    ///
    /// Rewind differs from a generic restore: discarded turns must disappear
    /// from durable history, and provider-reported usage from the abandoned
    /// longer timeline must be replaced by a fresh estimate of the retained
    /// context. This runs as one actor command so no turn write can interleave
    /// between the state replacement and persistence enqueue.
    pub(super) fn commit_rewind_snapshot(&mut self, mut snap: ChatStateSnapshot) {
        let total_tokens = super::state::estimate_conversation_tokens(&snap.conversation);
        snap.total_tokens = total_tokens;
        snap.estimate_at_last_response = total_tokens;
        let new_len = snap.conversation.len();

        self.persistence.replace_history(&snap.conversation);
        self.restore_snapshot(snap);
        // A rewind is only admitted between turns. Any leftover capture belongs
        // to the abandoned timeline and must not be folded into the next turn.
        self.state.turn_capture = None;

        self.send_event(ChatStateEvent::ConversationReset { new_len });
        self.send_event(ChatStateEvent::TokensUpdated { total_tokens });
    }

    /// If turn capture is active, append the current turn's tail items into
    /// `pre_replacement_messages` before an in-place mutation shifts or drops them.
    pub(super) fn snapshot_turn_slice(&mut self) {
        if let Some(cap) = &mut self.state.turn_capture {
            cap.pre_replacement_messages
                .extend_from_slice(Self::turn_tail(
                    &self.state.conversation,
                    cap.turn_start_offset,
                ));
        }
    }

    /// Re-base an active turn capture's start offset to the current conversation
    /// length after an in-place mutation, keeping the tail slice valid.
    pub(super) fn rebase_turn_capture_offset(&mut self) {
        if let Some(cap) = &mut self.state.turn_capture {
            cap.turn_start_offset = self.state.conversation.len();
        }
    }

    /// Fail-safe `conversation[offset..]` for turn capture: a capture accounting
    /// slip must never abort the user's session (a raw index here SIGABRT-crashed
    /// a live CLI), so an out-of-range offset yields an empty slice — loud in dev
    /// via `debug_assert!`, with a prod breadcrumb via `error!`.
    pub(super) fn turn_tail(
        conversation: &[ConversationItem],
        offset: usize,
    ) -> &[ConversationItem] {
        debug_assert!(
            offset <= conversation.len(),
            "turn_start_offset {offset} > len {}",
            conversation.len()
        );
        conversation.get(offset..).unwrap_or_else(|| {
            tracing::error!(
                offset,
                len = conversation.len(),
                "turn-capture offset past conversation end; trace tail dropped"
            );
            &[]
        })
    }
}
