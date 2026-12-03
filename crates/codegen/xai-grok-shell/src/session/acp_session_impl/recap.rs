//! Recap and `/btw` side questions on `SessionActor`.
//!
//! Shared cache-aligned request setup lives in [`super::side_call`].
//! Per-turn dashboard summary lifecycle lives in [`super::turn_summary`].

use super::side_call::{AuxCall, log_prompt_cache_hit};
use super::*;

use crate::session::SideQuestionError;
use xai_grok_sampling_types::SamplingError;

/// Retry policy for the one-shot `/btw` model call: 3 attempts total
/// (1 try + 2 retries), 500ms → 1s jittered backoff. Deliberately short —
/// nothing like the sampler actor's budget — so a fleet-wide capacity event
/// can't multiply side-question traffic into a retry storm.
fn side_question_retry_policy() -> backon::ExponentialBuilder {
    backon::ExponentialBuilder::default()
        .with_max_times(2)
        .with_min_delay(std::time::Duration::from_millis(500))
        .with_max_delay(std::time::Duration::from_secs(1))
        .with_jitter()
}

/// Retry transient failures per the canonical [`SamplingError::is_retryable`]
/// rule (5xx incl. Cloudflare 52x, stream/connect glitches), minus the shared
/// vetoes (`x-should-retry: false`, context length) and rate limits — a 429
/// needs `Retry-After`-scale waits, not this sub-second budget.
fn should_retry_side_question(e: &SamplingError) -> bool {
    e.is_retryable() && !e.is_rate_limited() && !e.is_retry_vetoed()
}

/// Policy gate for auxiliary suggest routes (`handle_ai_suggest` and
/// `handle_suggest_prompt`):
/// - Resolved provider must match the catalog entry's intended provider.
/// - Same-provider routes are always permitted when credentials match.
/// - Cross-provider routes require an explicit local user opt-in
///   (`allow_cross_provider == true`) so remote pins, client hints, and
///   built-in xAI defaults (`grok-build` / `grok-build-0.1`) can never cross
///   from a non-xAI session onto xAI (or send xAI slugs to a non-xAI route).
fn suggest_route_allowed(
    resolved_provider: xai_grok_sampling_types::ModelProvider,
    intended_provider: xai_grok_sampling_types::ModelProvider,
    active_provider: xai_grok_sampling_types::ModelProvider,
    allow_cross_provider: bool,
) -> bool {
    if resolved_provider != intended_provider {
        return false;
    }
    resolved_provider == active_provider || allow_cross_provider
}

/// Whether `handle_ai_suggest` should try the xAI `grok-build` default slug.
/// Non-xAI sessions must never send `"grok-build"` over their active route;
/// they fall back to their own provider-local auxiliary route instead.
fn ai_suggest_default_xai_slug(
    active_provider: xai_grok_sampling_types::ModelProvider,
    grok_build_in_catalog: bool,
) -> Option<&'static str> {
    (active_provider == xai_grok_sampling_types::ModelProvider::Xai && grok_build_in_catalog)
        .then_some("grok-build")
}

/// Clone the base `/btw` request and stamp a fresh `req_id`, so retried
/// attempts never collide in logs. Everything else is byte-identical.
fn build_side_question_attempt(base: &ConversationRequest) -> ConversationRequest {
    let mut request = base.clone();
    request.x_grok_req_id = Some(format!("xai-btw-{}", uuid::Uuid::new_v4()));
    request
}
impl SessionActor {
    /// Answers a `/btw` side question with one model call over the parent session's context, and saves it to `btw_history.jsonl` under a new
    /// btw session ID. Client tool calls are dropped rather than run, hosted search still runs, and transient failures retry on a short budget.
    pub(super) async fn handle_side_question(
        &self,
        question: &str,
    ) -> Result<String, SideQuestionError> {
        let btw_session_id = format!("btw-{}", uuid::Uuid::new_v4());
        let parent_session_id = self.session_info.id.to_string();
        let asked_at = chrono::Utc::now();

        let sampling_client = self
            .prepare_chat_completion(false)
            .await
            .map_err(|e| SideQuestionError::PrepareClient(e.to_string()))?;

        // Full conversation snapshot including system prompt, tool calls, and results.
        // Strip reasoning/thinking blocks only where the backend rejects them
        // (Anthropic Messages requires a `thinking` config with thinking blocks).
        let conversation = self.chat_state_handle.get_conversation().await;
        let mut items: Vec<ConversationItem> =
            if sampling_client.api_backend().requires_reasoning_strip() {
                xai_chat_state::compaction_utils::strip_reasoning_blocks(conversation)
            } else {
                conversation
            };

        // /btw fires mid-turn, so the snapshot may end with an assistant
        // message whose tool_calls have no matching ToolResult yet. The
        // Anthropic Messages API rejects this with "tool_use ids were found
        // without tool_result blocks". Truncate the trailing incomplete
        // assistant+tool-output run. Use the same normalization as `/recap`
        // so native Responses custom-tool outputs cannot leave their owning
        // assistant call dangling either.
        crate::session::helpers::session_recap::pop_trailing_tool_run(&mut items);

        let (instruction, tool_specs, hosted_tools) =
            self.side_question_prompt_and_tools(question).await;
        items.push(instruction);

        let sampling_config = self.chat_state_handle.get_sampling_config().await;
        let reasoning_effort = sampling_config.as_ref().and_then(|c| c.reasoning_effort);
        let model = sampling_config.map(|c| c.model).unwrap_or_default();

        let persist = |answer: String, success: bool, error: Option<String>, attempts: u32| {
            let _ = self.notifications.persistence_tx.send(PersistenceMsg::Btw(
                crate::session::persistence::BtwEntry {
                    btw_session_id: btw_session_id.clone(),
                    parent_session_id: parent_session_id.clone(),
                    asked_at,
                    question: question.to_string(),
                    answer,
                    model: model.clone(),
                    success,
                    error,
                    attempts,
                },
            ));
        };

        // Built once; each attempt clones it and stamps a fresh req_id, and retries are rare so the success path pays one clone.
        let base_request = self.parent_cached_request(AuxCall {
            items,
            tools: tool_specs,
            hosted_tools,
            model: model.clone(),
            reasoning_effort,
            backend: sampling_client.api_backend(),
            conv_id: btw_session_id.clone(),
            req_id: format!("xai-btw-{}", uuid::Uuid::new_v4()),
        });

        // conversation_collect is one-shot (no sampler-actor retry); /btw adds
        // its own bounded transient-failure retry (policy + predicate above).
        // Keep using the session's prepare_chat_completion route so fork
        // auxiliary/provider credential isolation stays intact.
        use backon::Retryable as _;
        let attempts = std::cell::Cell::new(1u32);
        let result =
            (|| sampling_client.conversation_collect(build_side_question_attempt(&base_request)))
                .retry(side_question_retry_policy())
                .when(should_retry_side_question)
                .notify(|e: &SamplingError, backoff: std::time::Duration| {
                    attempts.set(attempts.get() + 1);
                    tracing::warn!(
                        backoff_ms = backoff.as_millis() as u64,
                        error = %e,
                        "side question transient failure; retrying"
                    );
                })
                .await;

        match result {
            Ok(response) => {
                log_prompt_cache_hit("btw", sampling_client.api_backend(), &response);
                let content = response.assistant_text();
                if content.is_empty() {
                    let err = SideQuestionError::EmptyResponse;
                    persist(String::new(), false, Some(err.to_string()), attempts.get());
                    return Err(err);
                }
                persist(content.clone(), true, None, attempts.get());
                Ok(content)
            }
            Err(e) => {
                let err = SideQuestionError::from(e);
                persist(String::new(), false, Some(err.to_string()), attempts.get());
                Err(err)
            }
        }
    }

    /// The `/btw` instruction and tools. Tools ship unchanged so the cached prefix matches, so only the prompt keeps the model from calling them.
    async fn side_question_prompt_and_tools(
        &self,
        question: &str,
    ) -> (
        ConversationItem,
        Vec<ToolSpec>,
        Vec<xai_grok_sampling_types::HostedTool>,
    ) {
        let tag = self.reminder_wrapper_tag();
        let instruction = ConversationItem::user(format!(
            "<{tag}>This is a side question from the user. \
             You must answer this question directly in a single response.\n\n\
             IMPORTANT CONTEXT:\n\
             - You are a separate, lightweight agent spawned to answer this one question\n\
             - The main agent is NOT interrupted - it continues working independently in the background\n\
             - You share the conversation context but are a completely separate instance\n\
             - Do NOT reference being interrupted or what you were \"previously doing\" - that framing is incorrect\n\n\
             CRITICAL CONSTRAINTS:\n\
             - Do NOT call any tools, respond with plain text only\n\
             - A tool call cannot help you: nothing runs on the user's machine and you get no turn in which to read a result\n\
             - This is a one-off response - there will be no follow-up turns\n\
             - You can ONLY provide information based on what you already know from the conversation context\n\
             - NEVER say things like \"Let me try...\", \"I'll now...\", \"Let me check...\", or promise to take any action\n\
             - If you don't know the answer, say so - do not offer to look it up or investigate\n\n\
             Simply answer the question with the information you have.</{tag}>\n\n\
             {question}"
        ));
        // Same tools as the main turn: they serialize into the cached prefix, and a side question must not search past the active cutoff.
        let provider = self
            .chat_state_handle
            .get_sampling_config()
            .await
            .map(|c| c.provider)
            .unwrap_or_default();
        let tool_specs =
            self.turn_base_tool_specs(&self.prepare_tool_definitions().await, provider);
        (instruction, tool_specs, self.hosted_tools_for_turn())
    }

    /// Generate a session recap and broadcast it via
    /// [`SessionUpdate::SessionRecap`](crate::extensions::notification::SessionUpdate::SessionRecap).
    ///
    /// Snapshots the conversation, appends a single recap instruction turn
    /// using bounded visible conversation text,
    /// makes one tool-free model call, and emits the cleaned one-line summary
    /// for display only. It never mutates the conversation.
    ///
    /// Best-effort: a failed or empty generation is logged and dropped.
    /// A missing recap must never disrupt the session.
    ///
    /// Recap routes through [`Self::prepare_auxiliary_sampling`] so provider /
    /// credential isolation and export boundaries stay intact.
    pub(super) async fn handle_recap(&self, auto: bool) {
        use crate::session::helpers::session_recap;

        // Snapshot before the first await so a prompt accepted while we await
        // the conversation reads as bumped-after-capture and cancels this recap.
        let recap_epoch = self.recap_epoch.get();

        let conversation = self.chat_state_handle.get_conversation().await;
        let main_turns = session_recap::main_turn_count(&conversation);

        let stored = self.last_recap_main_turn.get();
        let last = if stored > main_turns {
            let healed = main_turns.saturating_sub(1);
            self.last_recap_main_turn.set(healed);
            // Keep disk aligned after compaction/rewind so resume does not
            // re-load a watermark above current main turns.
            session_recap::save_recap_watermark(
                &crate::session::persistence::session_dir(&self.session_info),
                healed,
            );
            healed
        } else {
            stored
        };

        const RECAP_MIN_IDLE_MS: i64 = 3 * 60 * 1000;
        let last_ms = self
            .last_api_request_at
            .load(std::sync::atomic::Ordering::Relaxed);
        let idle_ms = chrono::Utc::now().timestamp_millis() - last_ms;
        let idle_ok = last_ms != 0 && idle_ms >= RECAP_MIN_IDLE_MS;

        if let Err(reason) = session_recap::recap_gate(main_turns, last, auto, idle_ok) {
            tracing::debug!(auto, main_turns, last, reason, "skipping recap");
            // A manual `/recap` shows a loading spinner; tell the client there
            // is nothing to recap so it can clear it (auto shows none).
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }

        // Serialize recap work: watermark alone cannot exclude concurrent manual
        // re-recaps once last == main_turns (in-flight or finished). Claim after
        // the gate with no await between check and set — LocalSet + Cell makes
        // that atomic for concurrent spawn_local Recap cmds.
        if self.recap_in_flight.get() {
            tracing::debug!(auto, main_turns, "skipping recap: another recap in flight");
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }
        self.recap_in_flight.set(true);
        // Clear in-flight on every exit. Advance watermark only on success/suppress
        // (not on failure/empty/cancel) so auto can retry later for this turn if needed.
        let clear_in_flight = || self.recap_in_flight.set(false);

        let settings = crate::util::config::resolve_session_recap_settings_from_disk();
        let Some(transcript) = session_recap::recap_transcript(
            &conversation,
            settings.user_message_max_chars,
            settings.agent_reply_max_chars,
            settings.transcript_max_chars,
        ) else {
            clear_in_flight();
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        };

        let effective_legacy_model = self.models_manager.recap_model();
        let trusted_model = settings.trusted_model_override(effective_legacy_model.as_deref());
        let auxiliary = match self
            .prepare_auxiliary_sampling_with_effort(
                AuxiliaryModelPurpose::Recap,
                trusted_model,
                settings.reasoning_effort,
                trusted_model.is_some(),
            )
            .await
        {
            Ok(route) => route,
            Err(e) => {
                tracing::warn!(error = %e, "recap: failed to prepare sampling client");
                clear_in_flight();
                // A manual `/recap` shows a loading spinner; clear it on failure.
                if !auto {
                    self.emit_recap_unavailable().await;
                }
                return;
            }
        };
        let PreparedAuxiliarySampling {
            client: sampling_client,
            model,
            context_window,
            reasoning_effort,
            provider,
        } = auxiliary;

        // No original tool calls, hidden reasoning, hosted tools, or parent
        // cache identity cross this projection boundary.
        let tag = "";
        let strip_reasoning = false;
        let items = vec![
            ConversationItem::system(session_recap::RECAP_SYSTEM),
            ConversationItem::user(transcript),
        ];
        let started_at = chrono::Utc::now().to_rfc3339();
        let x_grok_conv_id = format!("recap-{}", uuid::Uuid::new_v4());
        let x_grok_req_id = format!("xai-recap-{}", uuid::Uuid::new_v4());
        let chat_history_for_artifact = items.clone();
        let request = ConversationRequest {
            items,
            model: Some(model.clone()),
            reasoning_effort,
            x_grok_conv_id: Some(x_grok_conv_id.clone()),
            x_grok_cache_affinity_id: Some(x_grok_conv_id.clone()),
            x_grok_req_id: Some(x_grok_req_id.clone()),
            x_grok_session_id: Some(self.session_info.id.to_string()),
            x_grok_agent_id: Some(xai_grok_telemetry::id::agent_id()),
            length_policy: xai_grok_sampling_types::LengthPolicy::Fail,
            ..Default::default()
        };

        tracing::debug!(
            recap_model = %model,
            recap_provider = ?provider,
            recap_context_window = context_window,
            recap_reasoning_effort = ?reasoning_effort,
            "recap: dispatching auxiliary model call"
        );

        let response = match tokio::time::timeout(
            settings.timeout,
            sampling_client.conversation_collect(request),
        )
        .await
        {
            Ok(Ok(r)) => r,
            result => {
                let error = match result {
                    Ok(Err(e)) => e.to_string(),
                    Err(_) => "recap model call timed out".to_owned(),
                    Ok(Ok(_)) => unreachable!(),
                };
                tracing::warn!(%error, "recap: model call failed");
                self.persist_recap_request_artifact(
                    chat_history_for_artifact,
                    &model,
                    auto,
                    strip_reasoning,
                    tag,
                    &x_grok_req_id,
                    &x_grok_conv_id,
                    started_at,
                    None,
                    None,
                    Some(&error),
                );
                clear_in_flight();
                // A manual `/recap` shows a loading spinner; clear it on failure.
                if !auto {
                    self.emit_recap_unavailable().await;
                }
                return;
            }
        };

        log_prompt_cache_hit("recap", sampling_client.api_backend(), &response);
        let raw_response = response.assistant_text();
        let summary = session_recap::clean_recap_text(&raw_response);
        if summary.is_empty() {
            tracing::debug!("recap: model returned empty summary");
            self.persist_recap_request_artifact(
                chat_history_for_artifact,
                &model,
                auto,
                strip_reasoning,
                tag,
                &x_grok_req_id,
                &x_grok_conv_id,
                started_at,
                None,
                Some(raw_response.as_str()).filter(|s| !s.is_empty()),
                Some("empty summary after clean_recap_text"),
            );
            clear_in_flight();
            // A manual `/recap` shows a loading spinner; clear it when empty.
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }

        // New prompt while generating: keep artifact, skip display, leave watermark.
        // Applies to manual `/recap` too: spinner-less clients (e.g. Grok
        // Desktop) would otherwise append the late recap mid-turn.
        if self.recap_was_cancelled(recap_epoch) {
            tracing::info!(
                auto,
                recap_epoch,
                current_epoch = self.recap_epoch.get(),
                "session recap cancelled (new prompt while generating; not shown)"
            );
            self.persist_recap_request_artifact(
                chat_history_for_artifact,
                &model,
                auto,
                strip_reasoning,
                tag,
                &x_grok_req_id,
                &x_grok_conv_id,
                started_at,
                Some(summary.as_str()),
                Some(raw_response.as_str()),
                Some("cancelled: new prompt while recap generating"),
            );
            self.drop_recap_after_cancel(auto).await;
            return;
        }

        // Auto long-tail: save artifact, do not show. Manual always shows.
        if auto && session_recap::should_suppress_auto_recap_display(&raw_response, &summary) {
            tracing::info!(
                raw_bytes = raw_response.len(),
                summary_bytes = summary.len(),
                "session recap suppressed (auto long-tail; artifact saved, not shown)"
            );
            self.persist_recap_request_artifact(
                chat_history_for_artifact,
                &model,
                auto,
                strip_reasoning,
                tag,
                &x_grok_req_id,
                &x_grok_conv_id,
                started_at,
                Some(summary.as_str()),
                Some(raw_response.as_str()),
                Some("auto recap suppressed: long-tail output not shown"),
            );
            // Commit watermark only if still live (no await between check and mark).
            let _ = self.try_commit_recap(recap_epoch, main_turns);
            return;
        }

        tracing::info!(auto, chars = summary.len(), "session recap generated");
        self.persist_recap_request_artifact(
            chat_history_for_artifact,
            &model,
            auto,
            strip_reasoning,
            tag,
            &x_grok_req_id,
            &x_grok_conv_id,
            started_at,
            Some(summary.as_str()),
            Some(raw_response.as_str()),
            None,
        );
        // Final cancel check immediately before mark+emit (no await between).
        if !self.try_commit_recap(recap_epoch, main_turns) {
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }
        self.send_xai_notification(
            crate::extensions::notification::SessionUpdate::SessionRecap { summary, auto },
        )
        .await;
    }

    pub(crate) fn recap_was_cancelled(&self, epoch: u64) -> bool {
        self.recap_epoch.get() != epoch
    }

    /// If still live, advance watermark and clear in-flight; else clear only.
    /// Returns whether the recap may emit (or count as done for suppress).
    pub(crate) fn try_commit_recap(&self, recap_epoch: u64, main_turns: usize) -> bool {
        if self.recap_was_cancelled(recap_epoch) {
            self.recap_in_flight.set(false);
            false
        } else {
            self.last_recap_main_turn.set(main_turns);
            self.recap_in_flight.set(false);
            crate::session::helpers::session_recap::save_recap_watermark(
                &crate::session::persistence::session_dir(&self.session_info),
                main_turns,
            );
            true
        }
    }

    /// Cancel-branch cleanup after generation: clear in-flight; manual clients
    /// get `SessionRecapUnavailable` so their spinner can clear.
    pub(crate) async fn drop_recap_after_cancel(&self, auto: bool) {
        self.recap_in_flight.set(false);
        if !auto {
            self.emit_recap_unavailable().await;
        }
    }

    /// Persist a recap request artifact for offline prompt / garble analysis.
    /// Writes `{session_dir}/recap_requests/{request_id}.json` containing the
    /// exact `ConversationItem` list sent to the model plus the cleaned
    /// summary and raw assistant text (or error). Rides on the post-turn
    /// session archive to cloud storage like compaction request artifacts.
    /// Best-effort: send-failures are logged at `warn` and never surfaced —
    /// clear the loading spinner it is showing instead of animating forever.
    /// a missing artifact must never disrupt recap display.
    #[allow(clippy::too_many_arguments)]
    fn persist_recap_request_artifact(
        &self,
        chat_history: Vec<ConversationItem>,
        model: &str,
        auto: bool,
        strip_reasoning: bool,
        reminder_tag: &str,
        x_grok_req_id: &str,
        x_grok_conv_id: &str,
        started_at: String,
        summary: Option<&str>,
        raw_response: Option<&str>,
        error: Option<&str>,
    ) {
        use crate::extensions::notification::RecapRequestFile;
        use crate::session::persistence::PersistenceMsg;

        let artifact = RecapRequestFile {
            schema_version: 1,
            request_id: uuid::Uuid::new_v4().to_string(),
            created_at: started_at,
            trigger: if auto { "auto" } else { "manual" }.to_owned(),
            model: model.to_owned(),
            x_grok_req_id: x_grok_req_id.to_owned(),
            x_grok_conv_id: x_grok_conv_id.to_owned(),
            strip_reasoning,
            reminder_tag: reminder_tag.to_owned(),
            chat_history,
            summary: summary.map(str::to_owned),
            raw_response: raw_response.map(str::to_owned),
            error: error.map(str::to_owned),
        };

        if self
            .notifications
            .persistence_tx
            .send(PersistenceMsg::RecapRequest(artifact))
            .is_err()
        {
            tracing::warn!(
                session_id = %self.session_info.id.0,
                "Failed to send recap request artifact to persistence channel"
            );
        }
    }

    /// Tell the live client that a manual `/recap` produced no recap, so it can
    ///
    /// Only the manual path shows a spinner, so callers gate this on `!auto`.
    async fn emit_recap_unavailable(&self) {
        self.send_xai_notification(
            crate::extensions::notification::SessionUpdate::SessionRecapUnavailable,
        )
        .await;
    }

    /// Resolve an explicit auxiliary route for a suggest model slug with its own
    /// provider credentials, export-boundary enforcement, and cross-provider gate.
    /// Returns `None` (fail closed) if the slug is uncataloged, lacks matching
    /// provider credentials, violates the cross-provider gate, or fails export
    /// boundary persistence.
    async fn prepare_explicit_suggest_route(
        &self,
        slug: &str,
        allow_cross_provider: bool,
    ) -> Option<PreparedAuxiliarySampling> {
        let active = self.reconstruct_full_config().await;
        let models = self.models_manager.models();
        let intended_provider =
            crate::agent::config::find_model_by_id(&models, slug).map(|e| e.info().provider)?;
        let mut cfg = self.resolve_aux_sampler_config(slug).await?;
        if !suggest_route_allowed(
            cfg.provider,
            intended_provider,
            active.provider,
            allow_cross_provider,
        ) {
            tracing::debug!(
                suggest_model = %slug,
                intended_provider = ?intended_provider,
                resolved_provider = ?cfg.provider,
                active_provider = ?active.provider,
                allow_cross_provider,
                "suggest: auxiliary route rejected by provider isolation policy"
            );
            return None;
        }
        crate::agent::config::stamp_session_local_sampler_fields(
            &mut cfg,
            &active,
            self.client_identifier.clone(),
            Some(self.max_retries),
        );
        let model = cfg.model.clone();
        let context_window = cfg.context_window;
        let reasoning_effort = cfg.reasoning_effort;
        let provider = cfg.provider;
        let client = xai_grok_sampler::SamplingClient::new(cfg).ok()?;
        self.ensure_auxiliary_export_boundary(provider).await.ok()?;
        Some(PreparedAuxiliarySampling {
            client,
            model,
            context_window,
            reasoning_effort,
            provider,
        })
    }

    /// Handle an AI-powered shell command suggestion request.
    /// Builds a minimal prompt from the prefix and CWD, routes through an
    /// explicit provider-isolated auxiliary sampler with export-boundary
    /// enforcement, and returns the suggestion.
    pub(super) async fn handle_ai_suggest(
        &self,
        prefix: &str,
        cwd: &str,
        model_override: Option<&str>,
    ) -> Option<String> {
        let trimmed_override = model_override.map(str::trim).filter(|m| !m.is_empty());
        let auxiliary = if let Some(override_slug) = trimmed_override {
            self.prepare_explicit_suggest_route(override_slug, true)
                .await?
        } else {
            let active = self.reconstruct_full_config().await;
            let xai_default = ai_suggest_default_xai_slug(
                active.provider,
                self.models_manager.model_in_catalog("grok-build"),
            );
            if let Some(slug) = xai_default {
                match self.prepare_explicit_suggest_route(slug, false).await {
                    Some(route) => route,
                    None => self
                        .prepare_auxiliary_sampling_with_effort(
                            AuxiliaryModelPurpose::Recap,
                            None,
                            None,
                            false,
                        )
                        .await
                        .ok()?,
                }
            } else {
                self.prepare_auxiliary_sampling_with_effort(
                    AuxiliaryModelPurpose::Recap,
                    None,
                    None,
                    false,
                )
                .await
                .ok()?
            }
        };
        let PreparedAuxiliarySampling {
            client: sampling_client,
            model,
            ..
        } = auxiliary;

        let system = "You are a shell command autocomplete engine. \
            Given a partial command, output ONLY the completed command. \
            No explanation, no markdown, no quotes. Just the raw command.";

        let user_msg = format!("CWD: {cwd}\nPartial command: {prefix}");

        let items = vec![
            ConversationItem::system(system.to_owned()),
            ConversationItem::user(user_msg),
        ];

        let request = ConversationRequest {
            items,
            tools: vec![],
            model: Some(model),
            temperature: Some(0.1),
            max_output_tokens: Some(50),
            ..Default::default()
        };

        let request_id = xai_grok_sampler::RequestId::random();
        let idle_timeout = std::time::Duration::from_secs(5);

        let result = match sampling_client.api_backend() {
            crate::sampling::ApiBackend::ChatCompletions => {
                let (raw, meta) = sampling_client.conversation_stream(request).await.ok()?;
                let events =
                    xai_grok_sampler::stream_chat_completions(raw, meta, request_id, idle_timeout);
                xai_grok_sampler::collect_response(events).await
            }
            crate::sampling::ApiBackend::Responses => {
                let (raw, meta, doom_loop) = sampling_client
                    .conversation_stream_responses(request)
                    .await
                    .ok()?;
                let events = xai_grok_sampler::stream_responses(
                    raw,
                    meta,
                    request_id,
                    idle_timeout,
                    doom_loop,
                );
                xai_grok_sampler::collect_response(events).await
            }
            crate::sampling::ApiBackend::Messages => {
                let (raw, meta) = sampling_client
                    .conversation_stream_messages(request)
                    .await
                    .ok()?;
                let events = xai_grok_sampler::stream_messages(raw, meta, request_id, idle_timeout);
                xai_grok_sampler::collect_response(events).await
            }
            crate::sampling::ApiBackend::GoogleAiStudio => {
                let (raw, meta) = sampling_client
                    .conversation_stream_google_ai_studio(request)
                    .await
                    .ok()?;
                let events =
                    xai_grok_sampler::stream_google_ai_studio(raw, meta, request_id, idle_timeout);
                xai_grok_sampler::collect_response(events).await
            }
            crate::sampling::ApiBackend::GeminiInteractions => {
                let (raw, meta) = sampling_client
                    .conversation_stream_gemini_interactions(request)
                    .await
                    .ok()?;
                let events = xai_grok_sampler::stream_gemini_interactions(
                    raw,
                    meta,
                    request_id,
                    idle_timeout,
                );
                xai_grok_sampler::collect_response(events).await
            }
        };

        match result {
            Ok((response, _metrics)) => {
                let text = response.assistant_text();
                if text.is_empty() { None } else { Some(text) }
            }
            Err(e) => {
                tracing::debug!(error = %e.message, "AI suggest inference failed");
                None
            }
        }
    }

    /// Predict the user's likely next prompt for tab-autocomplete ghost text.
    /// Fired by the client after a turn completes. Builds a compact text-only
    /// transcript of the recent conversation (see
    /// [`prompt_suggest::build_transcript`]) and makes one tool-free model
    /// call. The model is resolved by
    /// [`prompt_suggest::effective_suggest_model`]: env
    /// (`GROK_PROMPT_SUGGESTIONS_MODEL`) > `[models] prompt_suggestion`
    /// (config.toml) > remote `prompt_suggestion_model` (remote settings) >
    /// (config.toml) > remote `prompt_suggestion_model` (remote settings) >
    /// [`prompt_suggest::DEFAULT_SUGGEST_MODEL`] (`grok-build-0.1`). Every
    /// tier except env is catalog-guarded against this shell's own model
    /// catalog — when the effective model is not sampleable here (e.g.
    /// `grok-build-0.1` for OAuth users) the request is **skipped
    /// entirely** instead of fired doomed. The session model is never used:
    /// a per-turn background call must stay on the small model.
    /// Temperature, max_output_tokens, and
    /// reasoning_effort are left unset — mirrors [`Self::handle_recap`]: the
    /// proxy may inject provider defaults, a small token cap silently empties
    /// a reasoning model's response, and some models (e.g. `grok-build`)
    /// reject an explicit `reasoningEffort` with a 400. Output is filtered
    /// through [`prompt_suggest::sanitize_suggestion`]; any failure returns
    /// through [`prompt_suggest::sanitize_suggestion`]; any failure returns
    /// `None`.
    pub(super) async fn handle_suggest_prompt(
        &self,
        model_override: Option<&str>,
    ) -> Option<String> {
        use crate::session::helpers::prompt_suggest;

        let pin = self.models_manager.prompt_suggest_model_pin();
        let Some(model) = prompt_suggest::effective_suggest_model(&pin, model_override, |m| {
            self.models_manager.model_in_catalog(m)
        }) else {
            tracing::debug!(
                pin = ?pin,
                client_hint = ?model_override,
                "prompt suggest: effective model not in catalog; skipping request"
            );
            return None;
        };

        let conversation = self.chat_state_handle.get_conversation().await;
        let Some(transcript) = prompt_suggest::build_transcript(&conversation) else {
            tracing::debug!(
                items = conversation.len(),
                "prompt suggest: no usable transcript"
            );
            return None;
        };

        let local_pin = crate::util::config::load_config()
            .await
            .models
            .prompt_suggestion
            .and_then(|v| {
                let trimmed = v.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            });
        let allow_cross_provider = matches!(pin, crate::config::PromptSuggestModelPin::Env(_))
            || matches!(
                &pin,
                crate::config::PromptSuggestModelPin::Pinned(pinned)
                    if local_pin.as_deref() == Some(pinned.as_str())
            );
        let Some(auxiliary) = self
            .prepare_explicit_suggest_route(&model, allow_cross_provider)
            .await
        else {
            tracing::debug!(
                model = %model,
                allow_cross_provider,
                "prompt suggest: explicit auxiliary route unavailable; skipping request"
            );
            return None;
        };
        let PreparedAuxiliarySampling {
            client: sampling_client,
            model,
            provider,
            ..
        } = auxiliary;

        tracing::debug!(
            model = %model,
            provider = ?provider,
            transcript_len = transcript.len(),
            "prompt suggest: requesting"
        );

        let cwd = self
            .tool_context
            .cwd
            .as_path()
            .to_string_lossy()
            .into_owned();
        let items = vec![
            ConversationItem::system(prompt_suggest::SUGGEST_PROMPT_SYSTEM.to_owned()),
            ConversationItem::user(prompt_suggest::suggest_prompt_user_message(
                &transcript,
                &cwd,
            )),
        ];

        let sends_x_grok_headers = provider.profile().request_metadata.sends_x_grok_headers();
        let request = ConversationRequest {
            items,
            tools: vec![],
            model: Some(model),
            temperature: None,
            x_grok_conv_id: sends_x_grok_headers
                .then(|| format!("promptsuggest-{}", uuid::Uuid::new_v4())),
            x_grok_req_id: sends_x_grok_headers
                .then(|| format!("xai-promptsuggest-{}", uuid::Uuid::new_v4())),
            x_grok_session_id: sends_x_grok_headers.then(|| self.session_info.id.to_string()),
            x_grok_agent_id: sends_x_grok_headers.then(xai_grok_telemetry::id::agent_id),
            ..Default::default()
        };

        let response = match sampling_client.conversation_collect(request).await {
            Ok(r) => r,
            Err(e) => {
                tracing::debug!(error = %e, "prompt suggest inference failed");
                return None;
            }
        };

        let raw = response.assistant_text();
        let mut suggestion = prompt_suggest::sanitize_suggestion(&raw);
        // Deterministic anti-repeat backstop: never ghost a multi-word
        // prompt the user already sent (the prompt asks the model not to,
        // but a filter guarantees it).
        if let Some(s) = &suggestion
            && prompt_suggest::is_repeat_of_user_message(s, &conversation)
        {
            tracing::debug!("prompt suggest: rejected repeat of a past user prompt");
            suggestion = None;
        }
        tracing::debug!(
            raw_preview = %xai_grok_tools::util::truncate_str(raw.trim(), 60),
            accepted = suggestion.is_some(),
            "prompt suggest: response"
        );
        suggestion
    }
}

#[cfg(test)]
mod side_question_retry_tests {
    use super::should_retry_side_question;
    use reqwest::StatusCode;
    use xai_grok_sampling_types::SamplingError;

    fn api(status: u16, message: &str, should_retry: Option<bool>) -> SamplingError {
        SamplingError::Api {
            status: StatusCode::from_u16(status).unwrap(),
            message: message.into(),
            model_metadata: None,
            retry_after_secs: None,
            should_retry,
            error_code: None,
        }
    }

    #[test]
    fn side_question_retries_transient_failures_only() {
        // Transient: overload (stream + proxy-wrapped 500 + 529), generic
        // 5xx, and Cloudflare edge 52x (SEV-576: /btw died on a 522).
        assert!(should_retry_side_question(&SamplingError::StreamError {
            error_type: "overloaded_error".into(),
            message: "Overloaded".into(),
            code: None,
        }));
        assert!(should_retry_side_question(&api(
            500,
            "stream error (overloaded_error): Overloaded",
            None
        )));
        for code in [503u16, 522, 529] {
            assert!(
                should_retry_side_question(&api(code, "transient", None)),
                "{code} must retry"
            );
        }

        // Server veto (`x-should-retry: false`) wins over any retryable status.
        assert!(!should_retry_side_question(&api(
            522,
            "timed out",
            Some(false)
        )));

        // Deterministic context-length failures never retry, even on 529.
        assert!(!should_retry_side_question(&api(
            529,
            "prompt is too long: 300000 tokens > 200000 maximum",
            None
        )));
        // Rate limits need Retry-After-scale waits, not this sub-second
        // budget; origin TLS and client errors never clear on retry.
        for code in [429u16, 525, 526, 400] {
            assert!(
                !should_retry_side_question(&api(code, "not transient", None)),
                "{code} must NOT retry"
            );
        }
    }

    #[test]
    fn suggest_route_policy_enforces_provider_isolation() {
        use super::{ai_suggest_default_xai_slug, suggest_route_allowed};
        use xai_grok_sampling_types::ModelProvider;

        // Same-provider route with matching catalog identity is permitted.
        assert!(suggest_route_allowed(
            ModelProvider::Codex,
            ModelProvider::Codex,
            ModelProvider::Codex,
            false,
        ));
        // Provider mismatch between catalog intent and resolved config fails closed.
        assert!(!suggest_route_allowed(
            ModelProvider::Codex,
            ModelProvider::Xai,
            ModelProvider::Codex,
            true,
        ));
        // Automatic/remote/client-hint xAI route cannot cross out of a non-xAI session.
        assert!(!suggest_route_allowed(
            ModelProvider::Xai,
            ModelProvider::Xai,
            ModelProvider::Codex,
            false,
        ));
        assert!(!suggest_route_allowed(
            ModelProvider::Xai,
            ModelProvider::Xai,
            ModelProvider::Custom,
            false,
        ));
        // Explicit local opt-in may select an isolated cross-provider route with its own creds.
        assert!(suggest_route_allowed(
            ModelProvider::Xai,
            ModelProvider::Xai,
            ModelProvider::Codex,
            true,
        ));
        // Default `grok-build` slug is strictly xAI-only; non-xAI never sends it.
        assert_eq!(
            ai_suggest_default_xai_slug(ModelProvider::Xai, true),
            Some("grok-build")
        );
        assert_eq!(ai_suggest_default_xai_slug(ModelProvider::Xai, false), None);
        for non_xai in [
            ModelProvider::Codex,
            ModelProvider::Gemini,
            ModelProvider::OpenRouter,
            ModelProvider::Custom,
        ] {
            assert_eq!(
                ai_suggest_default_xai_slug(non_xai, true),
                None,
                "{non_xai:?} must never inherit hardcoded grok-build default"
            );
        }
    }
}
