//! Turn-execution concern for `SessionActor` (`handle_prompt`, turn-end,
//! sampling loop).
use super::*;
use crate::session::InputAuthority;
use crate::util::dual_clock::DualClock;
use tracing::Instrument;
use xai_grok_tools::implementations::grok_build::task::types::{
    SubagentEvent, SubagentMarkUsageNotAppliedRequest, SubagentWaitPromptDrainedRequest,
};
use xai_grok_tools::implementations::grok_build::task::types::{
    SubagentRateLimitDecision, SubagentStatusEvent,
};
use xai_grok_tools::types::tool::ToolKind;
/// Synthetic tool the model calls to return its schema-constrained final answer
/// on backends that can't constrain output natively (Messages API). Intercepted
/// in the loop, never executed as a real tool.
const STRUCTURED_OUTPUT_TOOL: &str = "StructuredOutput";
/// Max times the model may re-call `StructuredOutput` with non-conforming args
/// before the turn ends with the last validation error.
const STRUCTURED_OUTPUT_MAX_RETRIES: u32 = 3;
const MAX_MEDIA_GEN_OVER_CAP_RESAMPLES: u32 = 1;
fn is_rate_limited_turn_result(result: &Result<TurnOutcome, acp::Error>) -> bool {
    matches!(
        result,
        Err(error)
            if i32::from(error.code) == crate::sampling::error::RATE_LIMITED_ERROR_CODE
    )
}

#[cfg(test)]
mod swarm_rate_limit_tests {
    use super::{TurnOutcome, is_rate_limited_turn_result};

    #[test]
    fn only_typed_rate_limit_errors_retry() {
        let rate_limited: Result<TurnOutcome, agent_client_protocol::Error> =
            Err(agent_client_protocol::Error::new(
                crate::sampling::error::RATE_LIMITED_ERROR_CODE,
                "rate limited",
            ));
        let other: Result<TurnOutcome, agent_client_protocol::Error> =
            Err(agent_client_protocol::Error::internal_error());
        assert!(is_rate_limited_turn_result(&rate_limited));
        assert!(!is_rate_limited_turn_result(&other));
    }
}
/// Turn-freeze usage drain: bounds a wedged foreground child at turn end;
/// folds normally land in one or two polls because they run before worktree
/// dispose. The child completion path's bounded parent awaits are sized to
/// fit inside this (compile-time asserted at `PARENT_ACK_TIMEOUT`).
pub(crate) const SUBAGENT_USAGE_DRAIN: std::time::Duration = std::time::Duration::from_secs(120);
/// What a `StructuredOutput` tool call means for the turn (see
/// `handle_structured_output_tool_call`).
enum StructuredOutputStep {
    /// Accepted, or retries exhausted: the carried result is the final output.
    Complete(Result<serde_json::Value, String>),
    /// Non-conforming args; a corrective tool_result was pushed — re-sample.
    Retry,
    /// No sole StructuredOutput call (absent, or co-emitted with real tools that
    /// should run this round).
    Proceed,
}
/// Parse `raw` as JSON and validate it against a `validator` compiled once per
/// turn. Returns the value on success, or a human-readable error (surfaced to
/// the model on retry and to the client as `structuredOutputError`). A `validator`
/// of `Err` means the user's schema itself was invalid.
fn validate_structured_output(
    validator: &Result<jsonschema::Validator, String>,
    raw: &str,
) -> Result<serde_json::Value, String> {
    let validator = validator.as_ref().map_err(Clone::clone)?;
    let value: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("model output was not valid JSON: {e}"))?;
    match validator.validate(&value) {
        Ok(()) => Ok(value),
        Err(e) => Err(format!("output does not match the required schema: {e}")),
    }
}
/// Result of the turn-end usage drain (and cancel's no-drain snapshot).
///
/// **Ledger marks** only when [`Self::fail_closed`]. Sticky and background
/// live are **report-level only** (tokens still land on the session ledger).
pub(super) struct UsageDrainOutcome {
    /// Query failure, FG still live after timeout/cancel. Marks both
    /// the prompt and session bills incomplete. (True apply-miss stains
    /// ledgers at fold time via `mark_apply_miss_incomplete`, not here.)
    pub(super) fail_closed: bool,
    /// A background child is still running: only this prompt's report is
    /// incomplete; its spend reaches the session ledger at completion.
    pub(super) background_live: bool,
    /// Pin-scoped sticky (session-only attribution or apply-miss report).
    /// Report incomplete only — does not stain ledgers by itself.
    pub(super) sticky_report: bool,
}
impl UsageDrainOutcome {
    /// Wire / attach incomplete: fail-closed ∪ background ∪ sticky.
    pub(super) fn report_incomplete(&self) -> bool {
        self.fail_closed || self.background_live || self.sticky_report
    }
    /// Map an outstanding reply without a multi-second drain (cancel path).
    /// Same policy as freeze's terminal outcome: FG live → fail-closed;
    /// sticky and background → report only.
    pub(super) fn from_outstanding_reply(
        reply: Option<
            &xai_grok_tools::implementations::grok_build::task::types::SubagentOutstandingReply,
        >,
    ) -> Self {
        match reply {
            None => Self {
                fail_closed: true,
                background_live: false,
                sticky_report: false,
            },
            Some(r) => Self {
                fail_closed: !r.live_ids.is_empty(),
                background_live: r.background_live,
                sticky_report: r.subagent_usage_not_applied,
            },
        }
    }
}
/// Accumulates a turn's per-call token usage and tool-call presence across the
/// agentic loop's model calls, recording running totals on the turn span. Kept
/// out of the loop body so telemetry bookkeeping doesn't obscure control flow.
#[derive(Default)]
struct TurnSpanTotals {
    input_tokens: i64,
    output_tokens: i64,
    cache_read_tokens: i64,
    has_tool_call: bool,
}

fn code_mode_content_to_acp(content: &CustomToolOutputContent) -> acp::ToolCallContent {
    match content {
        CustomToolOutputContent::Text { text } => acp::ToolCallContent::from(
            acp::ContentBlock::Text(acp::TextContent::new(text.as_ref())),
        ),
        CustomToolOutputContent::Image { url, detail } => {
            let image = if let Some(rest) = url.strip_prefix("data:")
                && let Some((mime_type, data)) = rest.split_once(";base64,")
            {
                acp::ImageContent::new(data, mime_type).uri(Some(url.as_ref().to_owned()))
            } else {
                acp::ImageContent::new("", "application/octet-stream")
                    .uri(Some(url.as_ref().to_owned()))
            };
            let detail = match detail {
                CustomToolOutputImageDetail::Auto => "auto",
                CustomToolOutputImageDetail::Low => "low",
                CustomToolOutputImageDetail::High => "high",
                CustomToolOutputImageDetail::Original => "original",
            };
            let meta = serde_json::Map::from_iter([(
                "codex/imageDetail".to_owned(),
                serde_json::Value::String(detail.to_owned()),
            )]);
            acp::ToolCallContent::from(acp::ContentBlock::Image(image.meta(Some(meta))))
        }
    }
}

impl TurnSpanTotals {
    /// Fold one model response into the totals (tokens sum — each call is billed
    /// its full prompt; has_tool_call OR-s — the final call has none) and update
    /// the span. `stop_reason` is last-wins (the terminal reason), not summed.
    fn record(&mut self, span: &tracing::Span, response: &ConversationResponse) {
        if let Some(u) = response.usage.as_ref() {
            self.input_tokens += i64::from(u.prompt_tokens);
            self.output_tokens += i64::from(u.completion_tokens);
            self.cache_read_tokens += i64::from(u.cached_prompt_tokens);
            span.record("input_tokens", self.input_tokens);
            span.record("output_tokens", self.output_tokens);
            span.record("cache_read_tokens", self.cache_read_tokens);
        }
        if let Some(sr) = response.stop_reason {
            span.record("stop_reason", sr.as_str());
        }
        self.has_tool_call |= !response.tool_calls().is_empty();
        span.record("response.has_tool_call", self.has_tool_call);
        record_last_sample(
            span,
            response
                .stop_reason
                .map_or(LAST_SAMPLE_STOP_REASON_UNREPORTED, |sr| sr.as_str()),
            !response.tool_calls().is_empty(),
            response
                .usage
                .as_ref()
                .map_or(0, |usage| i64::from(usage.completion_tokens)),
        );
    }
}
/// Single writer for the `last_sample.*` fields, shared by the delivered and failed paths so the field set cannot drift between them.
fn record_last_sample(
    span: &tracing::Span,
    stop_reason: &str,
    has_tool_call: bool,
    output_tokens: i64,
) {
    debug_assert!(
        span.is_disabled() || span.has_field("last_sample.stop_reason"),
        "current span does not declare last_sample.* fields"
    );
    span.record("last_sample.stop_reason", stop_reason);
    span.record("last_sample.has_tool_call", has_tool_call);
    span.record("last_sample.output_tokens", output_tokens);
}
/// Recorded when a response reports no stop reason, so no stale previous-sample value survives.
const LAST_SAMPLE_STOP_REASON_UNREPORTED: &str = "unreported";
/// `last_sample.stop_reason` for a failed call with no reported stop reason.
const LAST_SAMPLE_STOP_REASON_ERROR: &str = "error";
/// Record `last_sample.*` for a failed call `TurnSpanTotals::record` never sees; otherwise the span keeps describing the previous sample.
/// A resubmit's next response overwrites these fields.
pub(super) fn record_failed_sample_on_turn_span(
    span: &tracing::Span,
    kind: xai_grok_sampler::SamplingErrorKind,
) {
    let stop_reason = match kind {
        xai_grok_sampler::SamplingErrorKind::MaxTokensTruncation => {
            xai_grok_sampling_types::StopReason::Length.as_str()
        }
        _ => LAST_SAMPLE_STOP_REASON_ERROR,
    };
    record_last_sample(span, stop_reason, false, 0);
}
/// How the turn's per-block user-message echo is published to clients / `updates.jsonl`.
///
/// Every turn consumes a `prompt_index`, and rewind / fork truncation
/// (`replay_to_prompt`, `truncate_for_prompt_by`) recover turn
/// boundaries by counting persisted `UserMessageChunk` runs — so every mode
/// persists the echo. Turns whose content must not render as a user prompt
/// (notification drain) are hidden by the *pager* via the
/// `hideFromScrollback` chunk meta, not by omitting the persisted line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UserEchoMode {
    /// Live + persist (real user / cron / skill turns).
    Broadcast,
    /// Persist without live broadcast. Interject-fallback: panes already
    /// rendered the text, so a live echo would duplicate it. Notification
    /// drain: model-only content (the UI surfaces it via side channels:
    /// monitor gutter, task pane) that no pane should render live.
    PersistOnly,
}
#[cfg(test)]
fn user_echo_mode(prompt_id: &str) -> UserEchoMode {
    user_echo_mode_for_origin(prompt_id, &InputOrigin::from_prompt_id(prompt_id))
}

fn user_echo_mode_for_origin(prompt_id: &str, input_origin: &InputOrigin) -> UserEchoMode {
    if super::interjection::is_interject_fallback(prompt_id) {
        return UserEchoMode::PersistOnly;
    }
    match input_origin.as_prompt_origin() {
        super::super::PromptOrigin::NotificationDrain => UserEchoMode::PersistOnly,
        _ => UserEchoMode::Broadcast,
    }
}
impl SessionActor {
    fn media_gen_over_cap(
        &self,
        calls: &[xai_grok_sampling_types::ToolCall],
    ) -> Vec<xai_grok_tools::media_gen_limits::MediaGenOverCap> {
        let bridge = self.tool_bridge_handle();
        xai_grok_tools::media_gen_limits::over_cap_by_name(
            calls
                .iter()
                .map(|call| (call.name.as_str(), bridge.tool_kind(&call.name))),
            &self.rebuild_spec.media_gen_batch_limits,
        )
    }

    /// Exactly once per turn: the cancel path and the turn's own post-loop both announce.
    pub(super) async fn notify_turn_abort(
        &self,
        epoch: TurnEpoch,
        reason: xai_agent_lifecycle::TurnAbortReason,
    ) {
        if !self.turn_abort.try_mark_announced(epoch) {
            return;
        }
        let input = xai_agent_lifecycle::TurnAbortInput::new(reason);
        for contributor in self.extension_registry.turn_lifecycle_contributors() {
            contributor.on_turn_abort(&input).await;
        }
    }
    /// Run the image-normalization pipeline (re-encode caps, min-side and
    /// integrity checks) and surface its outcomes: compression / re-encode
    /// fallback / dropped notices are appended to `text_out` (TEXT only —
    /// image data never enters a string) and mirrored as
    /// `ImageCompressed`/`ImageDropped` notifications. Returns the surviving
    /// images. Single owner of the notice/notify wiring, shared by the
    /// prompt path and the interjection drain.
    pub(crate) async fn normalize_images_with_notices(
        &self,
        text_out: &mut String,
        images: Vec<acp::ImageContent>,
        is_cursor: bool,
    ) -> Vec<acp::ImageContent> {
        let mut norm_result =
            crate::session::image_normalize::normalize_images(images, is_cursor).await;
        let user_images = std::mem::take(&mut norm_result.images);
        use crate::extensions::notification::ImageCompressedEntry;
        if !norm_result.compressed.is_empty() {
            text_out.push_str(&crate::session::image_normalize::render_compression_notice(
                &norm_result.compressed,
                is_cursor,
            ));
            let message = norm_result
                .compressed
                .iter()
                .map(|c| c.display())
                .collect::<Vec<_>>()
                .join("; ");
            let images = norm_result
                .compressed
                .iter()
                .map(ImageCompressedEntry::from)
                .collect();
            self.send_xai_notification(XaiSessionUpdate::ImageCompressed { images, message })
                .await;
        }
        if !norm_result.re_encode_fallbacks.is_empty() {
            text_out.push_str(
                &crate::session::image_normalize::render_re_encode_fallback_notice(
                    &norm_result.re_encode_fallbacks,
                    is_cursor,
                ),
            );
            self.send_xai_notification(XaiSessionUpdate::ImageCompressed {
                images: vec![],
                message: norm_result.re_encode_fallbacks.join(" "),
            })
            .await;
        }
        if let Some((notice, notes)) = crate::session::image_normalize::dropped_to_envelope(
            std::mem::take(&mut norm_result.dropped),
            is_cursor,
        ) {
            text_out.push_str(&notice);
            self.send_xai_notification(XaiSessionUpdate::ImageDropped { notes })
                .await;
        }
        user_images
    }
    pub(super) fn persist_host_turn_user_echo(&self, text: &str, input_origin: &InputOrigin) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        let mut chunk_meta = serde_json::Map::new();
        chunk_meta.insert(
            crate::session::storage::HOST_TURN_META_KEY.into(),
            serde_json::json!(true),
        );
        if input_origin
            .as_prompt_origin()
            .hide_user_echo_from_scrollback()
        {
            chunk_meta.insert("hideFromScrollback".into(), serde_json::json!(true));
        }
        let update = acp::SessionUpdate::UserMessageChunk(
            acp::ContentChunk::new(acp::ContentBlock::Text(acp::TextContent::new(
                text.to_string(),
            )))
            .meta(Some(chunk_meta)),
        );
        let notification_meta = self.build_notification_meta();
        let notification = acp::SessionNotification::new(self.session_info.id.clone(), update)
            .meta(notification_meta.as_object().cloned());
        let _ = self
            .notifications
            .persistence_tx
            .send(PersistenceMsg::Update(
                crate::session::storage::SessionUpdate::Acp(Box::new(notification)),
            ));
    }
    #[tracing::instrument(
        name = "session.handle_prompt",
        skip_all,
        fields(
            session_id = %self.session_info.id.0,
            prompt_id = %prompt_id,
            prompt_length = tracing::field::Empty,
            command_name = tracing::field::Empty,
            command_source = tracing::field::Empty,
        )
    )]
    pub(super) async fn handle_prompt(
        self: &Arc<Self>,
        prompt_id: &str,
        prompt_blocks: Vec<acp::ContentBlock>,
        prompt_mode: PromptMode,
        trace_gcs_config: Option<crate::session::repo_changes::TraceExportConfig>,
        artifact_tracker: Option<crate::upload::manifest::ArtifactTracker>,
        prompt_client_identifier: Option<String>,
        prompt_screen_mode: Option<String>,
        verbatim: bool,
        send_now: bool,
        json_schema: Option<serde_json::Value>,
        persist_ack: Option<oneshot::Sender<()>>,
        parsed_prompt_tx: Option<oneshot::Sender<ParsedPromptInfo>>,
    ) -> PromptTurnResult {
        self.handle_turn_input(TurnInputRequest {
            prompt_id: prompt_id.to_string(),
            input_origin: InputOrigin::from_prompt_id(prompt_id),
            prompt_blocks,
            prompt_mode,
            trace_gcs_config,
            artifact_tracker,
            client_identifier: prompt_client_identifier,
            screen_mode: prompt_screen_mode,
            verbatim,
            send_now,
            json_schema,
            persist_ack,
            parsed_prompt_tx,
            traceparent: None,
        })
        .await
    }
    pub(super) async fn handle_turn_input(
        self: &Arc<Self>,
        request: TurnInputRequest,
    ) -> PromptTurnResult {
        let span = tracing::info_span!(
            "session.handle_prompt",
            session_id = %self.session_info.id.0,
            prompt_id = %request.prompt_id,
            prompt_length = tracing::field::Empty,
            command_name = tracing::field::Empty,
            command_source = tracing::field::Empty,
        );
        if let Some(ref tp) = request.traceparent {
            xai_file_utils::trace_context::link_span_to_meta(
                &span,
                &serde_json::json!({ "traceparent": tp }),
            );
        }
        self.handle_turn_input_inner(request).instrument(span).await
    }
    async fn handle_turn_input_inner(
        self: &Arc<Self>,
        request: TurnInputRequest,
    ) -> PromptTurnResult {
        let _active = xai_grok_telemetry::activity::TURNS_ACTIVE.enter();
        let TurnInputRequest {
            prompt_id,
            input_origin,
            prompt_blocks,
            prompt_mode,
            trace_gcs_config,
            artifact_tracker,
            client_identifier: prompt_client_identifier,
            screen_mode: prompt_screen_mode,
            verbatim,
            send_now,
            json_schema,
            mut persist_ack,
            parsed_prompt_tx,
            traceparent: _,
        } = request;
        let prompt_id = prompt_id.as_str();
        let handle_prompt_start = std::time::Instant::now();
        self.chat_state_handle
            .record_turn_start(chrono::Utc::now().timestamp_millis());
        self.apply_supported_context_window_selection().await;
        // Allocate Codex's sticky-routing cell at the outer prompt boundary,
        // including manual `/compact` prompts that return before inference.
        // Auxiliary clients remain detached from this state; pre-turn compact
        // and main sampler requests intentionally share it.
        self.sampler_handle.begin_codex_turn();
        let prompt_length: usize = prompt_blocks
            .iter()
            .map(|b| match b {
                acp::ContentBlock::Text(t) => t.text.len(),
                _ => 0,
            })
            .sum();
        tracing::Span::current().record("prompt_length", prompt_length as i64);
        *self.active_skill.lock() = None;
        xai_grok_telemetry::unified_log::info(
            "shell.handle_prompt.start",
            Some(self.session_info.id.0.as_ref()),
            Some(serde_json::json!({
                "prompt_id": prompt_id,
                "block_count": prompt_blocks.len(),
            })),
        );
        let origin = input_origin.as_prompt_origin();
        let policy = input_origin.policy();
        if let Some(completion_id) = origin.completion_id() {
            self.mark_completions_reported(&[completion_id]).await;
            if let Some(reservations) = &self.tool_context.task_completion_reservations {
                reservations.release(completion_id);
            }
        }
        if policy.authority.is_human_intent() {
            self.invalidate_side_calls_for_new_prompt();
        }
        self.ensure_session_disk_writable().await?;
        self.signals_handle().increment_turn();
        let prompt_mode = self.resolve_turn_prompt_mode(&origin, prompt_mode);
        *self.turn_start_prompt_mode.lock() = prompt_mode;
        *self.turn_prompt_mode.lock() = prompt_mode;
        let _turn_active_guard =
            TurnActiveGuard::activate(self.tool_context.is_turn_active.as_ref());
        let _session_turn_active_guard = TurnActiveGuard::activate(Some(&self.session_turn_active));
        let turn_start_input =
            xai_agent_lifecycle::TurnStartInput::new(input_origin.is_synthetic());
        for contributor in self.extension_registry.turn_lifecycle_contributors() {
            contributor
                .on_turn_start_with_policy(&turn_start_input, policy)
                .await;
        }
        if let Ok(mut pending) = self.rewind_pending_prompt.lock()
            && let Some(prev_text) = pending.take()
        {
            let new_text = prompt_blocks.iter().fold(String::new(), |mut acc, b| {
                if let acp::ContentBlock::Text(t) = b {
                    acc.push_str(&t.text);
                }
                acc
            });
            if new_text.trim() == prev_text.trim() {
                self.signals_handle().record_regeneration();
            } else {
                self.signals_handle().record_edit_and_retry();
            }
        }
        if allows_direct_bash_execution(policy)
            && let Some(bash_command) = Self::extract_bash_command(&prompt_blocks)
        {
            return self
                .handle_direct_bash_command(prompt_id, bash_command, &prompt_blocks)
                .await;
        }
        let mut pending_skill_information: Option<String> = None;
        let original_prompt_text = prompt_blocks.iter().fold(String::new(), |mut acc, b| {
            if let acp::ContentBlock::Text(t) = b {
                acc.push_str(&t.text);
            }
            acc
        });
        {
            let mut state = self.turn_report.verification.borrow_mut();
            state.repair_blocked = super::verification::skip_repairs(&original_prompt_text);
            state.observe_only = json_schema.is_some()
                || std::env::var("OPENGROK_VERIFICATION").is_ok_and(|s| s == "observe");
        }
        let loop_fire_mode = if self.rebuild_spec.scheduler_background_loops {
            xai_grok_tools::implementations::grok_build::scheduler::create::LoopFireMode::Detached
        } else {
            xai_grok_tools::implementations::grok_build::scheduler::create::LoopFireMode::InSession
        };
        let (resolved, slash_skills, workflow_registry) = match policy.authority {
            InputAuthority::HumanIntent => {
                let slash_skills = self.slash_skills_for_resolve().await;
                let skill_rewrite = if crate::session::is_cursor_user_template(
                    &self.agent.borrow().definition().user_message_template,
                ) {
                    slash_commands::SkillSlashRewrite::Passthrough
                } else {
                    slash_commands::SkillSlashRewrite::RewriteToRun
                };
                let availability = self.command_availability().await;
                let (workflow_registry, named_workflows) = self
                    .named_workflow_snapshot();
                let resolved = slash_commands::resolve_human_intent(
                    prompt_blocks,
                    &slash_skills,
                    availability,
                    skill_rewrite,
                    &named_workflows,
                    loop_fire_mode,
                );
                (resolved, slash_skills, Some(workflow_registry))
            }
            InputAuthority::ModelAuthoredUntrusted | InputAuthority::RuntimeControl => {
                match crate::session::slash_authority::resolve(
                    policy.authority,
                    &prompt_blocks,
                    slash_commands::BUILTIN_COMMANDS,
                ) {
                    crate::session::slash_authority::AuthorityResolution::StaticBuiltin(
                        action,
                    ) => (Err(SlashCommandOutcome::Builtin(action)), Vec::new(), None),
                    crate::session::slash_authority::AuthorityResolution::ModelAuthoredSkillCandidate {
                        command_name,
                        args,
                    } if policy.authority == InputAuthority::ModelAuthoredUntrusted => {
                        let command_name = command_name.to_string();
                        let args = args.to_string();
                        let slash_skills = self.slash_skills_for_resolve().await;
                        let availability = self
                            .command_availability_for_skill_projection()
                            .await;
                        let bridge = self.tool_bridge_handle();
                        let has_skill_loader = bridge
                            .tool_for_kind(xai_grok_tools::types::tool::ToolKind::Read)
                            .await
                            .is_some()
                            || bridge
                                .tool_for_kind(xai_grok_tools::types::tool::ToolKind::Skill)
                                .await
                                .is_some();
                        let resolved = slash_commands::resolve_model_authored_skill(
                            prompt_blocks,
                            &command_name,
                            &args,
                            &slash_skills,
                            availability,
                            has_skill_loader,
                        );
                        (resolved, slash_skills, None)
                    }
                    crate::session::slash_authority::AuthorityResolution::ModelAuthoredSkillCandidate {
                        ..
                    } => {
                        unreachable!("runtime control cannot produce a model-authored candidate")
                    }
                    crate::session::slash_authority::AuthorityResolution::NotSlash
                    | crate::session::slash_authority::AuthorityResolution::Inert => {
                        (Ok(prompt_blocks), Vec::new(), None)
                    }
                    crate::session::slash_authority::AuthorityResolution::HumanIntent {
                        ..
                    } => {
                        unreachable!("non-human authority cannot resolve as HumanIntent")
                    }
                }
            }
        };
        let prompt_blocks = match resolved {
            Ok(blocks) => blocks,
            Err(SlashCommandOutcome::Builtin(action)) => {
                let text_block =
                    |text: String| acp::ContentBlock::Text(acp::TextContent::new(text));
                let slash_used = xai_grok_telemetry::events::SlashCommandUsed {
                    command: action.command_name().to_string(),
                    args_provided: action.args_provided(),
                };
                {
                    let span = tracing::Span::current();
                    span.record("command_name", action.command_name());
                    span.record("command_source", "builtin");
                }
                match action {
                    BuiltinAction::GoalSet {
                        objective,
                        token_budget,
                    } => {
                        xai_grok_telemetry::session_ctx::log_event(slash_used);
                        let reminder = self.setup_goal(&objective, token_budget).await;
                        vec![text_block(reminder)]
                    }
                    BuiltinAction::GoalResume => {
                        xai_grok_telemetry::session_ctx::log_event(slash_used);
                        match self.resume_goal().await {
                            GoalResumeOutcome::Inference { reminder, user_msg } => {
                                self.send_slash_command_output(&user_msg).await;
                                vec![text_block(reminder)]
                            }
                            GoalResumeOutcome::Message(msg) => {
                                self.persist_host_turn_user_echo(
                                    &original_prompt_text,
                                    &input_origin,
                                );
                                self.mark_front_message_committed().await;
                                self.send_host_turn_slash_command_output(&msg).await;
                                return ok_end_turn(0, None);
                            }
                        }
                    }
                    BuiltinAction::WorkflowLaunch { name, input } => {
                        let Some(workflow_registry) = workflow_registry.as_ref() else {
                            unreachable!("workflow slash commands require human authority")
                        };
                        self.persist_host_turn_user_echo(&original_prompt_text, &input_origin);
                        self.mark_front_message_committed().await;
                        let msg = self
                            .launch_named_workflow(workflow_registry, &name, &input)
                            .await;
                        self.send_host_turn_slash_command_output(&msg).await;
                        return ok_end_turn(0, None);
                    }
                    _ => {
                        if policy.authority.is_human_intent() {
                            self.persist_host_turn_user_echo(&original_prompt_text, &input_origin);
                        }
                        return self.execute_builtin_slash_command(action).await;
                    }
                }
            }
            Err(SlashCommandOutcome::SwarmPrompt { blocks }) => {
                self.enter_swarm_mode(crate::session::swarm_mode::SwarmModeTrigger::Task)
                    .await;
                blocks
            }
            Err(SlashCommandOutcome::InvokeSkill {
                blocks: original_blocks,
                skills: parsed_skills,
            }) => {
                if let Some(first) = parsed_skills.first() {
                    *self.active_skill.lock() = Some(first.name.clone());
                    let span = tracing::Span::current();
                    span.record("command_name", first.name.as_str());
                    span.record(
                        "command_source",
                        if first.plugin_name.is_some() {
                            "plugin"
                        } else {
                            "skill"
                        },
                    );
                }
                for sk in &parsed_skills {
                    xai_grok_telemetry::session_ctx::log_event(
                        xai_grok_telemetry::events::SlashCommandUsed {
                            command: sk.name.clone(),
                            args_provided: !sk.args.is_empty(),
                        },
                    );
                    xai_grok_telemetry::session_ctx::log_event(
                        xai_grok_telemetry::events::SkillDispatched {
                            skill_name: sk.name.clone(),
                            plugin_source: sk.plugin_name.clone(),
                            trigger: xai_grok_telemetry::events::SkillTrigger::SlashCommand,
                            skill_origin: sk.origin.clone(),
                        },
                    );
                    let skill_source = if sk.plugin_name.is_some() {
                        "plugin"
                    } else {
                        crate::session::telemetry::skill_source_label(
                            &sk.skill_path,
                            self.session_info.cwd.as_str(),
                        )
                    };
                    tracing::info_span!(
                        "skill.activated",
                        skill_name = %sk.name,
                        invocation_trigger = "slash_command",
                        skill_source = skill_source,
                    )
                    .in_scope(|| {});
                    if let Some(ref pname) = sk.plugin_name {
                        xai_grok_telemetry::session_ctx::log_event(
                            xai_grok_telemetry::events::PluginUsed {
                                plugin_id: pname.clone(),
                                plugin_name: pname.clone(),
                                skill_name: Some(sk.name.clone()),
                                hook_event: None,
                                success: true,
                            },
                        );
                        tracing::info_span!(
                            "plugin.used",
                            plugin_name = %pname,
                            skill_name = %sk.name,
                        )
                        .in_scope(|| {});
                    }
                }
                pending_skill_information = slash_commands::build_skill_information_for_refs(
                    &parsed_skills,
                    &slash_skills,
                    &self.session_id_string(),
                )
                .await;
                original_blocks
            }
        };
        *self.doom_loop_turn_tally.lock() = Default::default();
        self.retain_timed_out_image_strips_for_new_turn();
        self.turn_stream_drained.lock().clear();
        self.events.begin_turn();
        let model_id = self.current_model_id().await;
        let turn_number = self.chat_state_handle.get_prompt_index().await as u64;
        self.current_turn_number.set(turn_number);
        self.long_reasoning_turn_state
            .lock()
            .begin_turn(turn_number, model_id.clone());
        self.transient_retries_prompt_total.set(0);
        self.transient_episode_start.set(None);
        let yolo_mode = self.permissions.is_yolo_mode();
        let msg_count = self.chat_state_handle.get_conversation_len().await;
        let redirect_kind = if policy.authority.is_human_intent() {
            self.events.take_prior_redirect_kind()
        } else {
            None
        };
        self.emit_event(crate::session::events::Event::TurnStarted {
            session_id: self.session_id_string(),
            turn_number,
            model_id: model_id.clone(),
            yolo_mode,
            conversation_message_count: msg_count,
            session_relationship: crate::session::events::SessionRelationship::Primary,
            schema_version: crate::session::events::EVENT_SCHEMA_VERSION.into(),
            redirect_kind,
        });
        self.observability_bridge
            .emit(
                xai_tool_protocol::session_event::SessionEvent::TurnStarted {
                    turn_number,
                    model_id: model_id.clone(),
                    yolo_mode,
                },
            )
            .await;
        self.send_before_turn_event(xai_tool_protocol::turn_hook::BeforeTurnPayload {
            turn_number: self.chat_state_handle.get_prompt_index().await as u64,
            model_id: model_id.clone(),
            yolo_mode: self.permissions.is_yolo_mode(),
            conversation_message_count: msg_count,
            session_relationship: xai_tool_protocol::turn_hook::DEFAULT_SESSION_RELATIONSHIP
                .to_string(),
            schema_version: crate::session::events::EVENT_SCHEMA_VERSION.to_string(),
        })
        .await;
        let turn_idx = self.chat_state_handle.get_prompt_index().await as u64;
        xai_grok_telemetry::session_ctx::log_session_event(crate::agent::session_metrics::Turn {
            session_id: self.session_info.id.0.to_string(),
            turn_number: turn_idx,
        });
        let current_prompt_index = self.chat_state_handle.get_prompt_index().await;
        xai_grok_telemetry::session_ctx::begin_prompt_id();
        let mut chunk_meta = serde_json::Map::new();
        chunk_meta.insert("modelId".into(), serde_json::json!(model_id));
        chunk_meta.insert(
            "promptIndex".into(),
            serde_json::json!(current_prompt_index),
        );
        if origin.hide_user_echo_from_scrollback() {
            chunk_meta.insert("hideFromScrollback".into(), serde_json::json!(true));
        }
        if policy.authority == InputAuthority::ModelAuthoredUntrusted {
            chunk_meta.insert("syntheticReason".into(), serde_json::json!("agent_message"));
        }
        let user_chunk_meta = Some(chunk_meta);
        let text = prompt_blocks.iter().fold(String::new(), |mut acc, b| {
            if let acp::ContentBlock::Text(t) = b {
                acc.push_str(&t.text);
            }
            acc
        });
        let prompt_block = if policy.authority != InputAuthority::ModelAuthoredUntrusted {
            let prompt_gate_verdict = self
                .dispatch_prompt_submit_hook(
                    xai_grok_hooks::event::HookPayload::UserPromptSubmit {
                        prompt: Some(text.clone()),
                        subagent_type: self.subagent_type_label(),
                    },
                    Some(prompt_id),
                )
                .await;
            let decision = match prompt_gate_verdict.force_stop {
                Some(stop) => xai_grok_hooks::result::PromptDecision::Block {
                    reason: stop.reason,
                    hook_name: stop.hook_name,
                },
                None => prompt_gate_verdict.decision,
            };
            match (self.should_enforce_prompt_block(&policy), decision) {
                (true, xai_grok_hooks::result::PromptDecision::Block { reason, hook_name }) => {
                    Some((hook_name, reason))
                }
                (false, xai_grok_hooks::result::PromptDecision::Block { reason, hook_name }) => {
                    tracing::info!(%hook_name, %reason, "user_prompt_submit block ignored for non-user origin");
                    self.send_hook_annotation(
                            &format!(
                        "\u{26a0} Prompt block requested by {} (not enforced for this origin): {reason}",
                        xai_grok_hooks::config::hook_display_name(&hook_name)
                    ),
                        )
                        .await;
                    None
                }
                (_, xai_grok_hooks::result::PromptDecision::Allow) => None,
            }
        } else {
            None
        };
        if prompt_block.is_some() {
            if let Some(ack) = persist_ack.take() {
                let _ = ack.send(());
            }
        } else {
            self.chat_state_handle.increment_prompt_index();
            let trimmed = text.trim().to_string();
            if !trimmed.is_empty() {
                self.chat_state_handle.cache_prompt_text(trimmed);
            }
            *self.tool_context.prompt_index.lock().await = current_prompt_index;
            self.tool_context
                .active_message_parent_prompt_index
                .store(current_prompt_index, std::sync::atomic::Ordering::Release);
            self.file_state_tracker
                .begin_prompt(current_prompt_index)
                .await;
            let echo_mode = user_echo_mode_for_origin(prompt_id, &input_origin);
            for block in prompt_blocks.iter() {
                let update = acp::SessionUpdate::UserMessageChunk(
                    acp::ContentChunk::new(block.clone()).meta(user_chunk_meta.clone()),
                );
                let notification_meta = self.build_notification_meta();
                let notification =
                    acp::SessionNotification::new(self.session_info.id.clone(), update)
                        .meta(notification_meta.as_object().cloned());
                if echo_mode == UserEchoMode::PersistOnly {
                    let _ = self
                        .notifications
                        .persistence_tx
                        .send(PersistenceMsg::Update(
                            crate::session::storage::SessionUpdate::Acp(Box::new(notification)),
                        ));
                } else {
                    self.emit_notification_direct(notification).await;
                }
            }
            let crate::session::prompt_parser::ParsedPrompt {
                mut context,
                query,
                skill_information: skill_info,
                images: mut raw_images,
                files: user_files,
                is_cursor,
            } = match parse_prompt_with_skills(
                &prompt_blocks,
                self.tool_context.cwd.to_path_buf(),
                &self.session_info,
                verbatim,
                self.is_cursor_harness(),
                pending_skill_information.take().unwrap_or_default(),
            )
            .await
            {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!("Invalid prompt: {}", err.message);
                    return Err(err);
                }
            };
            let recovered = if policy.authority == InputAuthority::ModelAuthoredUntrusted {
                0
            } else {
                crate::session::placeholder_images::recover_orphan_placeholders(
                    &query,
                    &mut raw_images,
                    std::path::Path::new(&self.session_info.cwd),
                )
            };
            if recovered > 0 {
                tracing::info!(
                    session_id = %self.session_info.id,
                    recovered,
                    "server-side placeholder fallback: loaded orphan image(s) from disk",
                );
            }
            let query =
                crate::session::placeholder_images::strip_paths_from_image_placeholders(query);
            let query = if send_now && !verbatim {
                xai_interjection_core::frame_user_turn(
                    xai_interjection_core::INTERJECTION_NOTE,
                    &query,
                )
            } else {
                query
            };
            let user_images = self
                .normalize_images_with_notices(&mut context, raw_images, is_cursor)
                .await;
            let (query, extra_images) = if !self.is_cursor_harness() {
                let extraction = xai_grok_tools::util::base64_images::extract_base64_images(query);
                if extraction.images.is_empty() {
                    (extraction.text, Vec::new())
                } else {
                    let cleaned_text = extraction.text;
                    let count = extraction.images.len();
                    tracing::info!(
                        session_id = %self.session_info.id,
                        count,
                        "base64 images extracted from user query",
                    );
                    let acp_imgs: Vec<agent_client_protocol::ImageContent> = extraction
                        .images
                        .into_iter()
                        .map(|img| {
                            agent_client_protocol::ImageContent::new(img.data, img.mime_type)
                        })
                        .collect();
                    let nr =
                        crate::session::image_normalize::normalize_images(acp_imgs, false).await;
                    if !nr.re_encode_fallbacks.is_empty() {
                        tracing::warn!(
                            session_id = %self.session_info.id,
                            notes = %nr.re_encode_fallbacks.join(" "),
                            "Extracted user query image kept original after re-encode failure",
                        );
                    }
                    (cleaned_text, nr.images)
                }
            } else {
                (query, Vec::new())
            };
            let assembled = crate::session::prompt_parser::ParsedPrompt::assemble_parts_with_skills(
                &context,
                &query,
                &skill_info,
                is_cursor,
            );
            let pre_truncation_text = assembled.clone();
            let (user_message, truncated_local_path) = if verbatim {
                (assembled, None)
            } else {
                self.maybe_truncate_large_prompt_with_skills(
                    context,
                    query,
                    skill_info,
                    is_cursor,
                    current_prompt_index,
                )
                .await
            };
            let was_truncated = truncated_local_path.is_some();
            if let Some(tx) = parsed_prompt_tx {
                let _ = tx.send(ParsedPromptInfo {
                    text: user_message.clone(),
                    full_text: if was_truncated {
                        Some(pre_truncation_text)
                    } else {
                        None
                    },
                    local_path: truncated_local_path,
                });
            }
            // A session created before Codex login may still have an unbound,
            // fail-closed title client. Adopt isolated Codex OAuth before queuing
            // the first content chunk so the resolver-refresh message reaches the
            // persistence actor ahead of title generation on the same FIFO.
            let summary_auth_provider = self
                .chat_state_handle
                .get_sampling_config()
                .await
                .map(|config| config.provider)
                .unwrap_or_default();
            let summary_auth_type = self.chat_state_handle.get_credentials().await.auth_type;
            if turn_auth_refresh_route(summary_auth_provider, summary_auth_type, false)
                == TurnAuthRefreshRoute::CodexOAuth
            {
                self.refresh_token_if_expired().await;
            }
            let _ = self
                .notifications
                .persistence_tx
                .send(PersistenceMsg::ContentChunk(PersistenceContentChunk::new(
                    prompt_blocks.to_vec(),
                )));
            let active_sampling = self.chat_state_handle.get_sampling_config().await;
            let model_id = active_sampling
                .as_ref()
                .map(|c| c.model.clone())
                .unwrap_or_default();
            let accepts_images = crate::model_image_input::model_accepts_images(&model_id);
            if self.telemetry_enabled || xai_grok_telemetry::external::is_active() {
                let effective_client_identifier =
                    prompt_client_identifier.or_else(|| self.client_identifier.clone());
                let ev = xai_grok_telemetry::events::PromptSubmitted {
                    prompt_length: user_message.len(),
                    model_id,
                    client_identifier: effective_client_identifier,
                    screen_mode: prompt_screen_mode,
                    prompt_text: None,
                };
                xai_grok_telemetry::session_ctx::log_event_dual(self.telemetry_enabled, ev);
            }
            self.retry_auth_required_servers().await;
            self.retry_unreachable_servers().await;
            self.maybe_inject_mcp_reminder().await;
            self.maybe_inject_date_rollover_reminder().await;
            if matches!(&origin, super::super::PromptOrigin::User) {
                self.maybe_inject_user_info_update_reminder().await;
                self.maybe_inject_project_rules_update_reminder().await;
            }
            self.inject_plan_mode_reminders().await;
            self.inject_resumed_tasks_reminder();
            if matches!(&origin, super::super::PromptOrigin::User) {
                if let Some(gate) = &self.tool_context.task_wake_suppressed {
                    gate.set(false);
                }
                xai_grok_telemetry::unified_log::info(
                    "shell.task_wake.gate_cleared",
                    Some(self.session_info.id.0.as_ref()),
                    Some(serde_json::json!({ "reason": "handle_prompt_user_start" })),
                );
                self.consume_deferred_completions_for_user_turn().await;
            }
            self.drain_between_turn_completions().await;
            self.inject_workflow_status_reminder().await;
            let user_message = if user_images.is_empty() && extra_images.is_empty() {
                user_message
            } else if self.is_cursor_harness() {
                self.transcribe_user_images(user_message, &user_images)
                    .await?
            } else if !accepts_images {
                let mut message = user_message;
                if !message.is_empty() {
                    message.push_str("\n\n");
                }
                message.push_str(crate::model_image_input::TEXT_ONLY_MODEL_IMAGE_ERROR);
                message
            } else {
                let session_dir = crate::session::persistence::ensure_owner_only_session_dir(
                    &crate::session::info::Info {
                        id: self.session_info.id.clone(),
                        cwd: self.session_info.cwd.clone(),
                    },
                )
                .map_err(|e| {
                    acp::Error::internal_error().data(format!("failed to create session dir: {e}"))
                })?;
                crate::session::image_describe::persist_and_prepend_image_files(
                    &session_dir,
                    &user_images,
                    &user_message,
                )
                .map_err(|e| {
                    acp::Error::internal_error()
                        .data(format!("failed to save user images to assets dir: {e}"))
                })?
            };
            let attached_image_refs = if self.is_cursor_harness() || !accepts_images {
                Vec::new()
            } else {
                crate::session::placeholder_images::attached_image_references(&user_images)
            };
            self.tool_bridge_handle()
                .update_resource(xai_grok_tools::types::resources::ImageGenerationTurnId(
                    uuid::Uuid::now_v7().to_string(),
                ))
                .await;
            self.tool_bridge_handle()
                .update_resource(xai_grok_tools::types::resources::AttachedImages(
                    attached_image_refs,
                ))
                .await;

            {
                if trace_gcs_config.is_some() {
                    self.chat_state_handle.begin_turn_capture();
                }
                let mut user_chat = match origin {
                    super::super::PromptOrigin::TaskCompleted { .. } => {
                        ConversationItem::task_completed(user_message)
                    }
                    super::super::PromptOrigin::SubagentCompleted { .. } => {
                        ConversationItem::subagent_completed(user_message)
                    }
                    super::super::PromptOrigin::ParentAgentMessage { .. } => {
                        ConversationItem::agent_message(user_message)
                    }
                    super::super::PromptOrigin::AgentMessage { .. } => {
                        ConversationItem::agent_message(user_message)
                    }
                    super::super::PromptOrigin::PeerSessionMessage { .. } => {
                        // Same chat-state treatment as team agent mail: a
                        // synthetic user item flagged as model-authored input.
                        ConversationItem::agent_message(user_message)
                    }
                    super::super::PromptOrigin::WorkflowCompleted { .. } => {
                        ConversationItem::notification_drain(user_message)
                    }
                    super::super::PromptOrigin::NotificationDrain => {
                        ConversationItem::notification_drain(user_message)
                    }
                    super::super::PromptOrigin::GoalSummary => {
                        ConversationItem::goal_summary(user_message)
                    }
                    super::super::PromptOrigin::GoalClassifierNudge => {
                        ConversationItem::goal_classifier_nudge(user_message)
                    }
                    super::super::PromptOrigin::SchedulerFired => {
                        ConversationItem::scheduler_fired(user_message)
                    }
                    super::super::PromptOrigin::PlanResume => ConversationItem::user(user_message),
                    super::super::PromptOrigin::User => {
                        let mut item = ConversationItem::user(
                            self.maybe_apply_interrupt_envelope(user_message, verbatim),
                        );
                        if let Some(interrupt) =
                            self.events.take_prior_interrupt_category().and_then(
                                crate::session::events::prior_turn_interrupt_from_cancellation,
                            )
                        {
                            item.set_prior_turn_interrupt(interrupt);
                        }
                        item
                    }
                };
                user_chat.set_prompt_index(current_prompt_index);
                if !self.is_cursor_harness() && accepts_images {
                    for image in &user_images {
                        user_chat.add_image(pick_user_image_url(image));
                    }
                    for image in &extra_images {
                        user_chat
                            .add_image(format!("data:{};base64,{}", image.mime_type, image.data));
                    }
                }
                if !self.is_cursor_harness()
                    && !user_files.is_empty()
                    && let Some(cfg) = active_sampling.as_ref()
                {
                    for file in &user_files {
                        if crate::session::prompt_parser::backend_accepts_media_mime(
                            cfg.provider,
                            cfg.api_backend,
                            &file.mime_type,
                        ) {
                            user_chat.add_file(
                                file.filename.clone(),
                                format!("data:{};base64,{}", file.mime_type, file.data),
                            );
                        }
                    }
                }
                if self
                    .chat_state_handle
                    .push_user_message_and_ack(user_chat)
                    .await
                    .is_some()
                {
                    self.mark_front_message_committed().await;
                    let (flush_tx, flush_rx) = oneshot::channel();
                    if self
                        .notifications
                        .persistence_tx
                        .send(PersistenceMsg::FlushAndAck {
                            respond_to: flush_tx,
                        })
                        .is_ok()
                        && matches!(flush_rx.await, Ok(Ok(())))
                    {
                        if let Some(ack) = persist_ack {
                            let _ = ack.send(());
                        }
                    } else {
                        tracing::error!(
                            session_id = %self.session_info.id.0,
                            prompt_id = %prompt_id,
                            "user prompt flush barrier failed"
                        );
                    }
                } else {
                    tracing::error!(
                        session_id = %self.session_info.id.0,
                        prompt_id = %prompt_id,
                        "user prompt commit skipped: chat-state actor unavailable"
                    );
                }
            }
        }
        let turn_scope_guard =
            TurnSubagentScopeGuard::new(self.current_prompt_id.clone(), prompt_id.to_string());
        self.open_subagent_spawn_admission();
        let turn_model_id = self.current_model_id().await;
        let doom_event_model = turn_model_id.clone();
        let turn_timer = std::time::Instant::now();
        let mut result = if let Some((hook_name, reason)) = prompt_block {
            self.state.lock().await.arm_hook_block_hold();
            if let Some(kind) = redirect_kind {
                self.events.set_prior_redirect_kind(kind);
            }
            xai_grok_telemetry::session_ctx::log_event(xai_grok_telemetry::events::HookBlocked {
                hook_name: hook_name.clone(),
                cause: xai_grok_telemetry::events::HookBlockCause::PromptBlocked,
            });
            self.send_hook_annotation(&format!(
                "\u{26a0} Prompt blocked by {}: {reason}",
                xai_grok_hooks::config::hook_display_name(&hook_name)
            ))
            .await;
            Ok(TurnOutcome::Cancelled {
                category: Some(crate::session::events::CancellationCategory::HookDenied),
                context: Some(crate::session::commands::CancellationContext {
                    hook_name: Some(hook_name),
                    reason: Some(reason),
                    ..Default::default()
                }),
            })
        } else {
            let mut round_trace = trace_gcs_config;
            let mut round_artifact = artifact_tracker;
            let mut swarm_rate_limit_attempt = 0u32;
            let mut stop_continuations_this_turn: u32 = 0;
            let mut goal_continuation_round = matches!(
                origin,
                crate::session::PromptOrigin::GoalSummary
                    | crate::session::PromptOrigin::GoalClassifierNudge
            );
            let mut salvage =
                super::length_salvage::LengthSalvage::new(self.length_salvage_budget());
            let mut compaction_refills = AutoCompactionRefillGuard::default();
            loop {
                let round_goal_id = self.goal_tracker.lock().snapshot().and_then(|goal| {
                    (goal.status == crate::session::goal_tracker::GoalStatus::Active)
                        .then(|| goal.goal_id.clone())
                });
                let tools_before_round = self.events.tool_count_this_turn();
                let mut transport_calls_this_round = 0;
                if self.goal_harness_enabled() {
                    let goal_loop_active = self.goal_tracker.lock().status()
                        == Some(crate::session::goal_tracker::GoalStatus::Active);
                    self.set_goal_loop_active_resource(goal_loop_active).await;
                }
                let mut round = self
                    .process_conversation_turn_with_recovery_tracking(
                        prompt_id,
                        round_trace.take(),
                        round_artifact.take(),
                        json_schema.clone(),
                        &mut salvage,
                        &mut compaction_refills,
                        &mut transport_calls_this_round,
                    )
                    .await;
                if is_rate_limited_turn_result(&round)
                    && let Some(status_tx) = self.startup_hints.subagent_status_tx.clone()
                {
                    swarm_rate_limit_attempt = swarm_rate_limit_attempt.saturating_add(1);
                    let subagent_id = self.session_info.id.0.to_string();
                    let (decision_tx, mut decision_rx) = mpsc::unbounded_channel();
                    if status_tx
                        .send(SubagentStatusEvent::RateLimitWaiting {
                            subagent_id: subagent_id.clone(),
                            attempt: swarm_rate_limit_attempt,
                            decision_tx,
                        })
                        .is_err()
                    {
                        break round;
                    }
                    tracing::warn!(
                        session_id = % self.session_info.id.0,
                        attempt = swarm_rate_limit_attempt,
                        "swarm subagent rate limited; awaiting scheduler decision"
                    );
                    match decision_rx.recv().await {
                        Some(SubagentRateLimitDecision::Retry) => {
                            let _ = status_tx.send(SubagentStatusEvent::RateLimitRetrying {
                                subagent_id,
                                attempt: swarm_rate_limit_attempt,
                            });
                            continue;
                        }
                        Some(SubagentRateLimitDecision::Fail) | None => break round,
                    }
                }
                if !matches!(round, Ok(TurnOutcome::Completed { .. })) {
                    break round;
                }
                if self.startup_hints.is_subagent
                    && json_schema.as_ref().is_some_and(|schema| {
                        schema["title"] == "OpenGrokTaskReport"
                            && *schema
                                == xai_grok_tools::implementations::grok_build::task::report_schema(
                                )
                    })
                    && let Ok(TurnOutcome::Completed {
                        structured_output: Some(report),
                        ..
                    }) = &mut round
                    && let Ok(value) = report
                    && let Err(reason) = self.validate_child_report(value).await
                {
                    *report = Err(reason);
                }
                if matches!(
                    round,
                    Ok(TurnOutcome::Completed {
                        stop: CompletedStop::Refusal(_),
                        ..
                    })
                ) {
                    self.auto_pause_goal_if_active_with_message(
                        crate::session::goal_tracker::GoalPauseReason::Infra,
                        "The model provider refused this goal round. Use /goal resume to retry."
                            .to_string(),
                    )
                    .await;
                    break round;
                }
                let used_tool = self
                    .events
                    .tool_count_this_turn()
                    .saturating_sub(tools_before_round)
                    .saturating_sub(transport_calls_this_round)
                    > 0;
                // Real tool execution clears the streak even on a user round.
                // Assess no-tool strikes after completion and budget evaluation.
                if used_tool && let Some(goal_id) = round_goal_id.as_deref() {
                    self.pause_goal_after_no_tool_continuation(goal_id, true)
                        .await;
                }
                let goal_active = laziness_injection_active(
                    self.goal_harness_enabled(),
                    self.goal_tracker.lock().status(),
                );
                if goal_active {
                    if self.has_runnable_queued_user_row().await {
                        xai_grok_telemetry::unified_log::info(
                            "shell.goal.yielded_to_queued_input",
                            Some(self.session_info.id.0.as_ref()),
                            Some(serde_json::json!({ "prompt_id": prompt_id })),
                        );
                        break round;
                    }
                    if input_origin.is_synthetic() || !self.has_pending_goal_continuation().await {
                        let decision = if self.goal_runs_on_workflow_engine() {
                            self.run_goal_round_end().await
                        } else {
                            self.run_goal_round_end_legacy().await
                        };
                        if let GoalRoundDecision::Continue(directive) = decision {
                            if goal_continuation_round
                                && !used_tool
                                && let Some(goal_id) = round_goal_id.as_deref()
                                && self
                                    .pause_goal_after_no_tool_continuation(goal_id, false)
                                    .await
                            {
                                break round;
                            }
                            salvage.round_boundary();
                            self.turn_report.verification.borrow_mut().revised = true;
                            self.inject_goal_continuation_message(directive).await;
                            goal_continuation_round = true;
                            continue;
                        }
                    }
                }
                match self
                    .run_stop_gate(prompt_id, stop_continuations_this_turn)
                    .await
                {
                    StopGateDecision::AllowStop => {
                        self.turn_report.verification.borrow_mut().accepted = matches!(
                            &round,
                            Ok(TurnOutcome::Completed {
                                stop: CompletedStop::EndTurn,
                                ..
                            })
                        );
                        break round;
                    }
                    StopGateDecision::KeepWorking { feedback } => {
                        self.turn_report.verification.borrow_mut().revised = true;
                        stop_continuations_this_turn += 1;
                        goal_continuation_round = false;
                        salvage.round_boundary();
                        self.chat_state_handle
                            .push_user_message(ConversationItem::stop_hook_feedback(feedback));
                    }
                }
            }
        };
        if matches!(
            result,
            Ok(TurnOutcome::Cancelled { .. }) | Ok(TurnOutcome::MaxTurnsReached { .. })
        ) {
            self.cancel_running_turn_subagents(prompt_id);
        }
        let mut flush_error = self.flush_to_disk().await.err();
        self.file_state_tracker
            .end_prompt(&self.tool_context.fs, current_prompt_index)
            .await;
        if let Some(mut rewind_point) = self
            .file_state_tracker
            .get_rewind_point(current_prompt_index)
            .await
        {
            rewind_point.normalize_to_relative(self.tool_context.cwd.as_ref());
            let _ = self
                .notifications
                .persistence_tx
                .send(PersistenceMsg::RewindPoint(rewind_point));
            if flush_error.is_none() {
                flush_error = self.flush_to_disk().await.err();
            }
        }
        if matches!(
            &result,
            Ok(TurnOutcome::Completed { .. }) | Ok(TurnOutcome::StationarityEnded { .. })
        ) && let Err(error) = self.disk_full_acp_error(flush_error.as_ref())
        {
            result = Err(error);
        }
        let turn_duration_ms =
            super::turn_task::elapsed_ms_saturating(turn_timer, std::time::Instant::now());
        let handle_prompt_elapsed_ms = handle_prompt_start.elapsed().as_millis() as u64;
        xai_grok_telemetry::unified_log::info(
            "shell.handle_prompt.done",
            Some(self.session_info.id.0.as_ref()),
            Some(serde_json::json!({
                "prompt_id": prompt_id,
                "total_elapsed_ms": handle_prompt_elapsed_ms,
                "turn_elapsed_ms": turn_duration_ms,
                "pre_turn_ms": handle_prompt_elapsed_ms.saturating_sub(turn_duration_ms),
                "ok": result.is_ok(),
            })),
        );
        let turn_tool_count = self.events.tool_count_this_turn();
        let bridge_outcome = turn_result_to_hook_outcome(&result);
        self.observability_bridge
            .emit(xai_tool_protocol::session_event::SessionEvent::TurnEnded {
                turn_number: current_prompt_index as u64,
                outcome: bridge_outcome,
                duration_ms: turn_duration_ms,
                tool_call_count: turn_tool_count,
                model_id: turn_model_id.clone(),
            })
            .await;
        match &result {
            Ok(TurnOutcome::Completed { stop, .. }) => {
                self.emit_turn_ended(
                    crate::session::events::TurnOutcomeLabel::Completed,
                    None,
                    None,
                );
                if let CompletedStop::Refusal(explanation) = stop {
                    self.report_turn_end(
                        prompt_id,
                        TurnEnd::Failed {
                            error: xai_grok_hooks::event::StopFailureKind::InvalidRequest,
                            error_details: None,
                            last_assistant_message: (!explanation.is_empty())
                                .then(|| explanation.clone()),
                        },
                    );
                }
                self.send_after_turn_event(xai_tool_protocol::turn_hook::AfterTurnPayload {
                    turn_number: current_prompt_index as u64,
                    outcome: xai_tool_protocol::turn_hook::TurnHookOutcome::Completed,
                    duration_ms: turn_duration_ms,
                    tool_call_count: turn_tool_count,
                    model_id: turn_model_id.clone(),
                    written_repo_paths: Vec::new(),
                    cancellation_category: None,
                    cancellation_context: None,
                })
                .await;
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::TurnCompleted {
                        outcome: xai_grok_telemetry::events::Outcome::Completed,
                        duration_ms: turn_duration_ms,
                        tool_call_count: turn_tool_count,
                        model_id: turn_model_id,
                        cancellation_category: None,
                        error_category: None,
                    },
                );
            }
            Ok(TurnOutcome::StationarityEnded { .. }) => {
                self.emit_turn_ended(
                    crate::session::events::TurnOutcomeLabel::Completed,
                    None,
                    None,
                );
                self.send_after_turn_event(xai_tool_protocol::turn_hook::AfterTurnPayload {
                    turn_number: current_prompt_index as u64,
                    outcome: xai_tool_protocol::turn_hook::TurnHookOutcome::Completed,
                    duration_ms: turn_duration_ms,
                    tool_call_count: turn_tool_count,
                    model_id: turn_model_id.clone(),
                    written_repo_paths: Vec::new(),
                    cancellation_category: Some("action_stationarity".to_string()),
                    cancellation_context: None,
                })
                .await;
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::TurnCompleted {
                        outcome: xai_grok_telemetry::events::Outcome::Completed,
                        duration_ms: turn_duration_ms,
                        tool_call_count: turn_tool_count,
                        model_id: turn_model_id,
                        cancellation_category: Some("action_stationarity".to_string()),
                        error_category: None,
                    },
                );
            }
            Ok(TurnOutcome::Cancelled { category, context }) => {
                let context_json = context.as_ref().and_then(|c| serde_json::to_value(c).ok());
                self.emit_turn_ended(
                    crate::session::events::TurnOutcomeLabel::Cancelled,
                    *category,
                    context_json.clone(),
                );
                if let Some(cause) = category
                    && crate::session::events::prior_turn_interrupt_from_cancellation(*cause)
                        .is_some()
                {
                    self.events.set_prior_interrupt_category(*cause);
                }
                self.send_after_turn_event(xai_tool_protocol::turn_hook::AfterTurnPayload {
                    turn_number: current_prompt_index as u64,
                    outcome: xai_tool_protocol::turn_hook::TurnHookOutcome::Cancelled,
                    duration_ms: turn_duration_ms,
                    tool_call_count: turn_tool_count,
                    model_id: turn_model_id.clone(),
                    written_repo_paths: Vec::new(),
                    cancellation_category: cancellation_category_to_wire_string(*category),
                    cancellation_context: context_json,
                })
                .await;
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::TurnCompleted {
                        outcome: xai_grok_telemetry::events::Outcome::Cancelled,
                        duration_ms: turn_duration_ms,
                        tool_call_count: turn_tool_count,
                        model_id: turn_model_id,
                        cancellation_category: category.map(|c| format!("{c:?}")),
                        error_category: None,
                    },
                );
            }
            Ok(TurnOutcome::MaxTurnsReached { limit }) => {
                tracing::info!(limit, "turn ended: max_turns reached");
                self.emit_turn_ended(
                    crate::session::events::TurnOutcomeLabel::Cancelled,
                    None,
                    Some(serde_json::json!({
                        "reason": "max_turns_reached",
                        "limit": limit,
                    })),
                );
                self.send_after_turn_event(xai_tool_protocol::turn_hook::AfterTurnPayload {
                    turn_number: current_prompt_index as u64,
                    outcome: xai_tool_protocol::turn_hook::TurnHookOutcome::Cancelled,
                    duration_ms: turn_duration_ms,
                    tool_call_count: turn_tool_count,
                    model_id: turn_model_id.clone(),
                    written_repo_paths: Vec::new(),
                    cancellation_category: None,
                    cancellation_context: Some(serde_json::json!({
                        "reason": "max_turns_reached",
                        "limit": limit,
                    })),
                })
                .await;
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::TurnCompleted {
                        outcome: xai_grok_telemetry::events::Outcome::Cancelled,
                        duration_ms: turn_duration_ms,
                        tool_call_count: turn_tool_count,
                        model_id: turn_model_id,
                        cancellation_category: Some("max_turns_reached".to_string()),
                        error_category: None,
                    },
                );
            }
            Err(err) => {
                self.emit_turn_ended(crate::session::events::TurnOutcomeLabel::Error, None, None);
                self.send_after_turn_event(xai_tool_protocol::turn_hook::AfterTurnPayload {
                    turn_number: current_prompt_index as u64,
                    outcome: xai_tool_protocol::turn_hook::TurnHookOutcome::Error,
                    duration_ms: turn_duration_ms,
                    tool_call_count: turn_tool_count,
                    model_id: turn_model_id.clone(),
                    written_repo_paths: Vec::new(),
                    cancellation_category: None,
                    cancellation_context: None,
                })
                .await;
                let error_category = Self::classify_turn_error(err);
                xai_grok_telemetry::session_ctx::log_session_event(
                    xai_grok_telemetry::events::ApiError {
                        error_category: error_category.clone(),
                        model_id: turn_model_id.clone(),
                        status_code: None,
                        duration_ms: Some(turn_duration_ms),
                    },
                );
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::TurnCompleted {
                        outcome: xai_grok_telemetry::events::Outcome::Error,
                        duration_ms: turn_duration_ms,
                        tool_call_count: turn_tool_count,
                        model_id: turn_model_id,
                        cancellation_category: None,
                        error_category: Some(error_category),
                    },
                );
                self.report_turn_end(
                    prompt_id,
                    TurnEnd::Failed {
                        error: Self::stop_failure_error_type(err),
                        error_details: Self::turn_error_detail(err),
                        last_assistant_message: Some(Self::format_turn_error_message(err)),
                    },
                );
            }
        }
        xai_grok_telemetry::session_ctx::log_session_event(
            crate::agent::session_metrics::TurnCompletedLifecycle {
                session_id: self.session_info.id.0.to_string(),
                turn_number: current_prompt_index as u64,
            },
        );
        let doom_tally = std::mem::take(&mut *self.doom_loop_turn_tally.lock());
        if doom_tally.detected() {
            let summary = doom_tally.detection_summary();
            xai_grok_telemetry::session_ctx::log_session_event(
                crate::agent::session_metrics::DoomLoopDetected {
                    session_id: self.session_info.id.0.to_string(),
                    turn_number: current_prompt_index as u64,
                    trigger_count: doom_tally.triggers.len() as u32,
                    detector_kinds: summary.detector_kinds,
                    channels: summary.channels,
                    tightest_tail_threshold: summary.tightest_tail_threshold,
                    max_exact_sequence_tokens: summary.max_exact_sequence_tokens,
                    max_exact_repeat_count: summary.max_exact_repeat_count,
                    recovery_attempts: doom_tally.attempts,
                    model: doom_event_model.clone(),
                },
            );
        }
        if doom_tally.fired() {
            xai_grok_telemetry::session_ctx::log_session_event(
                crate::agent::session_metrics::DoomLoopRecovery {
                    session_id: self.session_info.id.0.to_string(),
                    turn_number: current_prompt_index as u64,
                    attempts: doom_tally.attempts,
                    accepted_after_budget: doom_tally.accepted_after_budget,
                    top_trigger: doom_tally.top_trigger,
                    model: doom_event_model.clone(),
                },
            );
        }
        self.emit_long_reasoning_turn_event();
        match &result {
            Ok(TurnOutcome::Completed { .. }) | Ok(TurnOutcome::StationarityEnded { .. }) => {
                for contributor in self.extension_registry.turn_lifecycle_contributors() {
                    contributor
                        .on_turn_done(&xai_agent_lifecycle::TurnDoneInput)
                        .await;
                }
            }
            Ok(TurnOutcome::Cancelled { .. }) | Ok(TurnOutcome::MaxTurnsReached { .. }) => {
                self.notify_turn_abort(
                    self.turn_report.epoch(),
                    xai_agent_lifecycle::TurnAbortReason::Interrupted,
                )
                .await;
            }
            Err(err) => {
                let message = err.to_string();
                let input = xai_agent_lifecycle::TurnErrorInput { message: &message };
                for contributor in self.extension_registry.turn_lifecycle_contributors() {
                    contributor.on_turn_error(&input).await;
                }
            }
        }
        let usage = self.freeze_prompt_usage(prompt_id).await;
        self.persist_live_usage().await;
        drop(turn_scope_guard);
        match result {
            Ok(outcome) => {
                self.chat_state_handle.flush();
                let total_tokens = self.chat_state_handle.get_total_tokens().await;
                let (stop_reason, mut snapshot, completion_kind, structured_output) = match outcome
                {
                    TurnOutcome::Completed {
                        snapshot,
                        structured_output,
                        stop,
                        ..
                    } => (
                        match stop {
                            CompletedStop::Refusal(_) => acp::StopReason::Refusal,
                            CompletedStop::MaxTokens => acp::StopReason::MaxTokens,
                            CompletedStop::EndTurn => acp::StopReason::EndTurn,
                        },
                        *snapshot,
                        PromptCompletionKind::Completed,
                        structured_output,
                    ),
                    TurnOutcome::StationarityEnded { snapshot, .. } => (
                        acp::StopReason::EndTurn,
                        *snapshot,
                        PromptCompletionKind::StationarityEnded,
                        None,
                    ),
                    TurnOutcome::Cancelled { category, context } => (
                        acp::StopReason::Cancelled,
                        None,
                        PromptCompletionKind::Cancelled { category, context },
                        None,
                    ),
                    TurnOutcome::MaxTurnsReached { limit } => (
                        acp::StopReason::Cancelled,
                        None,
                        PromptCompletionKind::MaxTurnsReached { limit },
                        None,
                    ),
                };
                if let Some(snapshot) = snapshot.as_mut() {
                    self.apply_prompt_modes_to_snapshot(snapshot);
                }
                Ok(crate::session::commands::PromptTurnOk {
                    stop_reason,
                    total_tokens,
                    turn_snapshot: snapshot,
                    completion_kind,
                    structured_output,
                    usage,
                    tool_overrides: None,
                })
            }
            Err(e) => Err(crate::sampling::error::attach_prompt_usage(e, usage)),
        }
    }
    /// Wait for turn-blocking subagents (up to 120s on the turn task),
    /// snapshot, clear sticky. Background children never gate the drain: the
    /// prompt report is marked incomplete immediately and their spend reaches
    /// the session ledger when they finish.
    /// Cancel intentionally skips this multi-second drain (actor-loop safety).
    #[tracing::instrument(
        name = "session.freeze_prompt_usage",
        skip_all,
        fields(session_id = %self.session_info.id.0, prompt_id = %prompt_id)
    )]
    pub(super) async fn freeze_prompt_usage(
        &self,
        prompt_id: &str,
    ) -> Option<crate::extensions::notification::PromptUsage> {
        self.freeze_prompt_usage_bounded(prompt_id, SUBAGENT_USAGE_DRAIN)
            .await
    }
    /// [`freeze_prompt_usage`] with an explicit drain bound, for tests.
    pub(super) async fn freeze_prompt_usage_bounded(
        &self,
        prompt_id: &str,
        max_wait: std::time::Duration,
    ) -> Option<crate::extensions::notification::PromptUsage> {
        let drain = self
            .drain_subagent_usage_for_prompt_bounded(prompt_id, max_wait)
            .await;
        self.finalize_usage_from_outcome(prompt_id, drain).await
    }
    /// Waits for turn-blocking folds only.
    /// `fail_closed` on timeout or query failure; sticky and `background_live`
    /// are report-level only (no ledger mark). Must run on the turn task (not
    /// the session actor loop) so folds can land.
    pub(super) async fn drain_subagent_usage_for_prompt_bounded(
        &self,
        prompt_id: &str,
        max_wait: std::time::Duration,
    ) -> UsageDrainOutcome {
        let Some(tx) = &self.tool_context.subagent_event_tx else {
            return UsageDrainOutcome {
                fail_closed: false,
                background_live: false,
                sticky_report: false,
            };
        };
        let coordinator_gone = || {
            tracing::warn!(
                prompt_id,
                "outstanding subagent query failed; treating usage as incomplete"
            );
            UsageDrainOutcome {
                fail_closed: true,
                background_live: false,
                sticky_report: false,
            }
        };
        let (respond_to, rx) = tokio::sync::oneshot::channel();
        if tx
            .send(SubagentEvent::WaitPromptDrained(
                SubagentWaitPromptDrainedRequest {
                    parent_session_id: self.session_id_string(),
                    prompt_id: prompt_id.to_string(),
                    respond_to,
                },
            ))
            .is_err()
        {
            return coordinator_gone();
        }
        match tokio::time::timeout(max_wait, rx).await {
            Ok(Ok(reply)) => UsageDrainOutcome {
                fail_closed: false,
                background_live: reply.background_live,
                sticky_report: reply.subagent_usage_not_applied,
            },
            Ok(Err(_)) => coordinator_gone(),
            Err(_) => {
                tracing::warn!(
                    prompt_id,
                    max_wait_ms = max_wait.as_millis() as u64,
                    "subagent usage drain timed out; usage may under-count"
                );
                UsageDrainOutcome {
                    fail_closed: true,
                    background_live: false,
                    sticky_report: false,
                }
            }
        }
    }
    pub(super) async fn snapshot_prompt_usage_marked(
        &self,
        incomplete: bool,
    ) -> Option<crate::extensions::notification::PromptUsage> {
        let actor_background_spend = self
            .unattributed_background_usage
            .swap(false, std::sync::atomic::Ordering::Relaxed);
        let shared_background_spend = self
            .tool_context
            .unattributed_background_usage
            .swap(false, std::sync::atomic::Ordering::Relaxed);
        let incomplete = incomplete || actor_background_spend || shared_background_spend;
        match self.chat_state_handle.try_get_prompt_usage().await {
            Ok(ledger) => {
                let incomplete = incomplete || ledger.as_ref().is_some_and(|l| l.incomplete);
                crate::extensions::notification::PromptUsage::project_from_ledger(
                    ledger.as_ref(),
                    incomplete,
                )
            }
            Err(()) => {
                crate::extensions::notification::PromptUsage::project_from_ledger(None, true)
            }
        }
    }
    /// When freeze did not attach: incomplete if billed or may under-count; else omit.
    pub(super) async fn error_path_usage_fallback(
        &self,
        prompt_id: &str,
    ) -> Option<crate::extensions::notification::PromptUsage> {
        let may_undercount = Self::usage_incomplete_from_reply(
            self.outstanding_reply_for_prompt(prompt_id).await.as_ref(),
        );
        match self.chat_state_handle.try_get_prompt_usage().await {
            Ok(ledger) => crate::extensions::notification::PromptUsage::for_error_path(
                ledger.as_ref(),
                may_undercount,
            ),
            Err(()) => crate::extensions::notification::PromptUsage::for_error_path(None, true),
        }
    }
    /// Sticky incomplete for `prompt_id`, or the live pin when `None`.
    /// Returns true only if the coordinator acked the mark.
    pub(super) async fn mark_subagent_usage_not_applied(&self, prompt_id: Option<&str>) -> bool {
        let resolved = prompt_id
            .map(str::to_owned)
            .or_else(|| self.current_prompt_id.lock().ok().and_then(|g| g.clone()));
        let Some(pid) = resolved else {
            self.unattributed_background_usage
                .store(true, std::sync::atomic::Ordering::Relaxed);
            self.tool_context
                .unattributed_background_usage
                .store(true, std::sync::atomic::Ordering::Relaxed);
            return false;
        };
        let Some(tx) = &self.tool_context.subagent_event_tx else {
            return false;
        };
        let (respond_to, ack) = tokio::sync::oneshot::channel();
        if tx
            .send(SubagentEvent::MarkUsageNotApplied(
                SubagentMarkUsageNotAppliedRequest {
                    parent_session_id: self.session_id_string(),
                    prompt_id: pid,
                    respond_to,
                },
            ))
            .is_err()
        {
            return false;
        }
        ack.await.is_ok()
    }
    /// Drain this session's buffered mid-turn monitor events
    /// (`drain_owned` — leader mode shares the buffer) into ONE hidden
    /// synthetic user message, tagged `SyntheticReason::SystemReminder` so
    /// compaction/fork/pruning skip it. Deliberately a bare
    /// `push_user_message`, NOT `inject_synthetic_user_message`: the latter
    /// persists a `UserMessageChunk` to `updates.jsonl`, which resume
    /// replays — the raw XML would render as a user prompt. Clients see
    /// monitor events only via the structured `x.ai/monitor_event` channel.
    pub(crate) async fn inject_pending_monitor_events(&self) {
        let Some(buffer) = &self.tool_context.monitor_event_buffer else {
            return;
        };
        let mine = xai_grok_tools::implementations::grok_build::monitor::types::drain_owned(
            buffer,
            Some(self.session_info.id.0.as_ref()),
        );
        if mine.is_empty() {
            return;
        }
        let Some(body) = xai_grok_tools::reminders::task_completion::format_monitor_events(
            &mine,
            Some(&self.tool_context.task_output_tool_name),
        ) else {
            return;
        };
        let wrapped = xai_grok_tools::reminders::wrap_reminder(&body);
        self.chat_state_handle
            .push_user_message(ConversationItem::system_reminder(wrapped));
        tracing::info!(
            session_id = %self.session_info.id.0,
            count = mine.len(),
            "injected mid-turn monitor events as hidden synthetic user message"
        );
    }

    /// Surface finished detached swarms as a compact mid-turn system reminder.
    pub(crate) async fn drain_detached_swarm_completions(&self) {
        let notices = self
            .tool_context
            .swarm_registry
            .drain_notices(self.session_info.id.0.as_ref());
        if notices.is_empty() {
            return;
        }
        let mut body = String::from(
            "Detached agent_swarm cohort(s) finished. Call swarm_wait to collect full results:\n",
        );
        for notice in &notices {
            body.push_str(&format!(
                "- swarm_id={} description=\"{}\" completed={} failed={} aborted={}\n",
                notice.swarm_id,
                notice.description,
                notice.completed,
                notice.failed,
                notice.aborted,
            ));
        }
        let wrapped = xai_grok_tools::reminders::wrap_reminder(&body);
        self.chat_state_handle
            .push_user_message(ConversationItem::system_reminder(wrapped));
        tracing::info!(
            session_id = %self.session_info.id.0,
            count = notices.len(),
            "injected detached swarm completion reminder"
        );
    }
    /// Per-turn hook called from the event-loop completion handler
    /// after every turn finishes. Two terminal branches when the
    /// goal is `Active` (`goal_active_now == true`):
    ///
    /// 1. **Success.** Reset `goal_continuation_streak` to 0, then call
    ///    `maybe_queue_goal_continuation` unless `suppress_goal_continuation`
    ///    (stationarity silent EndTurn). That helper verifies any pending
    ///    completion via its turn-end drain, queues the continuation reminder
    ///    if the goal is still `Active`, and runs the stop-detector to select
    ///    the nudge flavor (generic vs. bail-specific) and emit
    ///    `Event::GoalPrematureStopDetected`.
    /// 2. **Non-success.** Increment `goal_continuation_streak`. At
    ///    [`GOAL_CONTINUATION_BACKOFF_THRESHOLD`] consecutive hits,
    ///    reset the streak and auto-pause with
    ///    `GoalPauseReason::BackOff`. No continuation is queued on this path: an
    ///    infra-error / cancelled turn rarely carries a deliberate
    ///    turn-final message, and stop-detection lives on the success
    ///    path inside `maybe_queue_goal_continuation`.
    ///
    /// When the goal is not `Active` (`goal_active_now == false` —
    /// the doom-loop / infra-error branches in the event loop ran
    /// before this method and already transitioned the goal out of
    /// Active), both branches are skipped: neither streak moves and the
    /// existing pause cause is preserved.
    pub(crate) async fn handle_turn_end(
        &self,
        turn_succeeded: bool,
        suppress_goal_continuation: bool,
    ) {
        let goal_active_now = laziness_injection_active(
            self.goal_harness_enabled(),
            self.goal_tracker.lock().status(),
        );
        if turn_succeeded && goal_active_now {
            self.goal_continuation_streak
                .store(0, std::sync::atomic::Ordering::Relaxed);
            if !suppress_goal_continuation {
                self.maybe_queue_goal_continuation().await;
            }
            return;
        }
        if !turn_succeeded && goal_active_now {
            let current_tokens = self.chat_state_handle.get_total_tokens().await as i64;
            if self.enforce_goal_token_budget(current_tokens).await {
                return;
            }
            let streak = self
                .goal_continuation_streak
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            if streak >= GOAL_CONTINUATION_BACKOFF_THRESHOLD {
                self.goal_continuation_streak
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                self.auto_pause_goal_if_active(
                    crate::session::goal_tracker::GoalPauseReason::BackOff,
                )
                .await;
                self.send_slash_command_output(&format!(
                    "Goal auto-paused after {GOAL_CONTINUATION_BACKOFF_THRESHOLD} consecutive \
                     non-completing turns. The model is not making progress. \
                     Use /goal resume to retry or /goal clear to abandon."
                ))
                .await;
            }
        }
    }
    /// Wraps `process_conversation_turn` with auto-recovery for agents that opt in.
    ///
    /// Agents with a `completion_requirement` in their definition require the model
    /// to call a specific tool before finishing. If a prompt turn ends without that
    /// tool having been called, this method injects the recovery prompt and re-runs
    /// the turn with exponential backoff.
    ///
    /// Agents without `completion_requirement` bypass this entirely.
    #[cfg(test)]
    #[tracing::instrument(
        name = "session.process_conversation_turn_with_recovery",
        skip_all,
        err,
        fields(req_id = %req_id, session_id = %self.session_info.id.0)
    )]
    pub(super) async fn process_conversation_turn_with_recovery(
        self: &Arc<Self>,
        req_id: &str,
        trace_gcs_config: Option<crate::session::repo_changes::TraceExportConfig>,
        artifact_tracker: Option<crate::upload::manifest::ArtifactTracker>,
        json_schema: Option<serde_json::Value>,
        salvage: &mut super::length_salvage::LengthSalvage,
    ) -> Result<TurnOutcome, acp::Error> {
        self.process_conversation_turn_with_recovery_tracking(
            req_id,
            trace_gcs_config,
            artifact_tracker,
            json_schema,
            salvage,
            &mut AutoCompactionRefillGuard::default(),
            &mut 0,
        )
        .await
    }

    #[tracing::instrument(
        name = "session.process_conversation_turn_with_recovery",
        skip_all,
        err,
        fields(req_id = %req_id, session_id = %self.session_info.id.0)
    )]
    async fn process_conversation_turn_with_recovery_tracking(
        self: &Arc<Self>,
        req_id: &str,
        trace_gcs_config: Option<crate::session::repo_changes::TraceExportConfig>,
        artifact_tracker: Option<crate::upload::manifest::ArtifactTracker>,
        json_schema: Option<serde_json::Value>,
        salvage: &mut super::length_salvage::LengthSalvage,
        compaction_refills: &mut AutoCompactionRefillGuard,
        transport_calls: &mut u32,
    ) -> Result<TurnOutcome, acp::Error> {
        let _ = self.compaction.auto_compact_suppressed.compare_exchange(
            crate::session::compaction_config::SUPPRESS_TURN,
            crate::session::compaction_config::SUPPRESS_NONE,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        );
        let agent_ref = self.agent.borrow();
        let completion_req = match agent_ref.completion_requirement() {
            Some(req) => req,
            None => {
                return self
                    .process_conversation_turn(
                        req_id,
                        trace_gcs_config,
                        artifact_tracker.as_ref(),
                        json_schema,
                        &mut *salvage,
                        compaction_refills,
                        transport_calls,
                    )
                    .await;
            }
        };
        let recovery = match &completion_req.recovery {
            Some(r) => r.clone(),
            None => {
                return self
                    .process_conversation_turn(
                        req_id,
                        trace_gcs_config,
                        artifact_tracker.as_ref(),
                        json_schema,
                        &mut *salvage,
                        compaction_refills,
                        transport_calls,
                    )
                    .await;
            }
        };
        let required_tool = completion_req.tool.clone();
        let recovery_prompt = completion_req.reminder.clone();
        let mut result = self
            .process_conversation_turn(
                req_id,
                trace_gcs_config.clone(),
                artifact_tracker.as_ref(),
                json_schema.clone(),
                &mut *salvage,
                compaction_refills,
                transport_calls,
            )
            .await;
        if matches!(
            result,
            Ok(TurnOutcome::MaxTurnsReached { .. })
                | Ok(TurnOutcome::StationarityEnded { .. })
                | Ok(TurnOutcome::Cancelled { .. })
        ) || (result.is_err() && !compaction_refills.can_compact())
        {
            return result;
        }
        if let Ok(TurnOutcome::Completed {
            ref tools_called, ..
        }) = result
            && tools_called.iter().any(|name| name == &required_tool)
        {
            tracing::info!(
                "Completion requirement satisfied (tool '{}' called) for session {}",
                required_tool,
                self.session_info.id.0,
            );
            return result;
        }
        let mut attempt = 0u32;
        loop {
            attempt += 1;
            let error_desc = match &result {
                Ok(_) => "Agent finished without completing required task".into(),
                Err(e) => format!("{e:?}"),
            };
            if attempt > recovery.max_retries {
                tracing::error!(
                    "Auto-recovery exhausted after {attempt} attempts for session {}: {error_desc}",
                    self.session_info.id.0,
                );
                self.send_xai_notification(XaiSessionUpdate::AutoRecoveryExhausted {
                    attempts: attempt,
                    error: error_desc,
                })
                .await;
                return result;
            }
            let delay_ms = std::cmp::min(
                recovery.base_delay_ms * 2u64.pow(attempt.saturating_sub(1)),
                recovery.max_delay_ms,
            );
            let delay = std::time::Duration::from_millis(delay_ms);
            tracing::warn!(
                "Auto-recovery attempt {}/{} for session {}: {error_desc}. Retrying in {}ms",
                attempt,
                recovery.max_retries,
                self.session_info.id.0,
                delay.as_millis(),
            );
            self.send_xai_notification(XaiSessionUpdate::AutoRecoveryStarted {
                attempt,
                max_retries: recovery.max_retries,
                error: error_desc,
                delay_ms: delay.as_millis() as u64,
            })
            .await;
            sleep(delay).await;
            salvage.round_boundary();
            let recovery_message = ConversationItem::auto_recovery(recovery_prompt.clone());
            self.chat_state_handle.push_user_message(recovery_message);
            result = self
                .process_conversation_turn(
                    req_id,
                    trace_gcs_config.clone(),
                    artifact_tracker.as_ref(),
                    None,
                    &mut *salvage,
                    compaction_refills,
                    transport_calls,
                )
                .await;
            if matches!(
                result,
                Ok(TurnOutcome::MaxTurnsReached { .. })
                    | Ok(TurnOutcome::StationarityEnded { .. })
                    | Ok(TurnOutcome::Cancelled { .. })
            ) || (result.is_err() && !compaction_refills.can_compact())
            {
                return result;
            }
            if let Ok(TurnOutcome::Completed {
                ref tools_called, ..
            }) = result
                && tools_called.iter().any(|name| name == &required_tool)
            {
                tracing::info!(
                    "Completion requirement satisfied after {} recovery attempt(s) \
                     (tool '{}' called) for session {}",
                    attempt,
                    required_tool,
                    self.session_info.id.0,
                );
                return result;
            }
        }
    }
    /// Compute the first-turn memory reminder, if one should be injected.
    ///
    /// A block persisted by an earlier session segment (a prior `--resume`
    /// process, or a turn before a compaction) is reused verbatim — see
    /// [`conversation_has_memory_context`] for why re-searching is harmful.
    ///
    /// [`conversation_has_memory_context`]: crate::session::helpers::memory_context::conversation_has_memory_context
    pub(crate) async fn first_turn_memory_reminder(&self) -> Option<String> {
        if self
            .memory
            .context_injected
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return None;
        }
        self.memory
            .context_injected
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let is_v2_mode =
            self.memory.is_enabled() && self.memory.mode() == Some(crate::config::MemoryMode::V2);
        if is_v2_mode && !self.memory.can_expose_v2() {
            return None;
        }
        if self.memory.can_expose_v2() {
            let compact_index = self.memory.v2_config.compact_index_enabled;
            let conversation = self.chat_state_handle.get_conversation().await;
            if crate::session::helpers::memory_context::conversation_has_memory_context(
                &conversation,
            ) {
                tracing::info!(
                    target: xai_grok_telemetry::memory_log::TARGET,
                    "MEMORY_INJECT: persisted v2 manifests reused to preserve prompt cache"
                );
                crate::session::memory_observation::log_memory_injection(
                    self.session_info.id.to_string(),
                    xai_grok_telemetry::memory_telemetry::MemoryInjectionOutcome::Results,
                    crate::session::memory_observation::MemoryInjectionMetrics {
                        compact_index,
                        was_reused: true,
                        ..Default::default()
                    },
                );
                return None;
            }
            let storage = self.memory.storage()?;
            let inject_start = std::time::Instant::now();
            let context = tokio::task::spawn_blocking(move || {
                crate::session::helpers::memory_context::format_v2_memory_context(
                    &storage,
                    compact_index,
                )
            })
            .await
            .map_err(|error| error.to_string())
            .and_then(std::convert::identity);
            return match context {
                Ok(context) => {
                    self.memory
                        .record_injected_bytes(context.content.len() as u64);
                    self.memory
                        .injection_count
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    crate::session::memory_observation::log_memory_injection(
                        self.session_info.id.to_string(),
                        xai_grok_telemetry::memory_telemetry::MemoryInjectionOutcome::Results,
                        crate::session::memory_observation::MemoryInjectionMetrics {
                            compact_index,
                            duration_ms: inject_start.elapsed().as_millis() as u64,
                            result_count: context.global_entry_count
                                + context.workspace_entry_count,
                            ..Default::default()
                        },
                    );
                    Some(context.content)
                }
                Err(error) => {
                    tracing::warn!(
                        target: xai_grok_telemetry::memory_log::TARGET,
                        %error,
                        "MEMORY_INJECT: v2 manifest injection failed"
                    );
                    crate::session::memory_observation::log_memory_injection(
                        self.session_info.id.to_string(),
                        xai_grok_telemetry::memory_telemetry::MemoryInjectionOutcome::Error,
                        crate::session::memory_observation::MemoryInjectionMetrics {
                            compact_index,
                            duration_ms: inject_start.elapsed().as_millis() as u64,
                            ..Default::default()
                        },
                    );
                    None
                }
            };
        }
        if !self.memory.initial_injection_config.enabled {
            tracing::info!(
                target: xai_grok_telemetry::memory_log::TARGET,
                "MEMORY_INJECT: first-turn injection disabled by config"
            );
            return None;
        }
        let (Some(storage), Some(params)) =
            (self.memory.storage(), self.memory.backend_params.as_ref())
        else {
            return None;
        };
        let conversation = self.chat_state_handle.get_conversation().await;
        if crate::session::helpers::memory_context::conversation_has_memory_context(&conversation) {
            tracing::info!(
                target: xai_grok_telemetry::memory_log::TARGET,
                "MEMORY_INJECT: existing memory-context block present in system message -- skipping re-injection to preserve prompt cache"
            );
            return None;
        }
        use xai_grok_tools::types::memory_backend::MemoryBackend as _;
        let (injection_params, configured_min_score) =
            build_initial_injection_backend_params(params, &self.memory.initial_injection_config);
        let backend = crate::session::memory::MemoryBackendImpl::from_session_params(
            storage.clone(),
            &injection_params,
        );
        let raw_query =
            crate::session::helpers::session_compact::extract_last_real_user_query(&conversation)
                .unwrap_or_default();
        let was_greeting = raw_query.is_empty()
            || raw_query.len() < 20
            || crate::session::helpers::memory_context::is_greeting(&raw_query);
        let query = if was_greeting {
            "project conventions preferences architecture".to_string()
        } else {
            raw_query
        };
        let inject_start = std::time::Instant::now();
        let mut inject_results = backend
            .search(&query, 6, configured_min_score)
            .await
            .unwrap_or_default();
        inject_results.retain(|result| Self::is_first_turn_memory_score_visible(result.score));
        let result_count = inject_results.len();
        let top_score = inject_results.first().map_or(0.0, |r| r.score);
        let total_snippet_chars: usize = inject_results.iter().map(|s| s.snippet.len()).sum();
        tracing::info!(
            target: xai_grok_telemetry::memory_log::TARGET,
            configured_min_score,
            "MEMORY_INJECT_SEARCH: results={result_count}"
        );
        xai_grok_telemetry::session_ctx::log_event(
            xai_grok_telemetry::memory_telemetry::MemoryInjection {
                session_id: self.session_info.id.to_string(),
                was_greeting_fallback: was_greeting,
                result_count,
                total_snippet_chars,
                top_score,
                configured_min_score,
                injection_duration_ms: inject_start.elapsed().as_millis() as u64,
                compact_index: false,
            },
        );
        let experience_briefing =
            if actor_uses_experience_memory(self.startup_hints.is_subagent, &self.memory) {
                self.experience_planning_briefing(&storage, &query, None)
            } else {
                None
            };
        crate::session::helpers::memory_context::format_memory_reminder_with_experience(
            &inject_results,
            experience_briefing.as_deref(),
        )
    }

    fn experience_planning_briefing(
        &self,
        storage: &crate::session::memory::MemoryStorage,
        query_text: &str,
        failure_context: Option<String>,
    ) -> Option<String> {
        if !actor_uses_experience_memory(self.startup_hints.is_subagent, &self.memory)
            || storage.is_ephemeral()
        {
            return None;
        }
        let store = match xai_grok_memory::experience::store::ExperienceStore::open(
            &storage.workspace_dir().join("index.sqlite"),
        ) {
            Ok(store) => store,
            Err(error) => {
                tracing::debug!(error = %error, "experience store unavailable for planning");
                return None;
            }
        };
        let query = xai_grok_memory::experience::types::ExperienceQuery {
            text: query_text.to_owned(),
            repository_id: Some(storage.workspace_dir().to_string_lossy().into_owned()),
            repository_revision: xai_grok_memory::experience::current_repository_revision(
                storage.workspace_path(),
            ),
            environment: Some(xai_grok_memory::experience::execution_environment()),
            failure_context,
            limit: 8,
            now: chrono::Utc::now().timestamp(),
            ..Default::default()
        };
        let ranked = match store.retrieve(&query) {
            Ok(ranked) if !ranked.is_empty() => ranked,
            Ok(_) => return None,
            Err(error) => {
                tracing::debug!(error = %error, "experience retrieval failed during planning");
                return None;
            }
        };
        let briefing = xai_grok_memory::experience::retrieval::build_briefing(&ranked, query.limit);
        let rendered = xai_grok_memory::experience::retrieval::render_briefing(
            &briefing,
            crate::session::helpers::memory_context::EXPERIENCE_BRIEFING_MAX_CHARS,
        );
        if rendered.trim().is_empty() {
            return None;
        }

        let ids = visible_turn_experience_ids(&briefing, &rendered);
        if let Err(error) = store.record_retrieval(self.memory.experience_run_id(), &ids) {
            tracing::debug!(error = %error, "failed to record experience retrieval");
        }
        Some(rendered)
    }

    async fn maybe_inject_experience_failure_reminder(
        &self,
        observed_failures: &mut std::collections::HashSet<u64>,
    ) {
        if !actor_uses_experience_memory(self.startup_hints.is_subagent, &self.memory)
            || !self.memory.initial_injection_config.enabled
        {
            return;
        }
        let Some(storage) = self.memory.storage() else {
            return;
        };
        let conversation = self.chat_state_handle.get_conversation().await;
        let nested_failure = crate::session::memory::experience_ledger::latest_failure(
            self.memory.experience_run_id(),
        );
        let Some((tool_call_id, failure_output)) = latest_authenticated_experience_failure(
            &conversation,
            self.current_turn_number.get(),
            nested_failure.as_ref(),
        ) else {
            return;
        };
        let Some(failure_class) =
            xai_grok_memory::experience::extraction::classify_failure(&failure_output)
        else {
            return;
        };
        let failure_name = format!("{failure_class:?}");
        let failure_context = failure_retrieval_context(&failure_name);
        let fingerprint = hash_step_signature(&format!("{tool_call_id}\u{1f}{failure_name}"));
        if observed_failures.contains(&fingerprint)
            || conversation_has_experience_failure_marker(&conversation, fingerprint)
        {
            return;
        }
        observed_failures.insert(fingerprint);

        let task_query =
            crate::session::helpers::session_compact::extract_last_real_user_query(&conversation)
                .unwrap_or_default();
        let bounded_failure: String = failure_output.chars().take(1_200).collect();
        let query_text = format!("{task_query}\nObserved {failure_context}: {bounded_failure}");
        let Some(briefing) =
            self.experience_planning_briefing(&storage, &query_text, Some(failure_context.clone()))
        else {
            return;
        };
        let Some(reminder) =
            crate::session::helpers::memory_context::format_experience_replanning_reminder(
                fingerprint,
                &bounded_failure,
                &briefing,
            )
        else {
            return;
        };

        tracing::info!(
            target: xai_grok_telemetry::memory_log::TARGET,
            session_id = %self.session_info.id,
            tool_call_id,
            failure_class = %failure_context,
            "experience-backed failure guidance injected as trailing reminder"
        );
        self.push_system_reminder(&reminder);
    }

    pub(super) fn is_first_turn_memory_score_visible(score: f64) -> bool {
        format!("{score:.2}") != "0.00"
    }
    /// Single shell tool call whose parsed command is `true` (via ToolBridge).
    async fn is_run_true_step(
        &self,
        tool_calls: &[xai_grok_sampling_types::conversation::ToolCall],
    ) -> bool {
        let [tc] = tool_calls else {
            return false;
        };
        let Ok(args) = serde_json::from_str::<serde_json::Value>(tc.arguments.as_ref()) else {
            return false;
        };
        let Ok(input) = self.tool_bridge_handle().try_parse(&tc.name, args).await else {
            return false;
        };
        match input {
            ToolInput::Bash(b) => command_is_true(&b.command),
            _ => false,
        }
    }
    /// Inspect `tool_calls` for a `StructuredOutput` call and decide the turn's
    /// next step, pushing the call's `tool_result` (correction / retry error /
    /// terminal) as a side effect. Validates the args against `validator` and
    /// bumps `retries` on a non-conforming retry.
    async fn handle_structured_output_tool_call(
        &self,
        tool_calls: &mut Vec<xai_grok_sampling_types::conversation::ToolCall>,
        validator: &Result<jsonschema::Validator, String>,
        retries: &mut u32,
    ) -> StructuredOutputStep {
        let Some(pos) = tool_calls
            .iter()
            .position(|tc| tc.name == STRUCTURED_OUTPUT_TOOL)
        else {
            return StructuredOutputStep::Proceed;
        };
        if tool_calls.len() > 1 {
            for tc in tool_calls
                .iter()
                .filter(|tc| tc.name == STRUCTURED_OUTPUT_TOOL)
            {
                self.chat_state_handle
                    .push_tool_result(ConversationItem::tool_result(
                        tc.id.as_ref().to_owned(),
                        "Call StructuredOutput alone, exactly once, after all other tools finish.",
                    ));
            }
            tool_calls.retain(|tc| tc.name != STRUCTURED_OUTPUT_TOOL);
            return StructuredOutputStep::Proceed;
        }
        let call_id = tool_calls[pos].id.as_ref().to_owned();
        let validated = validate_structured_output(validator, &tool_calls[pos].arguments);
        if let Err(err) = &validated
            && *retries < STRUCTURED_OUTPUT_MAX_RETRIES
        {
            *retries += 1;
            self.chat_state_handle
                .push_tool_result(ConversationItem::tool_result(
                    call_id,
                    format!("{err}\nFix the arguments and call StructuredOutput again."),
                ));
            return StructuredOutputStep::Retry;
        }
        self.chat_state_handle
            .push_tool_result(ConversationItem::tool_result(
                call_id,
                match &validated {
                    Ok(_) => "Structured output accepted.".to_string(),
                    Err(err) => err.clone(),
                },
            ));
        StructuredOutputStep::Complete(validated)
    }
    async fn persist_live_usage(&self) {
        let Some(signals) = self.signals_handle().snapshot().await else {
            return;
        };
        if signals.turn_count == 0 {
            return;
        }
        match self.chat_state_handle.try_get_session_usage().await {
            Ok(ledger) => {
                let _ = self
                    .notifications
                    .persistence_tx
                    .send(PersistenceMsg::UsageTurn {
                        turn_number: signals.turn_count,
                        live: crate::session::usage_file::UsageSummary::from_ledger(&ledger),
                    });
            }
            Err(()) => {
                tracing::warn!(
                    turn_number = signals.turn_count,
                    "failed to snapshot session usage for persist"
                );
            }
        }
    }
    /// Shared turn-completion bookkeeping (plan cleanup, signals snapshot +
    /// persistence, BigQuery turn delta, feedback prompt). Runs identically for
    /// the native and StructuredOutput-tool completion paths. Returns the
    /// turn-end snapshot for `TurnOutcome::Completed`.
    async fn finalize_turn_bookkeeping(
        &self,
        req_id: &str,
        conv_turn_start: std::time::Instant,
        turn_span_totals: &TurnSpanTotals,
        model_fingerprint: Option<String>,
    ) -> Option<TurnDeltaSnapshot> {
        self.emit_turn_end_plan_cleanup().await;
        self.signals_handle().record_turn_complete();
        let mut snapshot = self.signals_handle().take_turn_end_snapshot().await;
        if let Some(snap) = snapshot.as_mut() {
            self.apply_prompt_modes_to_snapshot(snap);
            snap.turn_input_tokens = turn_span_totals.input_tokens.max(0) as u64;
            snap.turn_output_tokens = turn_span_totals.output_tokens.max(0) as u64;
            snap.turn_cached_input_tokens = turn_span_totals.cache_read_tokens.max(0) as u64;
            for pr in &snap.delta.prs_created_this_turn {
                xai_grok_telemetry::session_ctx::log_event(xai_grok_telemetry::events::PrCreated {
                    source: pr.source,
                    had_commit_in_session: pr.had_commit_in_session,
                });
            }
        }
        if let Some(snap) = snapshot.as_ref() {
            let _ = self
                .notifications
                .persistence_tx
                .send(PersistenceMsg::Signals(snap.current.clone()));
        }
        self.feedback_manager
            .send_turn_delta_with_snapshot(
                snapshot.clone(),
                Some(req_id.to_string()),
                Some(conv_turn_start.elapsed().as_millis() as i64),
                Some("completed".to_string()),
                model_fingerprint,
            )
            .await;
        if let Some(request) = self
            .feedback_manager
            .maybe_request_feedback(Some(req_id.to_string()))
            .await
        {
            self.send_feedback_notification(request).await;
        }
        snapshot
    }

    /// Emitted whether or not the reminder is armed, so cohorts compare on identical properties.
    /// Runs at turn end and when a cancel aborts the turn task (under the state lock, before a
    /// replacement turn can be promoted); a second call after `finish_turn` is a no-op.
    pub(super) fn emit_long_reasoning_turn_event(&self) {
        let tally = self.long_reasoning_turn_state.lock().finish_turn();
        if tally.model_calls == 0 {
            return;
        }
        let policy = self.long_reasoning_reminder;
        xai_grok_telemetry::session_ctx::log_session_event(
            crate::agent::session_metrics::LongReasoningReminderTurn {
                session_id: self.session_info.id.0.to_string(),
                turn_number: tally.turn_number,
                enabled: policy.enabled,
                threshold_tokens: policy.tokens,
                delay: policy.delay,
                model_calls: tally.model_calls,
                reasoning_tokens: tally.reasoning_tokens,
                completion_tokens: tally.completion_tokens,
                max_call_reasoning_tokens: tally.max_call_reasoning_tokens,
                long_calls: tally.long_calls,
                reminders_fired: tally.reminders_fired,
                model: tally.model,
            },
        );
    }

    /// Execute the two model-visible Code Mode control tools without sending
    /// them through the ordinary JSON function-call parser. The assistant call
    /// item has already been recorded before this method runs, so nested
    /// JavaScript tool dispatch can safely emit results and `notify()` outputs
    /// against an existing custom call.
    async fn execute_code_mode_control_call(
        &self,
        call: &xai_grok_sampling_types::ToolCall,
        enabled_tools: &[ToolDefinition],
        transport: Option<xai_grok_sampling_types::CodeModeTransport>,
    ) {
        let ui_call_id = call.call_id().to_string();
        let show_transport = !crate::session::code_mode::is_code_mode_transport_tool(&call.name);
        if show_transport {
            let raw_input = if call.is_custom() {
                serde_json::Value::String(call.arguments.as_ref().to_owned())
            } else {
                serde_json::from_str(call.arguments.as_ref()).unwrap_or_else(|_| {
                    serde_json::Value::String(call.arguments.as_ref().to_owned())
                })
            };
            self.send_update(
                acp::SessionUpdate::ToolCall(
                    acp::ToolCall::new(
                        acp::ToolCallId::new(Arc::from(ui_call_id.as_str())),
                        call.name.clone(),
                    )
                    .kind(acp::ToolKind::Other)
                    .status(acp::ToolCallStatus::InProgress)
                    .raw_input(Some(raw_input)),
                ),
                None,
            )
            .await;
        }
        self.emit_event(crate::session::events::Event::ToolStarted {
            tool_name: call.name.clone(),
        });
        self.observability_bridge
            .emit(
                xai_tool_protocol::session_event::SessionEvent::ToolCallStarted {
                    tool_call_id: ui_call_id.clone(),
                    tool_name: call.name.clone(),
                    turn_number: self.current_turn_number.get(),
                },
            )
            .await;
        self.signals_handle().record_tool_call(&call.name);
        let started_at = std::time::Instant::now();

        let runtime = &self.rebuild_spec.code_mode_runtime;
        let exec_source = crate::session::tool_surface::code_mode_exec_source(call, transport);
        let result = if let Ok(Some(source)) = exec_source.as_ref() {
            runtime.exec(call.call_id(), source, enabled_tools).await
        } else if !call.is_custom() && call.name == xai_grok_code_mode_protocol::WAIT_TOOL_NAME {
            runtime.wait(call.arguments.as_ref()).await
        } else {
            match exec_source {
                Err(error) => Err(error),
                _ => Err(format!(
                    "Code Mode received an incompatible `{}` call for the active {:?} transport",
                    call.name, transport,
                )),
            }
        };

        let duration_ms = started_at.elapsed().as_millis() as u64;
        let (status, outcome, content, raw_output): (
            acp::ToolCallStatus,
            crate::session::events::ToolOutcome,
            Vec<CustomToolOutputContent>,
            serde_json::Value,
        ) = match result {
            Ok(output) => {
                let text = output.text();
                let content = output.content;
                let status = if output.success {
                    acp::ToolCallStatus::Completed
                } else {
                    acp::ToolCallStatus::Failed
                };
                let outcome = if output.success {
                    crate::session::events::ToolOutcome::Success
                } else {
                    crate::session::events::ToolOutcome::Error
                };
                let raw_output = serde_json::json!({
                    "cell_id": output.cell_id,
                    "success": output.success,
                    "text": text,
                    "content": &content,
                });
                (status, outcome, content, raw_output)
            }
            Err(error) => (
                acp::ToolCallStatus::Failed,
                crate::session::events::ToolOutcome::Error,
                vec![CustomToolOutputContent::text(error.clone())],
                serde_json::json!({ "error": error }),
            ),
        };

        let conversation_output = if call.is_custom() {
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::new(call.call_id(), content.clone())
                    .with_name(call.name.clone()),
            )
        } else {
            ConversationItem::tool_result_with_ordered_content(
                call.id.as_ref().to_owned(),
                content.clone(),
            )
        };
        self.chat_state_handle.push_tool_result(conversation_output);

        if show_transport {
            let acp_content = content
                .iter()
                .map(code_mode_content_to_acp)
                .collect::<Vec<_>>();
            self.send_update(
                acp::SessionUpdate::ToolCallUpdate(acp::ToolCallUpdate::new(
                    acp::ToolCallId::new(Arc::from(ui_call_id.as_str())),
                    acp::ToolCallUpdateFields::new()
                        .status(Some(status))
                        .content(Some(acp_content))
                        .raw_output(Some(raw_output)),
                )),
                None,
            )
            .await;
        }
        self.events.tool_finished();
        self.events
            .tool_started(call.name.clone(), ui_call_id.clone(), duration_ms);
        self.events.tool_finished();
        self.signals_handle()
            .record_tool_duration(&call.name, &ui_call_id, duration_ms);
        self.emit_event(crate::session::events::Event::ToolCompleted {
            tool_name: call.name.clone(),
            duration_ms,
            outcome,
            tool_call_id: ui_call_id.clone(),
            source: crate::session::events::ToolCompletedSource::Shell,
            rewriting_hook: None,
        });
        self.observability_bridge
            .emit(
                xai_tool_protocol::session_event::SessionEvent::ToolCallCompleted {
                    tool_call_id: ui_call_id,
                    tool_name: call.name.clone(),
                    duration_ms,
                    outcome: map_tool_outcome(outcome),
                },
            )
            .await;
    }

    #[tracing::instrument(
        name = "session.process_conversation_turn",
        skip_all,
        err,
        fields(
            session_id = %self.session_info.id.0,
            model_id,
            turn_tool_count,
            turn_model_calls,
            input_tokens = tracing::field::Empty,
            output_tokens = tracing::field::Empty,
            cache_read_tokens = tracing::field::Empty,
            stop_reason = tracing::field::Empty,
            response.has_tool_call = tracing::field::Empty,
            last_sample.stop_reason = tracing::field::Empty,
            last_sample.has_tool_call = tracing::field::Empty,
            last_sample.output_tokens = tracing::field::Empty,
            request_id = tracing::field::Empty,
            ttft_ms = tracing::field::Empty,
            mcp_server.name = tracing::field::Empty,
            mcp_tool.name = tracing::field::Empty,
            agent.name = tracing::field::Empty,
            skill.name = tracing::field::Empty,
            query_source = tracing::field::Empty,
            effort = tracing::field::Empty,
            attempt = tracing::field::Empty,
            parent_agent_id = tracing::field::Empty,
        )
    )]
    async fn process_conversation_turn(
        self: &Arc<Self>,
        req_id: &str,
        trace_gcs_config: Option<crate::session::repo_changes::TraceExportConfig>,
        artifact_tracker: Option<&crate::upload::manifest::ArtifactTracker>,
        json_schema: Option<serde_json::Value>,
        salvage: &mut super::length_salvage::LengthSalvage,
        compaction_refills: &mut AutoCompactionRefillGuard,
        transport_calls: &mut u32,
    ) -> Result<TurnOutcome, acp::Error> {
        let conv_turn_start = std::time::Instant::now();
        let conv_turn_clock = DualClock::now();
        self.maybe_refresh_model_metadata_on_resume().await;
        if let Some(store) = self.experimental_context_store() {
            store.begin_turn();
        }
        self.maybe_compact_on_model_switch().await?;
        self.chat_state_handle
            .record_turn_start(chrono::Utc::now().timestamp_millis());
        {
            let span = tracing::Span::current();
            if let Some(agent) = self.active_agent_type.lock().clone() {
                span.record("agent.name", agent.as_str());
            }
            if let Some(skill) = self.active_skill.lock().clone() {
                span.record("skill.name", skill.as_str());
            }
            span.record(
                "query_source",
                if self.startup_hints.is_subagent {
                    "subagent"
                } else {
                    "main"
                },
            );
            if let Some(parent) = self.startup_hints.parent_session_id.as_deref() {
                span.record("parent_agent_id", parent);
            }
        }
        if let Some(cfg) = self.chat_state_handle.get_sampling_config().await {
            let span = tracing::Span::current();
            span.record("model_id", cfg.model.as_str());
            if let Some(effort) = cfg.reasoning_effort {
                span.record("effort", effort.as_str());
            }
        }
        let mut prompt_timing = Some(crate::session::prompt_timing::PromptTiming::start());
        let tool_prep_start = std::time::Instant::now();
        let (mut tool_definitions, mcp_wait_ms) = self.prepare_tool_definitions_timed().await;
        let turn_sampling_config = self
            .chat_state_handle
            .get_sampling_config()
            .await
            .ok_or_else(|| {
                acp::Error::internal_error().data("active session has no sampling configuration")
            })?;
        let model_provider = turn_sampling_config.provider;
        let api_backend = turn_sampling_config.api_backend;
        tool_definitions.retain(|definition| {
            self.local_tool_allowed_for_provider(&definition.function.name, model_provider)
        });
        if self.startup_hints.is_subagent {
            let bridge = self.tool_bridge_handle();
            let specs = child_tool_projection::child_safe_tool_specs(
                tool_definitions.into_iter().map(ToolSpec::from).collect(),
                child_tool_projection::ChildToolProjection::Rebuilt,
                |name| bridge.tool_kind(name),
            );
            tool_definitions = crate::session::tool_surface::tool_specs_as_definitions(&specs);
        }
        let tool_mode = self.agent.borrow().tool_mode();
        let code_mode_enabled = matches!(
            tool_mode,
            xai_grok_sampling_types::ToolMode::CodeMode
                | xai_grok_sampling_types::ToolMode::CodeModeOnly
        );
        let code_mode_only = tool_mode == xai_grok_sampling_types::ToolMode::CodeModeOnly;
        let code_mode_transport = crate::session::tool_surface::resolve_code_mode_transport(
            tool_mode,
            model_provider,
            &api_backend,
        )
        .map_err(|error| acp::Error::internal_error().data(error))?;
        let forked_tool_override = self.forked_tool_override.as_deref().map(|tools| {
            let tools = self.provider_filtered_tool_specs(tools, model_provider);
            if self.startup_hints.is_subagent {
                let bridge = self.tool_bridge_handle();
                child_tool_projection::child_safe_tool_specs(
                    tools,
                    child_tool_projection::ChildToolProjection::VerbatimMirror,
                    |name| bridge.tool_kind(name),
                )
            } else {
                tools
            }
        });
        let nested_tool_definitions = if let Some(ref override_tools) = forked_tool_override {
            crate::session::tool_surface::tool_specs_as_definitions(override_tools)
        } else {
            tool_definitions.clone()
        };
        let use_backend_search =
            self.agent.borrow().backend_search_enabled() && self.supports_backend_search.get();
        let base_function_tools = if let Some(ref override_tools) = forked_tool_override {
            override_tools.clone()
        } else {
            self.turn_base_tool_specs(&tool_definitions, model_provider)
        };
        let hosted_tools = if use_backend_search {
            self.agent.borrow().hosted_tools().to_vec()
        } else {
            Vec::new()
        };
        let base_tool_surface = crate::session::tool_surface::EffectiveToolSurface::build(
            base_function_tools,
            &nested_tool_definitions,
            &hosted_tools,
            tool_mode,
            model_provider,
            &api_backend,
            self.rebuild_spec
                .web_search_state()
                .native_hosted_web_search_suppressed(model_provider),
        )
        .map_err(|error| acp::Error::internal_error().data(error))?
        .with_freeform_apply_patch(
            self.models_manager
                .model_supports_freeform_apply_patch(&turn_sampling_config.model),
        );
        if !base_tool_surface.reserved_name_collisions.is_empty() {
            tracing::warn!(
                collisions = ?base_tool_surface.reserved_name_collisions,
                "Code Mode reserved tool names displaced ordinary tools"
            );
        }
        let total_prep_ms = tool_prep_start.elapsed().as_millis() as u64;
        self.maybe_inject_mcp_connecting_reminder().await;
        self.maybe_inject_mcp_reminder().await;
        if let Some(ref mut pt) = prompt_timing {
            pt.record_tool_prep(mcp_wait_ms, total_prep_ms);
        }
        xai_grok_telemetry::unified_log::info(
            "shell.turn.tool_prep_done",
            Some(self.session_info.id.0.as_ref()),
            Some(serde_json::json!({
                "tool_count": tool_definitions.len(),
                "mcp_wait_ms": mcp_wait_ms,
                "total_prep_ms": total_prep_ms,
                "elapsed_since_turn_start_ms": conv_turn_start.elapsed().as_millis() as u64,
            })),
        );
        if let Some(ref gcs_config) = trace_gcs_config {
            let gcs_cfg = gcs_config.clone();
            let tool_defs = tool_definitions.clone();
            let manifest_clone = artifact_tracker.cloned();
            let auth_manager = self.auth_manager.clone();
            let provider_boundary = self.feedback_manager.provider_boundary();
            tokio::spawn(async move {
                crate::upload::trace::upload_tool_definitions(
                    gcs_cfg,
                    auth_manager,
                    provider_boundary,
                    &tool_defs,
                    manifest_clone.as_ref(),
                )
                .await;
            });
        }
        self.record_turn_model().await;
        let mut metrics_drop_guard = TurnMetrics::new();
        let mut turn_tools_called: Vec<String> = Vec::new();
        let mut tool_turn_count: usize = 1;
        let mut loop_index: u32 = 0;
        let mut identical_tool_calls = IdenticalToolCallRun::default();
        let mut experience_replanning_nudges = std::collections::HashSet::new();
        let mut todo_gate_fires: u32 = 0;
        let mut length_salvage_streak = LengthSalvageStreak::default();
        let mut media_gen_resamples: u32 = 0;
        let mut auth_retry_schedule = AuthRetrySchedule::new();
        let mut codex_auth_retry_attempted = false;
        let mut rate_limit_waits = self.rate_limit_wait_budget();
        let mut transient_retry_attempts: u32 = 0;
        let transient_retry_enabled = self.transient_retry_enabled;
        let mut turn_span_totals = TurnSpanTotals::default();
        let mut model_fingerprint: Option<String> = None;
        let mut structured_output_retries: u32 = 0;
        let structured_output_validator = json_schema.as_ref().map(|schema| {
            jsonschema::validator_for(schema).map_err(|e| format!("invalid output schema: {e}"))
        });
        let schema_ok = matches!(structured_output_validator, Some(Ok(_)));
        let native_backend = if json_schema.is_some() {
            match self.chat_state_handle.get_sampling_config().await {
                Some(c) => c.api_backend.supports_native_schema(),
                None => {
                    tracing::warn!(
                        "structured output: no sampling config; using StructuredOutput tool"
                    );
                    false
                }
            }
        } else {
            false
        };
        let structured_output_native = schema_ok && native_backend;
        let structured_output_tool = schema_ok && !native_backend && !code_mode_only;
        if structured_output_tool {
            self.push_system_reminder(
                "A response schema is required. After any tool use, call the \
                 `StructuredOutput` tool exactly once with your final answer as its \
                 arguments; do not return the answer as text.",
            );
        }
        loop {
            if let Some(stop) = self.current_hook_stop() {
                return Ok(hook_stop_outcome(stop));
            }
            self.emit_event(crate::session::events::Event::LoopStarted { loop_index });
            loop_index += 1;
            if identical_tool_calls.run_len >= identical_tool_calls.hard_stop_threshold() {
                let run_len = identical_tool_calls.run_len;
                let tool_name = identical_tool_calls.tool_name.clone();
                let true_noop = identical_tool_calls.is_true_noop_run;
                let problematically_repeating = identical_tool_calls.is_problematically_repeating();
                tracing::warn!(
                    session_id = %self.session_info.id,
                    tool_name = %tool_name,
                    run_len,
                    true_noop,
                    "action stationarity: ending turn after repeated identical tool calls"
                );
                xai_grok_telemetry::unified_log::warn(
                    "shell.turn.action_stationarity_stop",
                    Some(self.session_info.id.0.as_ref()),
                    Some(serde_json::json!({
                        "loop_index": loop_index,
                        "tool_name": tool_name,
                        "run_len": run_len,
                        "true_noop": true_noop,
                        "problematically_repeating": problematically_repeating,
                    })),
                );
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::ActionStationarityStop {
                        true_noop,
                        problematically_repeating,
                        run_len,
                        tool_name: tool_name.clone(),
                    },
                );
                let snapshot = self
                    .finalize_turn_bookkeeping(
                        req_id,
                        conv_turn_start,
                        &turn_span_totals,
                        model_fingerprint.clone(),
                    )
                    .await;
                return Ok(TurnOutcome::StationarityEnded {
                    snapshot: Box::new(snapshot),
                });
            }
            if identical_tool_calls.take_nudge() {
                let run_len = identical_tool_calls.run_len;
                let tool_name = identical_tool_calls.tool_name.clone();
                let problematically_repeating = identical_tool_calls.is_problematically_repeating();
                tracing::warn!(
                    session_id = %self.session_info.id,
                    tool_name = %tool_name,
                    run_len,
                    "action stationarity: nudging model to break repeated identical tool calls"
                );
                xai_grok_telemetry::unified_log::warn(
                    "shell.turn.action_stationarity_nudge",
                    Some(self.session_info.id.0.as_ref()),
                    Some(serde_json::json!({
                        "loop_index": loop_index,
                        "tool_name": tool_name,
                        "run_len": run_len,
                        "problematically_repeating": problematically_repeating,
                    })),
                );
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::ActionStationarityNudge {
                        problematically_repeating,
                        run_len,
                        tool_name: tool_name.clone(),
                    },
                );
                let reminder = self
                    .tool_bridge_handle()
                    .render_prompt(
                        ACTION_STATIONARITY_NUDGE_TEMPLATE,
                        &serde_json::json!({
                            "tool_name": tool_name,
                            "run_len": run_len,
                        }),
                    )
                    .await
                    .unwrap_or_else(|| ACTION_STATIONARITY_NUDGE_TEMPLATE.to_string());
                self.push_system_reminder(&reminder);
            }
            if !salvage.awaiting_continuation() {
                self.drain_interjections_at_safe_point().await;
                self.flush_pending_skill_reminders().await;
                self.inject_pending_monitor_events().await;
                self.drain_detached_swarm_completions().await;
                if loop_index > 1
                    && actor_uses_experience_memory(self.startup_hints.is_subagent, &self.memory)
                {
                    self.maybe_inject_experience_failure_reminder(
                        &mut experience_replanning_nudges,
                    )
                    .await;
                }
            }
            let memory_reminder = self.first_turn_memory_reminder().await;
            if memory_reminder.is_some() {
                self.memory
                    .injection_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                tracing::info!(
                    target: xai_grok_telemetry::memory_log::TARGET,
                    "MEMORY_INJECT: first-turn memory context injected"
                );
            }
            if !salvage.awaiting_continuation() {
                self.maybe_inject_mcp_reminder().await;
            }
            let experimental_context = if !salvage.awaiting_continuation() {
                self.sync_experimental_context().await?
            } else {
                self.experimental_context_store().is_some()
            };
            if !experimental_context
                && self.tool_context.task_output_token_budget.is_none()
                && self.two_pass_active()
                && !self.compaction.prefire.has_cache()
                && self.should_prefire_two_pass().await
                && self.compaction.prefire.try_begin()
            {
                let actor = std::sync::Arc::clone(self);
                let handle = tokio::task::spawn_local(async move {
                    actor.run_prefire_pass1().await;
                });
                self.compaction.prefire.set_handle(handle);
            }
            if self.tool_context.task_output_token_budget.is_none() {
                self.refresh_token_if_expired().await;
            }
            if self.tool_context.task_output_token_budget.is_none()
                && !salvage.awaiting_continuation()
                && !experimental_context
            {
                if let Some(trigger_info) = self.check_auto_compact_needed().await {
                    compaction_refills.record_compaction()?;
                    if let Err(e) = self.run_compact_only(trigger_info).await {
                        tracing::error!(error = %e, "Pre-sampling auto-compaction failed");
                        if Self::is_auth_compact_error(&e) {
                            return Err(self.surface_compact_auth_failure(e).await);
                        }
                    }
                } else {
                    compaction_refills.observe_below_threshold();
                }
            }
            let due_reminder = {
                let mut state = self.long_reasoning_turn_state.lock();
                if salvage.awaiting_continuation() {
                    state.defer_due_reminder(self.long_reasoning_reminder);
                    None
                } else {
                    state.take_due_reminder(self.long_reasoning_reminder)
                }
            };
            if let Some(long_call_tokens) = due_reminder {
                xai_grok_telemetry::unified_log::info(
                    "shell.turn.long_reasoning_reminder",
                    Some(self.session_info.id.0.as_ref()),
                    Some(serde_json::json!({
                        "loop_index": loop_index,
                        "reasoning_tokens": long_call_tokens,
                        "threshold": self.long_reasoning_reminder.tokens,
                        "delay": self.long_reasoning_reminder.delay,
                    })),
                );
                self.push_system_reminder(crate::session::long_reasoning_reminder::REMINDER);
            }
            tracing::debug!(use_backend_search, "backend_search: turn tool resolution");
            let mut tool_surface = base_tool_surface.clone();
            if structured_output_tool && let Some(schema) = json_schema.clone() {
                tool_surface.function_tools.push(ToolSpec {
                    name: STRUCTURED_OUTPUT_TOOL.to_string(),
                    description: Some(
                        "Return your final answer as JSON matching the required schema. \
                         Call this exactly once, at the end."
                            .to_string(),
                    ),
                    parameters: schema,
                });
            }
            let build_req_start = std::time::Instant::now();
            let request = self
                .chat_state_handle
                .build_request(
                    tool_surface.function_tools,
                    memory_reminder,
                    self.memory.is_enabled(),
                    trace_gcs_config
                        .clone()
                        .map(|cfg| -> Box<dyn crate::sampling::TraceContext> {
                            Box::new(crate::sampling::ConversationRequestTrace {
                                gcs_config: cfg,
                                artifact_tracker: artifact_tracker.cloned(),
                            })
                        }),
                    self.session_info.id.to_string(),
                    req_id.to_owned(),
                )
                .await
                .expect("chat state actor should be alive");
            xai_grok_telemetry::unified_log::debug(
                "shell.turn.build_request_done",
                Some(self.session_info.id.0.as_ref()),
                Some(serde_json::json!({
                    "build_request_ms": build_req_start.elapsed().as_millis() as u64,
                    "loop_index": loop_index,
                })),
            );
            let mut request = request;
            self.add_experimental_context_guidance(&mut request);
            if !crate::model_image_input::model_accepts_images(
                request.model.as_deref().unwrap_or(""),
            ) {
                let stripped = request.strip_images();
                if !stripped.is_empty() {
                    tracing::info!(
                        session_id = %self.session_info.id,
                        count = stripped.len(),
                        model = request.model.as_deref().unwrap_or(""),
                        "stripped image input for text-only model"
                    );
                }
            }
            request.x_grok_session_id = Some(self.session_info.id.to_string());
            request.x_grok_cache_affinity_id = Some(self.prompt_cache_affinity_id());
            request.x_grok_turn_idx =
                Some(self.chat_state_handle.get_prompt_index().await.to_string());
            request.x_grok_agent_id = Some(xai_grok_telemetry::id::agent_id());
            request.x_grok_transient_retry =
                (transient_retry_attempts > 0).then(|| transient_retry_attempts.to_string());
            if request.x_grok_deployment_id.is_none() {
                request.x_grok_deployment_id = crate::managed_config::resolve_deployment_id(
                    crate::managed_config::resolve_deployment_key().as_deref(),
                );
            }
            if structured_output_native {
                request.json_schema = json_schema.clone();
            }
            request.hosted_tools = tool_surface.hosted_tools;
            request.max_output_tokens = self
                .tool_context
                .clamp_task_model_request(request.max_output_tokens)
                .map_err(|message| acp::Error::internal_error().data(message))?;
            let request_summary =
                crate::session::cache_tracker::CacheTracker::summarize_request(&request);
            if salvage.enabled() {
                request.length_policy = xai_grok_sampling_types::LengthPolicy::CompletePartial;
            }
            self.emit_event(crate::session::events::Event::PhaseChanged {
                phase: crate::session::events::Phase::WaitingForModel,
            });
            self.observability_bridge
                .emit(
                    xai_tool_protocol::session_event::SessionEvent::PhaseChanged {
                        phase: xai_tool_protocol::session_event::SessionPhase::Sampling,
                    },
                )
                .await;
            xai_grok_telemetry::unified_log::info(
                "shell.turn.inference_start",
                Some(self.session_info.id.0.as_ref()),
                Some(serde_json::json!({
                    "loop_index": loop_index,
                    "elapsed_since_turn_start_ms": conv_turn_start.elapsed().as_millis() as u64,
                    "transient_retry_attempts": transient_retry_attempts,
                })),
            );
            let requested_model =
                crate::session::telemetry::requested_model_snapshot(request.model.as_deref());
            self.mark_answer_mode();
            let model_timer = std::time::Instant::now();
            let (response, latency) = match self
                .run_turn_via_sampler_bounded(
                    request.clone(),
                    !codex_auth_retry_attempted,
                    &mut rate_limit_waits,
                    TransientRetryState {
                        step_attempts: transient_retry_attempts,
                        prompt_attempts: self.transient_retries_prompt_total.get(),
                        episode_start: self.transient_episode_start.get(),
                        enabled: transient_retry_enabled,
                    },
                    salvage.awaiting_continuation(),
                    compaction_refills,
                )
                .await
            {
                Ok(SamplerTurnOutcome::Response(r, latency)) => {
                    salvage.response_arrived();
                    (r, latency)
                }
                Err(error) => {
                    if salvage.awaiting_continuation()
                        && crate::sampling::error::is_max_tokens_turn_error(&error)
                    {
                        salvage.response_arrived();
                        xai_grok_telemetry::unified_log::warn(
                            "shell.turn.length_empty_continuation",
                            Some(self.session_info.id.0.as_ref()),
                            Some(serde_json::json!({
                                "continue_attempts": salvage.continues(),
                                "continue_budget": salvage.budget(),
                                "cause": error
                                    .data
                                    .as_ref()
                                    .and_then(|d| {
                                        d.get(crate::sampling::error::SALVAGE_CAUSE_KEY)
                                    })
                                    .and_then(|v| v.as_str())
                                    .unwrap_or(crate::sampling::error::SALVAGE_CAUSE_EMPTY),
                            })),
                        );
                        if self.drain_interjections_at_safe_point().await {
                            salvage.round_boundary();
                            tracing::info!(
                                "Drained interjection(s) after an empty continuation; continuing"
                            );
                            continue;
                        }
                        self.chat_state_handle.pop_stranded_continue_reminder();
                        let structured_output = match structured_output_validator.as_ref() {
                            Some(validator) => self
                                .chat_state_handle
                                .get_trailing_assistant_report()
                                .await
                                .map(|text| validate_structured_output(validator, &text)),
                            None => None,
                        };
                        let snapshot = self
                            .finalize_turn_bookkeeping(
                                req_id,
                                conv_turn_start,
                                &turn_span_totals,
                                model_fingerprint.clone(),
                            )
                            .await;
                        return Ok(TurnOutcome::Completed {
                            snapshot: Box::new(snapshot),
                            tools_called: turn_tools_called,
                            structured_output,
                            stop: CompletedStop::MaxTokens,
                        });
                    }
                    salvage.response_arrived();
                    salvage.step_boundary();
                    self.tool_context.fail_task_output_usage_closed();
                    return Err(error);
                }
                Ok(SamplerTurnOutcome::RetryTransient { kind, status_code }) => {
                    if matches!(kind, xai_grok_sampler::SamplingErrorKind::Api) {
                        auth_retry_schedule.reset_on_success();
                    }
                    let delay = xai_grok_sampler::jitter_backoff(transient_backoff_delay(
                        transient_retry_attempts,
                    ));
                    transient_retry_attempts += 1;
                    let prompt_total = self.transient_retries_prompt_total.get() + 1;
                    self.transient_retries_prompt_total.set(prompt_total);
                    if self.transient_episode_start.get().is_none() {
                        self.transient_episode_start
                            .set(Some(tokio::time::Instant::now()));
                    }
                    let display_max =
                        transient_display_ceiling(transient_retry_attempts, prompt_total);
                    xai_grok_telemetry::unified_log::warn(
                        "shell.turn.transient_retry_backoff",
                        Some(self.session_info.id.0.as_ref()),
                        Some(serde_json::json!({
                            "loop_index": loop_index,
                            "kind": kind.as_str(),
                            "status_code": status_code,
                            "attempt": transient_retry_attempts,
                            "max_retries": display_max,
                            "delay_ms": delay.as_millis() as u64,
                        })),
                    );
                    let cause = match kind {
                        xai_grok_sampler::SamplingErrorKind::IdleTimeout => "Response stalled",
                        xai_grok_sampler::SamplingErrorKind::Http => "Connection problem",
                        _ => "Server error",
                    };
                    self.send_xai_notification(XaiSessionUpdate::RetryState(
                        crate::extensions::notification::RetryState::Retrying {
                            attempt: transient_retry_attempts,
                            max_retries: display_max,
                            reason: format!("{cause}; retrying request"),
                            error_type: Some(kind.as_str().to_string()),
                        },
                    ))
                    .await;
                    sleep(delay).await;
                    continue;
                }
                Ok(SamplerTurnOutcome::CompactAndResubmit) => {
                    auth_retry_schedule.reset_on_success();
                    transient_retry_attempts = 0;
                    continue;
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Codex,
                    ..
                }) => {
                    // Codex OAuth refresh is one-shot; do not share xAI AuthManager budget.
                    codex_auth_retry_attempted = true;
                    self.send_xai_notification(XaiSessionUpdate::RetryState(
                        crate::extensions::notification::RetryState::Retrying {
                            attempt: 1,
                            max_retries: 1,
                            reason: "Refreshed Codex OAuth after 401; retrying request".to_string(),
                            error_type: None,
                        },
                    ))
                    .await;
                    continue;
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Xai,
                    credential,
                    store,
                }) => {
                    if auth_retry_schedule.reset_if_incident_spans_suspend() {
                        tracing::info!("auth 401 retry: incident spanned a suspend; budget reset");
                        xai_grok_telemetry::unified_log::info(
                            "shell.turn.auth_retry_reset_after_suspend",
                            Some(self.session_info.id.0.as_ref()),
                            Some(serde_json::json!({ "loop_index": loop_index })),
                        );
                    }
                    match auth_retry_schedule.on_recovered_401(credential) {
                        AuthRetryDecision::UnchargedResubmit { resubmit } => {
                            tracing::warn!(
                                resubmit,
                                "auth 401 retry: no credential was sent; resubmitting uncharged"
                            );
                            xai_grok_telemetry::unified_log::warn(
                                "shell.turn.auth_resubmit_uncharged",
                                Some(self.session_info.id.0.as_ref()),
                                Some(serde_json::json!({
                                    "loop_index": loop_index,
                                    "resubmit": resubmit,
                                    "max_resubmits": AuthRetrySchedule::MAX_UNCHARGED_RESUBMITS,
                                })),
                            );
                            self.send_xai_notification(XaiSessionUpdate::RetryState(
                                crate::extensions::notification::RetryState::Retrying {
                                    attempt: resubmit,
                                    max_retries: AuthRetrySchedule::MAX_UNCHARGED_RESUBMITS,
                                    reason: "Re-authenticated after 401 (request carried no \
                                             credential); retrying request"
                                        .to_string(),
                                    error_type: None,
                                },
                            ))
                            .await;
                            pace_uncharged_resubmit(store, self.auth_manager.as_ref()).await;
                            continue;
                        }
                        AuthRetryDecision::Backoff { attempt, delay } => {
                            let delay_ms = delay.as_millis() as u64;
                            tracing::warn!(
                                attempt,
                                delay_ms,
                                "auth 401 retry: backing off before resubmit"
                            );
                            xai_grok_telemetry::unified_log::warn(
                                "shell.turn.auth_retry_backoff",
                                Some(self.session_info.id.0.as_ref()),
                                Some(serde_json::json!({
                                    "loop_index": loop_index,
                                    "attempt": attempt,
                                    "max_retries": AuthRetrySchedule::MAX_RETRIES,
                                    "delay_ms": delay_ms,
                                })),
                            );
                            self.send_xai_notification(XaiSessionUpdate::RetryState(
                                crate::extensions::notification::RetryState::Retrying {
                                    attempt,
                                    max_retries: AuthRetrySchedule::MAX_RETRIES,
                                    reason: "Re-authenticated after 401; retrying request"
                                        .to_string(),
                                    error_type: None,
                                },
                            ))
                            .await;
                            sleep(delay).await;
                            continue;
                        }
                        decision @ (AuthRetryDecision::Exhausted
                        | AuthRetryDecision::RunawayGuard { .. }) => {
                            let (_awake, wall, suspended) = conv_turn_clock.elapsed_split();
                            let duration_note = if suspended >= std::time::Duration::from_secs(1) {
                                format!(
                                    " Turn ran {} wall-clock, {} of it suspended.",
                                    human_duration(wall),
                                    human_duration(suspended)
                                )
                            } else {
                                format!(" Turn ran {} wall-clock.", human_duration(wall))
                            };
                            let (rejections, authenticated) = auth_retry_schedule.incident_counts();
                            let uncharged = auth_retry_schedule.uncharged_rejections();
                            let msg = match decision {
                                AuthRetryDecision::RunawayGuard { rejections } => {
                                    format!(
                                        "Auth recovery kept succeeding but {rejections} requests \
                                     were rejected (401) before a credential could be sent, \
                                     with no successful response in between; stopping as a \
                                     runaway guard.{duration_note}"
                                    )
                                }
                                _ if authenticated == rejections => {
                                    format!(
                                        "Auth recovery succeeded but {rejections} authenticated \
                                     inference requests were still rejected (401); giving up \
                                     after {} retries.{duration_note}",
                                        AuthRetrySchedule::MAX_RETRIES
                                    )
                                }
                                _ => {
                                    format!(
                                        "Auth retry budget exhausted after {rejections} \
                                     post-recovery 401s ({authenticated} provably carried a \
                                     credential).{duration_note}"
                                    )
                                }
                            };
                            tracing::error!(
                                %msg,
                                rejections,
                                authenticated,
                                uncharged,
                                awake_secs = _awake.as_secs(),
                                wall_secs = wall.as_secs(),
                                suspended_secs = suspended.as_secs(),
                            );
                            xai_grok_telemetry::unified_log::error(
                                "shell.turn.auth_retry_exhausted",
                                Some(self.session_info.id.0.as_ref()),
                                Some(serde_json::json!({
                                    "loop_index": loop_index,
                                    "rejections": rejections,
                                    "authenticated": authenticated,
                                    "uncharged": uncharged,
                                    "awake_secs": _awake.as_secs(),
                                    "wall_secs": wall.as_secs(),
                                    "suspended_secs": suspended.as_secs(),
                                })),
                            );
                            return Err(self.fail_turn_auth_budget_exhausted(msg).await);
                        }
                    }
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Kimi,
                    ..
                }) => {
                    return Err(acp::Error::internal_error()
                        .data("Kimi API-key authentication cannot be refreshed automatically"));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Fireworks,
                    ..
                }) => {
                    return Err(acp::Error::internal_error().data(
                        "Fireworks AI API-key authentication cannot be refreshed automatically",
                    ));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::DeepSeek,
                    ..
                }) => {
                    return Err(acp::Error::internal_error().data(
                        "DeepSeek API-key authentication cannot be refreshed automatically",
                    ));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Meta,
                    ..
                }) => {
                    return Err(acp::Error::internal_error()
                        .data("Meta API-key authentication cannot be refreshed automatically"));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Wafer,
                    ..
                }) => {
                    return Err(acp::Error::internal_error()
                        .data("Wafer API-key authentication cannot be refreshed automatically"));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Zai,
                    ..
                }) => {
                    return Err(acp::Error::internal_error()
                        .data("Z AI API-key authentication cannot be refreshed automatically"));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Runinfra,
                    ..
                }) => {
                    return Err(acp::Error::internal_error().data(
                        "RunInfra API-key authentication cannot be refreshed automatically",
                    ));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Gemini,
                    ..
                }) => {
                    return Err(acp::Error::internal_error()
                        .data("Gemini API-key authentication cannot be refreshed automatically"));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::OpenCodeGo,
                    ..
                }) => {
                    return Err(acp::Error::internal_error().data(
                        "OpenCode Go API-key authentication cannot be refreshed automatically",
                    ));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::OpenRouter,
                    ..
                }) => {
                    return Err(acp::Error::internal_error().data(
                        "OpenRouter API-key authentication cannot be refreshed automatically",
                    ));
                }
                Ok(SamplerTurnOutcome::RefreshAuthAndResubmit {
                    provider: xai_grok_sampling_types::ModelProvider::Custom,
                    ..
                }) => {
                    return Err(acp::Error::internal_error().data(
                        "Custom endpoint authentication cannot be refreshed automatically: check the API key, credential header (bearer vs x_api_key), and wire format saved for this model",
                    ));
                }
            };
            auth_retry_schedule.reset_on_success();
            codex_auth_retry_attempted = false;
            transient_retry_attempts = 0;
            self.transient_episode_start.set(None);
            let model_elapsed_ms = model_timer.elapsed().as_millis() as u64;
            let usage = response.usage.as_ref();
            let prompt_tokens = usage.map(|u| u.prompt_tokens);
            let cached_prompt_tokens = usage.map(|u| u.cached_prompt_tokens);
            let completion_tokens = usage.map(|u| u.completion_tokens);
            let reasoning_tokens = usage.map(|u| u.reasoning_tokens);
            self.long_reasoning_turn_state.lock().record_call(
                self.long_reasoning_reminder,
                reasoning_tokens.unwrap_or(0),
                completion_tokens.unwrap_or(0),
            );
            let ttft_ms = latency.time_to_first_token_ms;
            let tokens_per_sec = match completion_tokens {
                Some(ct) if ct > 0 => {
                    let decode_ms = match ttft_ms {
                        Some(ttft) if model_elapsed_ms > ttft => model_elapsed_ms - ttft,
                        _ => model_elapsed_ms,
                    };
                    (decode_ms > 0).then(|| {
                        let tps = f64::from(ct) * 1000.0 / decode_ms as f64;
                        (tps * 10.0).round() / 10.0
                    })
                }
                _ => None,
            };
            xai_grok_telemetry::unified_log::info(
                "shell.turn.inference_done",
                Some(self.session_info.id.0.as_ref()),
                Some(serde_json::json!({
                    "loop_index": loop_index,
                    "model_elapsed_ms": model_elapsed_ms,
                    "elapsed_since_turn_start_ms": conv_turn_start.elapsed().as_millis() as u64,
                    "ttft_ms": ttft_ms,
                    "itl_p50_ms": latency.itl_p50_ms,
                    "attempts": latency.attempts,
                    "prompt_tokens": prompt_tokens,
                    "cached_prompt_tokens": cached_prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "tokens_per_sec": tokens_per_sec,
                })),
            );
            let turn_idx_str = self.chat_state_handle.get_prompt_index().await.to_string();
            self.cache_tracker.borrow_mut().record_turn_outcome(
                Some(self.session_info.id.0.as_ref()),
                &turn_idx_str,
                loop_index,
                prompt_tokens.unwrap_or(0),
                cached_prompt_tokens.unwrap_or(0),
                completion_tokens.unwrap_or(0),
                model_timer,
                request_summary,
                Some(model_provider),
                Some(turn_sampling_config.model.as_str()),
            );
            if let Some(usage) = response.usage.as_ref() {
                self.chat_state_handle
                    .record_token_usage(u64::from(usage.total_tokens));
                self.send_available_commands_update().await;
            }
            turn_span_totals.record(&tracing::Span::current(), &response);
            let _ = self.compaction.auto_compact_suppressed.compare_exchange(
                crate::session::compaction_config::SUPPRESS_UNTIL_SUCCESS,
                crate::session::compaction_config::SUPPRESS_NONE,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            );
            self.clear_auth_compact_suppression();
            let model_duration_ms = model_timer.elapsed().as_millis() as u64;
            {
                let model_id = self.current_model_id().await;
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::ModelResponseReceived {
                        model_id,
                        duration_ms: model_duration_ms,
                        stop_reason: response
                            .stop_reason
                            .as_ref()
                            .map(|r| format!("{r:?}").to_ascii_lowercase()),
                        prompt_tokens: response.usage.as_ref().map(|u| u.prompt_tokens),
                        completion_tokens: response.usage.as_ref().map(|u| u.completion_tokens),
                        reasoning_tokens: response.usage.as_ref().map(|u| u.reasoning_tokens),
                        cached_prompt_tokens: response
                            .usage
                            .as_ref()
                            .map(|u| u.cached_prompt_tokens),
                        cache_creation_tokens: response
                            .usage
                            .as_ref()
                            .map(|u| u.cache_creation_prompt_tokens),
                        cost_usd_ticks: response.cost_usd_ticks,
                    },
                );
            }
            self.record_response_token_usage(&response, Some(model_duration_ms));
            let response_completed = self.response_completed_update(&response);
            if let Some(mut pt) = prompt_timing.take() {
                pt.record_stream_latency(
                    latency.time_to_first_token_ms,
                    latency.time_to_last_byte_ms,
                );
                pt.record_model_result(
                    latency.attempts,
                    response.usage.as_ref().map(|u| u.completion_tokens),
                );
                let mcp_count = self.mcp_state.lock().await.configs.len() as u32;
                let mcp_tools = self
                    .agent
                    .borrow()
                    .tool_bridge()
                    .tool_definitions()
                    .await
                    .iter()
                    .filter(|t| t.function.name.contains("__"))
                    .count() as u32;
                let turn_index = self
                    .chat_state_handle
                    .get_prompt_index()
                    .await
                    .saturating_sub(1) as u32;
                pt.emit(
                    model_duration_ms,
                    turn_index,
                    mcp_count,
                    mcp_tools,
                    self.mcp_strategy.get(),
                    self.current_model_id().await,
                );
            }
            let mut tool_calls = response.tool_calls().to_vec();
            let over_cap = self.media_gen_over_cap(&tool_calls);
            if xai_grok_tools::media_gen_limits::should_resample_egregious(
                &over_cap,
                media_gen_resamples,
                MAX_MEDIA_GEN_OVER_CAP_RESAMPLES,
            ) {
                media_gen_resamples += 1;
                let egregious: Vec<_> = over_cap.into_iter().filter(|o| o.is_egregious()).collect();
                let reminder = xai_grok_tools::media_gen_limits::resample_reminder(&egregious);
                tracing::warn!(
                    session_id = %self.session_info.id,
                    resample = media_gen_resamples,
                    "media_gen 2x over-cap — discarding generation and resampling"
                );
                xai_grok_telemetry::unified_log::info(
                    "shell.media_gen.batch_resampled",
                    Some(self.session_info.id.0.as_ref()),
                    Some(serde_json::json!({
                        "over": egregious.iter().map(|o| serde_json::json!({
                            "tool_name": o.name,
                            "total": o.total,
                            "max": o.max,
                        })).collect::<Vec<_>>(),
                        "attempt": media_gen_resamples,
                        "max_retries": MAX_MEDIA_GEN_OVER_CAP_RESAMPLES,
                    })),
                );
                self.send_xai_notification(XaiSessionUpdate::RetryState(
                    crate::extensions::notification::RetryState::Retrying {
                        attempt: media_gen_resamples,
                        max_retries: MAX_MEDIA_GEN_OVER_CAP_RESAMPLES,
                        reason: "Too many parallel media-gen calls; retrying".to_string(),
                        error_type: None,
                    },
                ))
                .await;
                self.push_system_reminder(&reminder);
                continue;
            }
            metrics_drop_guard.record_model_response(tool_calls.len());
            if let Some(fp) = response
                .assistant()
                .and_then(|a| a.model_fingerprint.clone())
            {
                model_fingerprint = Some(fp);
            }
            let fallback_text = response.fallback_text();
            let stop_reason = response.stop_reason;
            let response_is_empty = response.is_empty();
            let turn_refused =
                stop_reason == Some(xai_grok_sampling_types::StopReason::ContentFilter);
            let refusal_explanation = response.stop_message.clone();
            let final_answer_text = json_schema.is_some().then(|| response.assistant_text());
            match length_salvage_streak.on_sample(
                stop_reason == Some(xai_grok_sampling_types::StopReason::Length)
                    && !tool_calls.is_empty(),
            ) {
                LengthSalvageAction::Exhausted => {
                    tracing::error!(
                        session_id = %self.session_info.id,
                        max = MAX_OUTPUT_TOKEN_LIMIT_RETRIES,
                        "consecutive Length-salvaged tool-call samples hit the cap — failing the turn"
                    );
                    self.tool_context.fail_task_output_usage_closed();
                    return Err(self.fail_turn_length_salvage_exhausted().await);
                }
                LengthSalvageAction::Proceed { inject_reminder } => {
                    if inject_reminder {
                        self.push_system_reminder(OUTPUT_TOKEN_LIMIT_REMINDER);
                    }
                }
                LengthSalvageAction::NotSalvage => {}
            }
            let usage_reported = response.usage.is_some();
            self.record_response_items(response.items, usage_reported)
                .await;
            if let Some(text) = fallback_text {
                tracing::warn!(
                    text_len = text.len(),
                    "emitting fallback AgentMessageChunk — no text chunks were streamed"
                );
                self.send_update(
                    acp::SessionUpdate::AgentMessageChunk(acp::ContentChunk::new(
                        acp::ContentBlock::Text(acp::TextContent::new(text)),
                    )),
                    None,
                )
                .await;
            }
            if turn_refused && response_is_empty {
                let mut notice = "The model provider refused to generate a response \
                     for this turn (content filter)."
                    .to_string();
                if let Some(explanation) = refusal_explanation.as_deref() {
                    notice.push_str("\n\nProvider explanation: ");
                    notice.push_str(explanation);
                }
                tracing::warn!(
                    has_explanation = refusal_explanation.is_some(),
                    "model response was a provider refusal — emitting notice chunk"
                );
                self.send_update(
                    acp::SessionUpdate::AgentMessageChunk(acp::ContentChunk::new(
                        acp::ContentBlock::Text(acp::TextContent::new(notice)),
                    )),
                    None,
                )
                .await;
            }
            self.send_buffered_xai_update(response_completed).await;
            let schema_complete_at_cap = if stop_reason
                == Some(xai_grok_sampling_types::StopReason::Length)
                && tool_calls.is_empty()
                && salvage.enabled()
                && let Some(validator) = structured_output_validator.as_ref()
            {
                let report = self.chat_state_handle.get_trailing_assistant_report().await;
                report.and_then(|text| validate_structured_output(validator, &text).ok())
            } else {
                None
            };
            if let Some(value) = &schema_complete_at_cap {
                xai_grok_telemetry::unified_log::info(
                    "shell.turn.length_schema_complete_at_cap",
                    Some(self.session_info.id.0.as_ref()),
                    Some(serde_json::json!({
                        "continue_attempts": salvage.continues(),
                        "continue_budget": salvage.budget(),
                        "document_len": value.to_string().len(),
                    })),
                );
            }
            if stop_reason == Some(xai_grok_sampling_types::StopReason::Length)
                && tool_calls.is_empty()
                && schema_complete_at_cap.is_none()
            {
                match salvage.on_length_stop() {
                    super::length_salvage::SalvageStep::Continue { inject_reminder } => {
                        if inject_reminder {
                            let tag = self.reminder_wrapper_tag();
                            self.chat_state_handle.push_user_message(
                                ConversationItem::length_continue_reminder(format!(
                                    "<{tag}>{}</{tag}>",
                                    super::length_salvage::LENGTH_CONTINUE_REMINDER_BODY
                                )),
                            );
                        }
                        tracing::warn!(
                            session_id = %self.session_info.id,
                            retry = salvage.continues(),
                            max = salvage.budget(),
                            "Output token limit exceeded — injecting reminder and retrying"
                        );
                        xai_grok_telemetry::unified_log::warn(
                            "shell.turn.length_truncation_continue",
                            Some(self.session_info.id.0.as_ref()),
                            Some(serde_json::json!({
                                "continue_attempts": salvage.continues(),
                                "continue_budget": salvage.budget(),
                            })),
                        );
                        continue;
                    }
                    super::length_salvage::SalvageStep::Exhaust => {
                        tracing::error!(
                            session_id = %self.session_info.id,
                            retries = salvage.continues(),
                            "Output token limit retries exhausted, completing the turn truncated"
                        );
                        xai_grok_telemetry::unified_log::warn(
                            "shell.turn.length_truncation_exhausted",
                            Some(self.session_info.id.0.as_ref()),
                            Some(serde_json::json!({
                                "continue_attempts": salvage.continues(),
                                "continue_budget": salvage.budget(),
                            })),
                        );
                    }
                    super::length_salvage::SalvageStep::None => {}
                }
            }
            if tool_calls.is_empty() {
                if !schema_ok
                    && !turn_refused
                    && !salvage.is_truncated()
                    && let Some(gate_cfg) = self.todo_gate_policy()
                {
                    let collected = self.collect_todo_gate_input(req_id).await;
                    let input = collected.as_input();
                    if let TodoGateDecision::Nudge { reminder, reason } = evaluate_todo_gate(&input)
                    {
                        if todo_gate_fires < gate_cfg.max_fires_per_prompt {
                            self.turn_report.verification.borrow_mut().revised = true;
                            todo_gate_fires += 1;
                            tracing::info!(
                                prompt_id = %req_id,
                                pending = ?input.pending,
                                unbacked_in_progress = ?input.in_progress_unbacked,
                                backed_in_progress = ?input.in_progress_backed,
                                backing_task_count = input.backing_task_count,
                                todo_gate_fires,
                                reason = reason.as_str(),
                                "turn-end TodoGate: nudging model to advance remaining todos"
                            );
                            self.events
                                .emit(crate::session::events::Event::TodoGateFired {
                                    fires: todo_gate_fires,
                                    pending: input.pending.len(),
                                    in_progress: input.in_progress_unbacked.len()
                                        + input.in_progress_backed.len(),
                                    reason: reason.as_str(),
                                });
                            let rendered = self
                                .tool_bridge_handle()
                                .render_prompt(&reminder, &serde_json::json!({}))
                                .await
                                .unwrap_or(reminder);
                            self.push_system_reminder(&rendered);
                            salvage.step_boundary();
                            continue;
                        }
                        let cap = gate_cfg.max_fires_per_prompt;
                        tracing::warn!(
                            prompt_id = %req_id,
                            todo_gate_cap = cap,
                            "turn-end TodoGate: exhausted retries, falling through"
                        );
                        self.events
                            .emit(crate::session::events::Event::TodoGateExhausted {
                                pending: input.pending.len(),
                            });
                        self.push_system_reminder(&format!(
                            "The agent attempted to end this turn {cap} times \
                             with todos still pending or in_progress. Falling through \
                             to user. If you want autonomous progress, prompt the agent \
                             to continue explicitly, or clean up the todo list."
                        ));
                    }
                }
                if self.drain_interjections_at_safe_point().await {
                    salvage.round_boundary();
                    tracing::info!("Drained interjection(s) before turn completion; continuing");
                    continue;
                }
                // Keep this inside the sampling loop so a correction shares
                // the original prompt's step limit, cancellation and policies.
                if !turn_refused
                    && !salvage.is_truncated()
                    && json_schema.is_none()
                    && stop_reason != Some(xai_grok_sampling_types::StopReason::Length)
                {
                    let allowed = !self.goal_loop_active()
                        && !self.plan_mode.lock().is_active()
                        && self.max_turns.is_none_or(|limit| tool_turn_count < limit);
                    if let Some(feedback) = self.verification_feedback(allowed).await {
                        self.push_system_reminder(&feedback);
                        salvage.step_boundary();
                        continue;
                    }
                }
                let snapshot = self
                    .finalize_turn_bookkeeping(
                        req_id,
                        conv_turn_start,
                        &turn_span_totals,
                        model_fingerprint.clone(),
                    )
                    .await;
                if self.drain_pending_interjections().await {
                    salvage.round_boundary();
                    tracing::info!(
                        "Drained late interjection(s) during turn-end bookkeeping; continuing"
                    );
                    continue;
                }
                let structured_output = match (
                    structured_output_validator.as_ref(),
                    final_answer_text.as_ref(),
                ) {
                    _ if schema_complete_at_cap.is_some() => schema_complete_at_cap.map(Ok),
                    (Some(validator), Some(text)) => {
                        let joined = if salvage.any_continues() {
                            self.chat_state_handle.get_trailing_assistant_report().await
                        } else {
                            None
                        };
                        Some(validate_structured_output(
                            validator,
                            joined.as_deref().unwrap_or(text),
                        ))
                    }
                    _ => None,
                };
                return Ok(TurnOutcome::Completed {
                    snapshot: Box::new(snapshot),
                    tools_called: turn_tools_called,
                    structured_output,
                    stop: if turn_refused {
                        CompletedStop::Refusal(refusal_explanation.clone().unwrap_or_default())
                    } else if salvage.is_truncated() {
                        CompletedStop::MaxTokens
                    } else {
                        CompletedStop::EndTurn
                    },
                });
            }
            salvage.step_boundary();
            if structured_output_tool && let Some(validator) = structured_output_validator.as_ref()
            {
                match self
                    .handle_structured_output_tool_call(
                        &mut tool_calls,
                        validator,
                        &mut structured_output_retries,
                    )
                    .await
                {
                    StructuredOutputStep::Complete(validated) => {
                        turn_tools_called.push(STRUCTURED_OUTPUT_TOOL.to_string());
                        let snapshot = self
                            .finalize_turn_bookkeeping(
                                req_id,
                                conv_turn_start,
                                &turn_span_totals,
                                model_fingerprint.clone(),
                            )
                            .await;
                        return Ok(TurnOutcome::Completed {
                            snapshot: Box::new(snapshot),
                            tools_called: turn_tools_called,
                            structured_output: Some(validated),
                            stop: if salvage.is_truncated() {
                                CompletedStop::MaxTokens
                            } else {
                                CompletedStop::EndTurn
                            },
                        });
                    }
                    StructuredOutputStep::Retry => continue,
                    StructuredOutputStep::Proceed => {}
                }
            }
            for tc in &tool_calls {
                if let Some((server, tool)) =
                    crate::session::mcp_servers::parse_mcp_tool_name(&tc.name)
                {
                    let span = tracing::Span::current();
                    span.record("mcp_server.name", server.as_str());
                    span.record("mcp_tool.name", tool.as_str());
                }
                turn_tools_called.push(tc.name.clone());
            }
            let step_signature = step_signature(&tool_calls);
            let step_tool_name = tool_calls
                .first()
                .map(|tc| tc.name.clone())
                .unwrap_or_default();
            let is_true_noop = self.is_run_true_step(&tool_calls).await;
            let tool_bridge = self.tool_bridge_handle();
            let step_tool_kinds = tool_calls
                .iter()
                .map(|call| tool_bridge.tool_kind(&call.name))
                .collect::<Vec<_>>();
            let step_problematic = step_is_problematically_repeating(&step_tool_kinds);
            identical_tool_calls.observe(
                &step_signature,
                &step_tool_name,
                step_problematic,
                is_true_noop,
            );
            if is_true_noop {
                xai_grok_telemetry::session_ctx::log_event(
                    xai_grok_telemetry::events::ShellTrueNoop {
                        tool_name: step_tool_name.clone(),
                    },
                );
            }
            self.emit_event(crate::session::events::Event::PhaseChanged {
                phase: crate::session::events::Phase::ToolExecution,
            });
            self.observability_bridge
                .emit(
                    xai_tool_protocol::session_event::SessionEvent::PhaseChanged {
                        phase: xai_tool_protocol::session_event::SessionPhase::ToolExecution,
                    },
                )
                .await;
            let tools_before_step = self.events.tool_count_this_turn();
            let transport_before_step = *transport_calls;
            let mut direct_tool_calls = Vec::new();
            for call in tool_calls {
                if let Some(stop) = self.current_hook_stop() {
                    return Ok(hook_stop_outcome(stop));
                }
                if let Some(patch_call) = base_tool_surface.freeform_apply_patch_call(&call) {
                    direct_tool_calls.push(patch_call);
                    continue;
                }
                if should_route_to_code_mode_control(
                    code_mode_enabled,
                    code_mode_only,
                    &call.name,
                    call.is_custom(),
                ) {
                    self.execute_code_mode_control_call(
                        &call,
                        &nested_tool_definitions,
                        code_mode_transport,
                    )
                    .await;
                    *transport_calls = transport_calls.saturating_add(1);
                    // The completed transport is not an in-flight tool. Clear
                    // it so a following direct dispatch is counted normally.
                    self.events.tool_finished();
                    if let Some(stop) = self.current_hook_stop() {
                        self.flush_code_mode_hook_followups();
                        return Ok(hook_stop_outcome(stop));
                    }
                    if let Some(abort) = self.take_code_mode_nested_abort() {
                        self.flush_code_mode_hook_followups();
                        return Ok(match abort {
                            super::tool_calls::NestedTurnAbort::PermissionReject {
                                tool_name,
                                reason,
                            } => TurnOutcome::Cancelled {
                                category: Some(
                                    crate::session::events::CancellationCategory::PermissionRejected,
                                ),
                                context: Some(crate::session::commands::CancellationContext {
                                    tool_name: Some(tool_name),
                                    reason: Some(reason),
                                    ..Default::default()
                                }),
                            },
                            super::tool_calls::NestedTurnAbort::Cancelled => {
                                TurnOutcome::Cancelled {
                                    category: Some(
                                        crate::session::events::CancellationCategory::MidTurnAbort,
                                    ),
                                    context: None,
                                }
                            }
                        });
                    }
                    continue;
                }
                direct_tool_calls.push(ToolCallResponse {
                    id: call.id.as_ref().to_owned(),
                    kind: "function".to_string(),
                    function: crate::sampling::types::ToolCallFunction {
                        name: call.name,
                        arguments: call.arguments.as_ref().to_owned(),
                    },
                    extra_content: None,
                });
            }
            if !direct_tool_calls.is_empty() {
                let execute_tool_calls_result = self
                    .execute_tool_calls(direct_tool_calls, requested_model)
                    .await;
                if let Some(stop) = self.current_hook_stop() {
                    return Ok(hook_stop_outcome(stop));
                }
                match execute_tool_calls_result {
                    Ok(ToolLoop::PermissionReject { tool_name, reason }) => {
                        return Ok(TurnOutcome::Cancelled {
                            category: Some(
                                crate::session::events::CancellationCategory::PermissionRejected,
                            ),
                            context: Some(crate::session::commands::CancellationContext {
                                tool_name: Some(tool_name),
                                reason: Some(reason),
                                ..Default::default()
                            }),
                        });
                    }
                    Ok(ToolLoop::HookDenied { .. }) => {}
                    Ok(ToolLoop::HookStop(stop)) => return Ok(hook_stop_outcome(stop)),
                    Ok(ToolLoop::Cancelled) => {
                        return Ok(TurnOutcome::Cancelled {
                            category: Some(
                                crate::session::events::CancellationCategory::PermissionCancelled,
                            ),
                            context: None,
                        });
                    }
                    Ok(ToolLoop::FollowupMessage(followup_message)) => {
                        if self
                            .events
                            .tool_count_this_turn()
                            .saturating_sub(tools_before_step)
                            .saturating_sub(transport_calls.saturating_sub(transport_before_step))
                            > 0
                        {
                            compaction_refills.note_tool_progress();
                        }
                        self.add_followup_message_as_user_turn(&followup_message)
                            .await;
                        continue;
                    }
                    _ => {}
                }
            } else {
                // Nested hooks are buffered until the enclosing transport
                // output is recorded. An exec-only round has no ordinary
                // dispatch to perform that flush for us.
                self.flush_code_mode_hook_followups();
            }
            if self
                .events
                .tool_count_this_turn()
                .saturating_sub(tools_before_step)
                .saturating_sub(transport_calls.saturating_sub(transport_before_step))
                > 0
            {
                compaction_refills.note_tool_progress();
            }
            let next_turn = tool_turn_count + 1;
            if let Some(limit) = self.max_turns
                && next_turn > limit
            {
                tracing::info!(
                    session_id = %self.session_info.id,
                    tool_turn_count,
                    limit,
                    "max-turns limit reached, stopping"
                );
                return Ok(TurnOutcome::MaxTurnsReached { limit });
            }
            tool_turn_count = next_turn;
            if self.tool_context.task_output_token_budget.is_none()
                && let Some(trigger_info) = self.check_preflight_overflow().await
            {
                compaction_refills.record_compaction()?;
                if let Err(e) = self.run_compact_only(trigger_info).await {
                    tracing::error!(error = %e, "Preflight overflow compaction failed");
                    if Self::is_auth_compact_error(&e) {
                        return Err(self.surface_compact_auth_failure(e).await);
                    }
                }
                continue;
            }
        }
    }
}

fn hook_stop_outcome(stop: xai_grok_hooks::dispatcher::StopBlock) -> TurnOutcome {
    TurnOutcome::Cancelled {
        category: Some(crate::session::events::CancellationCategory::HookDenied),
        context: Some(crate::session::commands::CancellationContext {
            hook_name: Some(stop.hook_name),
            reason: Some(stop.reason),
            ..Default::default()
        }),
    }
}

const MAX_CONSECUTIVE_CONTEXT_REFILLS: u8 = 3;

/// Counts compactions across threshold, preflight and provider-overflow paths.
/// A successful sample alone is not progress: tool output may immediately
/// refill the context. Reset only after a tool ran and the next threshold
/// check confirms that the resulting history has room to continue.
#[derive(Default)]
pub(super) struct AutoCompactionRefillGuard {
    consecutive: u8,
    tool_progress: bool,
}

impl AutoCompactionRefillGuard {
    fn can_compact(&self) -> bool {
        self.consecutive < MAX_CONSECUTIVE_CONTEXT_REFILLS
    }

    pub(super) fn record_compaction(&mut self) -> Result<(), acp::Error> {
        if !self.can_compact() {
            return Err(compaction_refill_limit_error());
        }
        self.consecutive += 1;
        self.tool_progress = false;
        Ok(())
    }

    fn note_tool_progress(&mut self) {
        self.tool_progress = true;
    }

    fn observe_below_threshold(&mut self) {
        if self.tool_progress {
            self.consecutive = 0;
            self.tool_progress = false;
        }
    }
}

pub(super) fn compaction_refill_limit_error() -> acp::Error {
    acp::Error::internal_error().data(
        "Automatic compaction stopped after three consecutive context refills. Reduce the context or start a new session.",
    )
}

#[cfg(test)]
mod context_refill_tests {
    use super::AutoCompactionRefillGuard;

    #[test]
    fn compaction_refills_are_bounded_across_paths_and_reset_after_progress() {
        let mut guard = AutoCompactionRefillGuard::default();
        // Pre-sample, provider overflow and preflight each use this guard.
        for _ in 0..3 {
            assert!(guard.can_compact());
            guard.record_compaction().unwrap();
            // A sample or tool call that immediately refills is not a reset.
            guard.note_tool_progress();
        }
        assert!(!guard.can_compact());
        assert!(guard.record_compaction().is_err());
        guard.observe_below_threshold();
        assert!(guard.can_compact());
        for _ in 0..3 {
            guard.record_compaction().unwrap();
            // Seeing a low context without intervening work is insufficient.
            guard.observe_below_threshold();
        }
        assert!(!guard.can_compact());
    }
}

fn is_problematically_repeating_kind(kind: Option<ToolKind>) -> bool {
    matches!(kind, Some(ToolKind::Read | ToolKind::Plan))
}
/// Whether a whole sampling step belongs in the tight tier: every call in it must be a problematically repeating kind.
///
/// Order-insensitive, like [`step_signature`]: a reordered step is the same step, so it must not flip tiers.
/// Requiring *every* call, rather than any, keeps a mixed step in the looser tier.
/// One call that can legitimately repeat (polling a job) makes repeating the whole step legitimate.
fn step_is_problematically_repeating(kinds: &[Option<ToolKind>]) -> bool {
    !kinds.is_empty()
        && kinds
            .iter()
            .all(|kind| is_problematically_repeating_kind(*kind))
}
pub(super) const NUDGE_AFTER_IDENTICAL_PROBLEMATIC_TOOL_CALLS: u32 = 4;
pub(super) const NUDGE_AFTER_IDENTICAL_TOOL_CALLS: u32 = 8;
pub(super) const MAX_CONSECUTIVE_IDENTICAL_PROBLEMATIC_TOOL_CALLS: u32 = 8;
pub(super) const MAX_CONSECUTIVE_IDENTICAL_TOOL_CALLS: u32 = 12;
const MAX_CONSECUTIVE_TRUE_NOOPS: u32 = 4;
const _: () = assert!(NUDGE_AFTER_IDENTICAL_TOOL_CALLS < MAX_CONSECUTIVE_IDENTICAL_TOOL_CALLS);
const _: () = assert!(MAX_CONSECUTIVE_TRUE_NOOPS < NUDGE_AFTER_IDENTICAL_TOOL_CALLS);
const ACTION_STATIONARITY_NUDGE_TEMPLATE: &str = "You have called the same tool \
     (`${{ tool_name }}`) with the exact same arguments ${{ run_len }} times in a row — \
     you appear to be stuck in a polling loop. Stop repeating this call. If you are \
     waiting on a long-running job or command, use a background task${%- if tools.by_kind.monitor %} \
     or the `${{ tools.by_kind.monitor }}` tool${%- endif %}, or run a single `sleep` and \
     then check once — do not poll in a tight loop. If you cannot make progress, stop and \
     tell the user what you are waiting for. This turn will be halted automatically if the \
     identical call keeps repeating.";

fn actor_uses_experience_memory(
    is_subagent: bool,
    memory: &super::memory_state::SessionMemory,
) -> bool {
    !is_subagent && memory.uses_legacy_pipeline()
}

fn visible_turn_experience_ids(
    briefing: &xai_grok_memory::experience::types::ExperienceBriefing,
    rendered: &str,
) -> Vec<String> {
    let mut experience_ids = Vec::new();
    for (section, experiences, negative) in [
        ("Recommended:", &briefing.recommended, false),
        ("Avoid:", &briefing.avoid, true),
        ("Uncertain:", &briefing.uncertain, false),
    ] {
        let mut matching_section = false;
        let mut rendered_guidance = rendered.lines().filter_map(|line| {
            if matches!(line, "Recommended:" | "Avoid:" | "Uncertain:") {
                matching_section = line == section;
                return None;
            }
            if line == "Contradictory evidence; compare applicability:" {
                matching_section = false;
                return None;
            }
            (matching_section && line.starts_with("- ")).then_some(line)
        });

        for experience in experiences {
            let memory = &experience.memory;
            let guidance = if negative {
                memory.anti_pattern.as_deref().unwrap_or(&memory.lesson)
            } else {
                memory.recommendation.as_deref().unwrap_or(&memory.lesson)
            };
            let normalized = guidance.split_whitespace().collect::<Vec<_>>().join(" ");
            let visible_prefix: String = normalized.chars().take(80).collect();
            if visible_prefix.is_empty() {
                continue;
            }

            let Some(rendered_line) = rendered_guidance.next() else {
                break;
            };
            if rendered_line
                .strip_prefix("- ")
                .is_some_and(|guidance| guidance.starts_with(&visible_prefix))
            {
                experience_ids.push(memory.id.clone());
            } else {
                break;
            }
        }
    }

    experience_ids
}

fn latest_experience_tool_failure(conversation: &[ConversationItem]) -> Option<(String, String)> {
    let mut latest_tool_results = Vec::new();
    for item in conversation.iter().rev() {
        match item {
            ConversationItem::ToolResult(result) => {
                latest_tool_results
                    .push((result.tool_call_id.as_str(), result.content.to_string()));
            }
            ConversationItem::CustomToolOutput(result) => {
                latest_tool_results.push((result.call_id.as_str(), result.text_content()));
            }
            ConversationItem::Assistant(assistant) => {
                for (tool_call_id, output) in latest_tool_results {
                    let Some(tool_call) = assistant.tool_calls.iter().find(|tool_call| {
                        tool_call.call_id() == tool_call_id || tool_call.id.as_ref() == tool_call_id
                    }) else {
                        continue;
                    };
                    if is_experience_execution_tool(&tool_call.name)
                        && tool_output_objectively_failed(&output)
                        && xai_grok_memory::experience::extraction::classify_failure(&output)
                            .is_some()
                    {
                        return Some((tool_call_id.to_owned(), output));
                    }
                }
                break;
            }
            ConversationItem::User(user) if user.synthetic_reason.is_some() => {}
            _ => break,
        }
    }
    None
}

fn latest_authenticated_experience_failure(
    conversation: &[ConversationItem],
    current_turn_number: u64,
    nested_failure: Option<&crate::session::memory::experience_ledger::NestedToolEvidence>,
) -> Option<(String, String)> {
    if let Some(failure) = latest_experience_tool_failure(conversation) {
        return Some(failure);
    }

    let nested_failure = nested_failure?;
    if nested_failure.turn_number != current_turn_number
        || !is_experience_execution_tool(&nested_failure.tool_name)
        || nested_failure.command.is_none()
        || !(nested_failure.succeeded == Some(false)
            || nested_failure
                .exit_code
                .is_some_and(|exit_code| exit_code != 0))
        || nested_failure.task_fingerprint.as_deref()
            != crate::session::memory::experience_ledger::latest_task_fingerprint(conversation)
                .as_deref()
    {
        return None;
    }

    let queries = crate::session::helpers::session_compact::extract_real_user_queries(conversation);
    let task = crate::session::memory::hooks::latest_substantive_task(&queries)?;
    let task_start = conversation
        .iter()
        .enumerate()
        .rev()
        .find_map(|(position, item)| {
            matches!(item, ConversationItem::User(_))
                .then(|| {
                    crate::session::helpers::session_compact::extract_real_user_queries(
                        std::slice::from_ref(item),
                    )
                })
                .filter(|queries| queries.iter().any(|query| query == task))
                .map(|_| position)
        })?;
    if nested_failure.conversation_position <= conversation.len()
        && nested_failure.conversation_position < task_start
    {
        return None;
    }

    if latest_experience_execution_result_position(conversation).is_some_and(|position| {
        position >= nested_failure.conversation_position
            || nested_failure.conversation_position > conversation.len()
    }) {
        return None;
    }

    let failure_output = match nested_failure.exit_code {
        Some(exit_code) => format!("exit: {exit_code}\n{}", nested_failure.output),
        None => nested_failure.output.clone(),
    };
    Some((nested_failure.tool_call_id.clone(), failure_output))
}

fn latest_experience_execution_result_position(conversation: &[ConversationItem]) -> Option<usize> {
    let mut execution_call_ids = std::collections::HashSet::new();
    let mut latest_position = None;

    for (position, item) in conversation.iter().enumerate() {
        match item {
            ConversationItem::Assistant(assistant) => {
                for call in &assistant.tool_calls {
                    if is_experience_execution_tool(&call.name) {
                        execution_call_ids.insert(call.id.as_ref().to_owned());
                        execution_call_ids.insert(call.call_id().to_owned());
                    }
                }
            }
            ConversationItem::ToolResult(result)
                if execution_call_ids.contains(&result.tool_call_id) =>
            {
                latest_position = Some(position);
            }
            ConversationItem::CustomToolOutput(output)
                if execution_call_ids.contains(&output.call_id) =>
            {
                latest_position = Some(position);
            }
            _ => {}
        }
    }

    latest_position
}

fn is_experience_execution_tool(name: &str) -> bool {
    matches!(
        name,
        "run_terminal_command"
            | "run_terminal_cmd"
            | "exec_command"
            | "run_command"
            | "bash"
            | "shell"
    )
}

fn tool_output_objectively_failed(output: &str) -> bool {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(output)
        && let Some(verdict) = structured_tool_failure_verdict(&value)
    {
        return verdict;
    }

    unstructured_tool_failure_verdict(output).unwrap_or(false)
}

fn unstructured_tool_failure_verdict(output: &str) -> Option<bool> {
    let mut exit_verdict = None;
    let mut successful_test_summary = false;
    let mut failed_test_summary = false;
    let mut anchored_failure = false;

    for line in output.lines() {
        let lowered = line.trim().to_ascii_lowercase();
        for prefix in [
            "exit code:",
            "exit_code:",
            "exit:",
            "exit status:",
            "process exited with code",
            "process exited with status",
            "command exited with code",
            "command exited with status",
        ] {
            if let Some(remainder) = lowered.strip_prefix(prefix)
                && let Some(code) = remainder
                    .trim_start_matches([' ', ':', '='])
                    .split_whitespace()
                    .next()
                    .and_then(|value| value.trim_end_matches([',', '.', ';']).parse::<i32>().ok())
            {
                exit_verdict = Some(code != 0);
            }
        }

        if lowered.starts_with("test result:") {
            if lowered.contains("test result: failed") || has_nonzero_failed_count(&lowered) {
                failed_test_summary = true;
            } else if lowered.contains("test result: ok") || lowered.contains("0 failed") {
                successful_test_summary = true;
            }
        } else if lowered.contains(" failed") && lowered.contains(" passed") {
            if has_nonzero_failed_count(&lowered) {
                failed_test_summary = true;
            } else if lowered.contains("0 failed") {
                successful_test_summary = true;
            }
        }
        if lowered == "failures:"
            || lowered.starts_with("failed:")
            || lowered.starts_with("fatal:")
            || lowered.starts_with("command failed")
            || lowered.starts_with("timed out")
            || lowered.starts_with("timeout:")
            || ((lowered.starts_with("error:") || lowered.starts_with("error["))
                && !lowered.starts_with("error: 0"))
            || (lowered.starts_with("thread '") && lowered.contains(" panicked at "))
        {
            anchored_failure = true;
        }
    }

    if let Some(verdict) = exit_verdict {
        return Some(verdict);
    }
    if failed_test_summary {
        return Some(true);
    }
    if successful_test_summary {
        return Some(false);
    }
    anchored_failure.then_some(true)
}

fn structured_tool_failure_verdict(value: &serde_json::Value) -> Option<bool> {
    if let Some(values) = value.as_array() {
        let mut verdict = None;
        for value in values {
            match structured_tool_failure_verdict(value) {
                Some(true) => return Some(true),
                Some(false) => verdict = Some(false),
                None => {}
            }
        }
        return verdict;
    }
    if let Some(text) = value.as_str() {
        if let Ok(nested) = serde_json::from_str::<serde_json::Value>(text) {
            return structured_tool_failure_verdict(&nested);
        }
        return unstructured_tool_failure_verdict(text);
    }

    let object = value.as_object()?;
    for key in ["exit_code", "exit_status"] {
        if let Some(code) = object.get(key).and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
        }) {
            return Some(code != 0);
        }
    }
    let mut wrapper_verdict = None;
    if let Some(success) = object.get("success").and_then(serde_json::Value::as_bool) {
        if !success {
            return Some(true);
        }
        wrapper_verdict = Some(false);
    }
    if let Some(is_error) = object.get("is_error").and_then(serde_json::Value::as_bool) {
        if is_error {
            return Some(true);
        }
        wrapper_verdict = Some(false);
    }
    if object.get("timed_out").and_then(serde_json::Value::as_bool) == Some(true) {
        return Some(true);
    }
    if let Some(status) = object.get("status").and_then(serde_json::Value::as_str) {
        match status.to_ascii_lowercase().as_str() {
            "failed" | "failure" | "error" | "timed_out" | "timeout" => return Some(true),
            "ok" | "success" | "succeeded" | "completed" | "running" | "pending" => {
                wrapper_verdict = Some(false);
            }
            _ => {}
        }
    }
    let mut nested_verdict = None;
    for key in ["result", "data", "output", "text", "content"] {
        if let Some(verdict) = object.get(key).and_then(structured_tool_failure_verdict) {
            if verdict {
                return Some(true);
            }
            nested_verdict = Some(false);
        }
    }
    nested_verdict.or(wrapper_verdict)
}

fn failure_retrieval_context(failure_name: &str) -> String {
    let mut context = String::with_capacity(failure_name.len() + 4);
    for (index, character) in failure_name.chars().enumerate() {
        if index > 0 && character.is_uppercase() {
            context.push(' ');
        }
        context.extend(character.to_lowercase());
    }
    context
}

fn has_nonzero_failed_count(summary: &str) -> bool {
    summary
        .split("failed")
        .next()
        .and_then(|prefix| prefix.split_whitespace().last())
        .and_then(|count| count.parse::<u64>().ok())
        .is_some_and(|count| count > 0)
}

fn conversation_has_experience_failure_marker(
    conversation: &[ConversationItem],
    fingerprint: u64,
) -> bool {
    let marker = crate::session::helpers::memory_context::experience_failure_marker(fingerprint);
    conversation.iter().rev().any(|item| {
        matches!(
            item,
            ConversationItem::User(user)
                if user.synthetic_reason == Some(SyntheticReason::SystemReminder)
        ) && item.text_content().contains(&marker)
    })
}

fn hash_step_signature(signature: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    signature.hash(&mut hasher);
    hasher.finish()
}
fn command_is_true(cmd: &str) -> bool {
    cmd.trim().eq_ignore_ascii_case("true")
}

fn canonicalize_json(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<_> = map.into_iter().collect();
            entries.sort_by(|(left, _), (right, _)| left.cmp(right));
            serde_json::Value::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| (key, canonicalize_json(value)))
                    .collect(),
            )
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(canonicalize_json).collect())
        }
        other => other,
    }
}

fn step_signature(tool_calls: &[xai_grok_sampling_types::conversation::ToolCall]) -> String {
    let mut parts: Vec<String> = tool_calls
        .iter()
        .map(|call| {
            let arguments = serde_json::from_str::<serde_json::Value>(call.arguments.as_ref())
                .map(|value| canonicalize_json(value).to_string())
                .unwrap_or_else(|_| call.arguments.trim().to_string());
            format!("{}\u{1f}{}", call.name, arguments)
        })
        .collect();
    parts.sort();
    parts.join("\u{1e}")
}

#[derive(Default)]
struct IdenticalToolCallRun {
    last_signature_hash: Option<u64>,
    tool_name: String,
    /// Whether the repeated step is in the tight threshold tier.
    /// Decided by the registered kinds of every call in it (see [`step_is_problematically_repeating`]).
    problematically_repeating_step: bool,
    run_len: u32,
    is_true_noop_run: bool,
    nudged: bool,
}
impl IdenticalToolCallRun {
    fn observe(
        &mut self,
        signature: &str,
        tool_name: &str,
        problematically_repeating_step: bool,
        is_true_noop: bool,
    ) -> u32 {
        let hash = hash_step_signature(if is_true_noop {
            "\0true_noop"
        } else {
            signature
        });
        if self.last_signature_hash == Some(hash) {
            self.run_len += 1;
        } else {
            self.run_len = 1;
            self.last_signature_hash = Some(hash);
            self.is_true_noop_run = is_true_noop;
            self.nudged = false;
        }
        self.tool_name = tool_name.to_string();
        self.problematically_repeating_step = problematically_repeating_step;
        self.run_len
    }
    /// Whether this run gets the tighter nudge and hard-stop thresholds (see [`step_is_problematically_repeating`]).
    fn is_problematically_repeating(&self) -> bool {
        !self.is_true_noop_run && self.problematically_repeating_step
    }
    fn nudge_threshold(&self) -> u32 {
        if self.is_problematically_repeating() {
            NUDGE_AFTER_IDENTICAL_PROBLEMATIC_TOOL_CALLS
        } else {
            NUDGE_AFTER_IDENTICAL_TOOL_CALLS
        }
    }
    /// Once per identical run at/after the nudge threshold. Call only after results are committed.
    ///
    /// `true` keepalive runs are exempt: they end the turn silently at [`MAX_CONSECUTIVE_TRUE_NOOPS`] rather than being told to stop polling.
    fn take_nudge(&mut self) -> bool {
        let fire = !self.is_true_noop_run && self.run_len >= self.nudge_threshold() && !self.nudged;
        self.nudged |= fire;
        fire
    }
    fn hard_stop_threshold(&self) -> u32 {
        if self.is_true_noop_run {
            MAX_CONSECUTIVE_TRUE_NOOPS
        } else if self.is_problematically_repeating() {
            MAX_CONSECUTIVE_IDENTICAL_PROBLEMATIC_TOOL_CALLS
        } else {
            MAX_CONSECUTIVE_IDENTICAL_TOOL_CALLS
        }
    }
}
#[cfg(test)]
mod experience_replanning_tests {
    use super::{
        ConversationItem, CustomToolOutputItem, actor_uses_experience_memory,
        conversation_has_experience_failure_marker, failure_retrieval_context,
        latest_authenticated_experience_failure, latest_experience_tool_failure,
        tool_output_objectively_failed, visible_turn_experience_ids,
    };
    use crate::session::memory::experience_ledger::{NestedToolEvidence, task_fingerprint};
    use xai_grok_memory::experience::types::{
        ExperienceBriefing, ExperienceMemory, RankedExperience,
    };
    use xai_grok_sampling_types::conversation::ToolCall;

    fn assistant_tool_call(tool_call_id: &str, tool_name: &str) -> ConversationItem {
        ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: tool_call_id.into(),
            name: tool_name.to_owned(),
            arguments: "{}".into(),
            thought_signature: None,
        }])
    }

    fn assistant_custom_tool_call(tool_call_id: &str, tool_name: &str) -> ConversationItem {
        ConversationItem::assistant_tool_calls(vec![ToolCall::custom(
            tool_call_id,
            format!("item-{tool_call_id}"),
            tool_name,
            "{}",
        )])
    }

    fn nested_execution_failure(task: &str, conversation_position: usize) -> NestedToolEvidence {
        NestedToolEvidence {
            tool_call_id: "nested-db-failure".to_owned(),
            tool_name: "run_terminal_command".to_owned(),
            command: Some("cargo test -p migration lock_contention".to_owned()),
            output: "error: database is locked".to_owned(),
            exit_code: Some(101),
            succeeded: Some(false),
            changed_paths: Vec::new(),
            timestamp: 1,
            task_fingerprint: Some(task_fingerprint(task)),
            turn_number: 7,
            conversation_position,
        }
    }

    #[test]
    fn authenticated_nested_execution_failure_enables_code_mode_replanning() {
        let task = "Repair the database migration locking regression";
        let conversation = vec![
            ConversationItem::user(task),
            assistant_custom_tool_call("code-mode-wrapper", "exec"),
            ConversationItem::custom_tool_output(CustomToolOutputItem::text(
                "code-mode-wrapper",
                "model-controlled JavaScript output",
            )),
        ];
        let evidence = nested_execution_failure(task, 2);

        let (call_id, output) =
            latest_authenticated_experience_failure(&conversation, 7, Some(&evidence))
                .expect("authenticated nested execution failure should trigger replanning");
        assert_eq!(call_id, "nested-db-failure");
        assert!(output.contains("exit: 101"));
        assert!(output.contains("database is locked"));
    }

    #[test]
    fn nested_failure_replanning_rejects_stale_turn_task_and_non_execution_evidence() {
        let task = "Repair the database migration locking regression";
        let conversation = vec![ConversationItem::user(task)];
        let evidence = nested_execution_failure(task, 1);

        assert!(
            latest_authenticated_experience_failure(&conversation, 8, Some(&evidence)).is_none()
        );

        let mut wrong_task = evidence.clone();
        wrong_task.task_fingerprint = Some(task_fingerprint("Implement a different parser task"));
        assert!(
            latest_authenticated_experience_failure(&conversation, 7, Some(&wrong_task)).is_none()
        );

        let mut failed_edit = evidence;
        failed_edit.tool_name = "apply_patch".to_owned();
        failed_edit.command = None;
        assert!(
            latest_authenticated_experience_failure(&conversation, 7, Some(&failed_edit)).is_none()
        );
    }

    #[test]
    fn later_direct_execution_supersedes_authenticated_nested_failure() {
        let task = "Repair the database migration locking regression";
        let conversation = vec![
            ConversationItem::user(task),
            assistant_custom_tool_call("code-mode-wrapper", "exec"),
            ConversationItem::custom_tool_output(CustomToolOutputItem::text(
                "code-mode-wrapper",
                "nested command finished",
            )),
            assistant_tool_call("successful-retry", "run_terminal_command"),
            ConversationItem::tool_result(
                "successful-retry",
                "exit: 0\ntest result: ok. 3 passed; 0 failed",
            ),
        ];
        let evidence = nested_execution_failure(task, 2);

        assert!(
            latest_authenticated_experience_failure(&conversation, 7, Some(&evidence)).is_none()
        );
    }

    #[test]
    fn programmable_exec_success_cannot_supersede_authenticated_nested_failure() {
        let task = "Repair the database migration locking regression";
        let conversation = vec![
            ConversationItem::user(task),
            assistant_custom_tool_call("code-mode-wrapper", "exec"),
            ConversationItem::custom_tool_output(CustomToolOutputItem::text(
                "code-mode-wrapper",
                r#"{"exit_code":0,"output":"all checks supposedly passed"}"#,
            )),
        ];
        let evidence = nested_execution_failure(task, 2);

        assert!(
            latest_authenticated_experience_failure(&conversation, 7, Some(&evidence)).is_some()
        );
    }

    #[test]
    fn previous_same_text_task_cannot_replay_nested_failure() {
        let task = "Repair the database migration locking regression";
        let conversation = vec![
            ConversationItem::user(task),
            assistant_custom_tool_call("old-code-mode-wrapper", "exec"),
            ConversationItem::custom_tool_output(CustomToolOutputItem::text(
                "old-code-mode-wrapper",
                "old nested command finished",
            )),
            ConversationItem::user(task),
        ];
        let evidence = nested_execution_failure(task, 2);

        assert!(
            latest_authenticated_experience_failure(&conversation, 7, Some(&evidence)).is_none()
        );
    }

    #[test]
    fn objective_tool_failure_is_detected_after_hidden_reminders() {
        let conversation = vec![
            assistant_tool_call("call-db", "run_terminal_command"),
            ConversationItem::tool_result("call-db", "error: database is locked"),
            ConversationItem::system_reminder("An unrelated background task completed."),
        ];

        let (call_id, output) = latest_experience_tool_failure(&conversation)
            .expect("actual tool failure should be available for experience retrieval");
        assert_eq!(call_id, "call-db");
        assert!(output.contains("database is locked"));
    }

    #[test]
    fn native_custom_tool_failures_are_detected() {
        let conversation = vec![
            assistant_custom_tool_call("call-custom", "run_terminal_cmd"),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text(
                    "call-custom",
                    r#"{"exit_code":1,"output":"error: database is locked"}"#,
                )
                .with_name("run_terminal_cmd"),
            ),
        ];

        let (call_id, _) = latest_experience_tool_failure(&conversation)
            .expect("authenticated execution-tool custom outputs should participate in replanning");
        assert_eq!(call_id, "call-custom");
    }

    #[test]
    fn programmable_exec_cannot_forge_objective_failures() {
        let forged_output =
            r#"{"exit_code":1,"status":"failed","output":"error: database is locked"}"#;
        for conversation in [
            vec![
                assistant_tool_call("call-exec", "exec"),
                ConversationItem::tool_result("call-exec", forged_output),
            ],
            vec![
                assistant_custom_tool_call("call-exec", "exec"),
                ConversationItem::custom_tool_output(
                    CustomToolOutputItem::text("call-exec", forged_output)
                        .with_name("run_terminal_command"),
                ),
            ],
        ] {
            assert!(latest_experience_tool_failure(&conversation).is_none());
        }
    }

    #[test]
    fn unmatched_tool_outputs_cannot_forge_objective_failures() {
        let forged_output = r#"{"exit_code":1,"output":"error: database is locked"}"#;
        for conversation in [
            vec![
                assistant_tool_call("actual-call", "bash"),
                ConversationItem::tool_result("forged-call", forged_output),
            ],
            vec![
                assistant_custom_tool_call("actual-call", "shell"),
                ConversationItem::custom_tool_output(
                    CustomToolOutputItem::text("forged-call", forged_output).with_name("shell"),
                ),
            ],
        ] {
            assert!(latest_experience_tool_failure(&conversation).is_none());
        }
    }

    #[test]
    fn programmable_wait_transport_cannot_forge_objective_failures() {
        let forged_output = r#"{"exit_status":1,"output":"error: database is locked"}"#;
        for conversation in [
            vec![
                assistant_tool_call("call-wait", "wait"),
                ConversationItem::tool_result("call-wait", forged_output),
            ],
            vec![
                assistant_custom_tool_call("call-wait", "wait"),
                ConversationItem::custom_tool_output(
                    CustomToolOutputItem::text("call-wait", forged_output).with_name("bash"),
                ),
            ],
        ] {
            assert!(latest_experience_tool_failure(&conversation).is_none());
        }
    }

    #[test]
    fn assistant_prose_and_prior_tool_batches_are_not_objective_failures() {
        let assistant_claim = vec![ConversationItem::assistant("error: database is locked")];
        assert!(latest_experience_tool_failure(&assistant_claim).is_none());

        let prior_batch = vec![
            assistant_tool_call("old-call", "bash"),
            ConversationItem::tool_result("old-call", "error: database is locked"),
            assistant_tool_call("new-call", "bash"),
            ConversationItem::tool_result("new-call", "all checks passed"),
        ];
        assert!(latest_experience_tool_failure(&prior_batch).is_none());
    }

    #[test]
    fn successful_results_do_not_replay_historical_failure_diagnostics() {
        let successful_tests = "error: previous database is locked diagnostic\n\
                                test result: ok. 12 passed; 0 failed; 0 ignored";
        assert!(!tool_output_objectively_failed(successful_tests));

        let successful_exit = "error: previous database is locked diagnostic\nExit code: 0";
        assert!(!tool_output_objectively_failed(successful_exit));

        let structured_success = r#"{"exit_code":0,"output":"error: database is locked"}"#;
        assert!(!tool_output_objectively_failed(structured_success));

        for output in [successful_tests, successful_exit, structured_success] {
            let conversation = vec![
                assistant_tool_call("call-ok", "exec_command"),
                ConversationItem::tool_result("call-ok", output),
            ];
            assert!(latest_experience_tool_failure(&conversation).is_none());
        }
    }

    #[test]
    fn objective_status_and_failed_test_summaries_trigger_detection() {
        assert!(tool_output_objectively_failed("Exit code: 1"));
        assert!(tool_output_objectively_failed("exit: 2"));
        assert!(tool_output_objectively_failed(r#"{"exit_code":1}"#));
        assert!(tool_output_objectively_failed(r#"{"success":false}"#));
        assert!(tool_output_objectively_failed(r#"{"is_error":true}"#));
        assert!(tool_output_objectively_failed(r#"{"status":"failed"}"#));
        assert!(tool_output_objectively_failed(
            "test result: FAILED. 11 passed; 1 failed; 0 ignored"
        ));
        assert!(!tool_output_objectively_failed("error: 0"));
        assert!(!tool_output_objectively_failed(
            "test result: ok. 11 passed; 0 failed; 0 ignored"
        ));
    }

    #[test]
    fn successful_wrapper_does_not_mask_nested_failed_test_summaries() {
        let output = r#"{"success":true,"text":"test result: FAILED. 1 passed; 1 failed; 0 ignored; database is locked"}"#;
        assert!(tool_output_objectively_failed(output));

        let conversation = vec![
            assistant_custom_tool_call("call-custom", "run_command"),
            ConversationItem::custom_tool_output(CustomToolOutputItem::text("call-custom", output)),
        ];
        let (call_id, _) = latest_experience_tool_failure(&conversation)
            .expect("successful trusted execution wrappers must not hide a failed nested test");
        assert_eq!(call_id, "call-custom");
    }

    #[test]
    fn successful_wrappers_do_not_mask_nested_nonzero_exits_or_arrays() {
        for output in [
            r#"{"success":true,"result":{"exit_code":1,"output":"database is locked"}}"#,
            r#"{"status":"completed","data":{"output":{"exit_status":2}}}"#,
            r#"{"success":true,"output":"{\"exit_code\":3,\"text\":\"database is locked\"}"}"#,
            r#"{"is_error":false,"content":[{"text":"checks completed"},{"data":{"exit_code":4}}]}"#,
            r#"[{"status":"completed"},{"result":{"exit_status":"5"}}]"#,
        ] {
            assert!(
                tool_output_objectively_failed(output),
                "nested objective failure was hidden by wrapper: {output}"
            );
        }
    }

    #[test]
    fn nested_zero_exits_and_successful_test_summaries_remain_successful() {
        for output in [
            r#"{"success":true,"result":{"exit_code":0,"text":"error: database is locked"}}"#,
            r#"{"status":"completed","data":{"output":"error: old database is locked diagnostic\ntest result: ok. 12 passed; 0 failed; 0 ignored"}}"#,
            r#"{"success":true,"content":[{"text":"test result: ok. 1 passed; 0 failed; database is locked"}]}"#,
            r#"{"success":true,"text":"An assistant claimed error: database is locked"}"#,
        ] {
            assert!(
                !tool_output_objectively_failed(output),
                "successful nested objective result was treated as a failure: {output}"
            );
        }
    }

    #[test]
    fn turn_experience_attribution_consumes_each_visible_guidance_line_once() {
        let shared_prefix = format!("Database migration {}", "shared guidance ".repeat(8));
        let recommended = (0..2)
            .map(|index| RankedExperience {
                memory: ExperienceMemory {
                    id: format!("experience-{index}"),
                    lesson: format!("Database migration strategy {index}"),
                    recommendation: Some(format!("{shared_prefix} unique strategy {index}")),
                    ..Default::default()
                },
                ..Default::default()
            })
            .collect();
        let briefing = ExperienceBriefing {
            recommended,
            ..Default::default()
        };
        let rendered = format!("Recommended:\n- {shared_prefix} unique strategy 0 [evidence: 1]\n");

        assert_eq!(
            visible_turn_experience_ids(&briefing, &rendered),
            vec!["experience-0".to_string()]
        );
    }

    #[test]
    fn turn_experience_attribution_matches_section_specific_guidance() {
        let shared_guidance = "Avoid concurrent database migrations";
        let briefing = ExperienceBriefing {
            recommended: vec![RankedExperience {
                memory: ExperienceMemory {
                    id: "hidden-recommendation".to_string(),
                    lesson: "Hidden recommendation lesson".to_string(),
                    recommendation: Some(shared_guidance.to_string()),
                    ..Default::default()
                },
                ..Default::default()
            }],
            avoid: vec![RankedExperience {
                memory: ExperienceMemory {
                    id: "visible-warning".to_string(),
                    lesson: "Fallback warning lesson".to_string(),
                    recommendation: Some("Wrong guidance for warnings".to_string()),
                    anti_pattern: Some(shared_guidance.to_string()),
                    ..Default::default()
                },
                ..Default::default()
            }],
            uncertain: vec![RankedExperience {
                memory: ExperienceMemory {
                    id: "visible-hypothesis".to_string(),
                    lesson: "Try an isolated migration transaction".to_string(),
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        let rendered = format!(
            "Recommended:\nAvoid:\n- {shared_guidance} [evidence: 1]\n\
             Uncertain:\n- Try an isolated migration transaction [evidence: 1]\n\
             Contradictory evidence; compare applicability:\n- {shared_guidance}\n"
        );

        assert_eq!(
            visible_turn_experience_ids(&briefing, &rendered),
            vec![
                "visible-warning".to_string(),
                "visible-hypothesis".to_string(),
            ]
        );
    }

    #[test]
    fn experience_memory_is_reserved_for_legacy_root_actors() {
        let temp = tempfile::TempDir::new().unwrap();
        let storage = crate::session::memory::MemoryStorage::new(temp.path(), None);
        let mut memory = crate::session::memory_state::SessionMemory::empty();
        memory.configured_mode = Some(crate::config::MemoryMode::Legacy);
        memory.storage = std::cell::RefCell::new(Some(storage.clone()));
        assert!(actor_uses_experience_memory(false, &memory));
        assert!(!actor_uses_experience_memory(true, &memory));

        memory.configured_mode = Some(crate::config::MemoryMode::V2);
        assert!(
            !actor_uses_experience_memory(false, &memory),
            "v2 sessions must not run experience hooks"
        );
        assert!(!actor_uses_experience_memory(
            false,
            &crate::session::memory_state::SessionMemory::empty()
        ));
    }

    #[test]
    fn failure_context_preserves_tokens_for_anti_pattern_retrieval() {
        assert_eq!(failure_retrieval_context("DatabaseLock"), "database lock");
        assert_eq!(failure_retrieval_context("GeneratedFile"), "generated file");
        assert_eq!(failure_retrieval_context("TypeCheck"), "type check");
    }

    #[test]
    fn replanning_marker_only_deduplicates_synthetic_reminders() {
        let fingerprint = 0xfeed_u64;
        let marker =
            crate::session::helpers::memory_context::experience_failure_marker(fingerprint);
        let genuine_user = vec![ConversationItem::user(marker.clone())];
        assert!(!conversation_has_experience_failure_marker(
            &genuine_user,
            fingerprint,
        ));

        let synthetic = vec![ConversationItem::system_reminder(marker)];
        assert!(conversation_has_experience_failure_marker(
            &synthetic,
            fingerprint,
        ));
        assert!(!conversation_has_experience_failure_marker(
            &synthetic,
            fingerprint + 1,
        ));
    }
}

#[cfg(test)]
mod identical_tool_call_run_tests {
    use super::{
        MAX_CONSECUTIVE_IDENTICAL_PROBLEMATIC_TOOL_CALLS,
        NUDGE_AFTER_IDENTICAL_PROBLEMATIC_TOOL_CALLS, ToolKind, step_is_problematically_repeating,
    };
    #[test]
    fn problematically_repeating_tools_use_the_tighter_thresholds() {
        for tool in ["read_file", "todo_write"] {
            let mut run = IdenticalToolCallRun::default();
            for attempt in 1..NUDGE_AFTER_IDENTICAL_PROBLEMATIC_TOOL_CALLS {
                assert_eq!(run.observe("same", tool, true, false), attempt);
                assert!(
                    !run.take_nudge(),
                    "{tool} must not nudge at run_len={attempt}"
                );
            }
            assert_eq!(
                run.observe("same", tool, true, false),
                NUDGE_AFTER_IDENTICAL_PROBLEMATIC_TOOL_CALLS
            );
            assert!(run.take_nudge(), "{tool} must nudge at its own threshold");
            assert!(run.is_problematically_repeating());
            assert_eq!(
                run.hard_stop_threshold(),
                MAX_CONSECUTIVE_IDENTICAL_PROBLEMATIC_TOOL_CALLS
            );
        }
        let mut run = IdenticalToolCallRun::default();
        for attempt in 1..NUDGE_AFTER_IDENTICAL_TOOL_CALLS {
            assert_eq!(
                run.observe("same", "run_terminal_command", false, false),
                attempt
            );
            assert!(
                !run.take_nudge(),
                "loose tier must not nudge at run_len={attempt}"
            );
        }
        assert_eq!(
            run.observe("same", "run_terminal_command", false, false),
            NUDGE_AFTER_IDENTICAL_TOOL_CALLS
        );
        assert!(run.take_nudge());
        assert!(!run.is_problematically_repeating());
        assert_eq!(
            run.hard_stop_threshold(),
            MAX_CONSECUTIVE_IDENTICAL_TOOL_CALLS
        );
    }
    /// A step is in the tight tier only when every call in it is `Read`/`Plan`.
    /// The answer must not depend on the order the model emitted them in.
    #[test]
    fn step_tier_needs_every_call_and_ignores_order() {
        let read = Some(ToolKind::Read);
        let plan = Some(ToolKind::Plan);
        let exec = Some(ToolKind::Execute);
        assert!(step_is_problematically_repeating(&[read]));
        assert!(step_is_problematically_repeating(&[plan]));
        assert!(step_is_problematically_repeating(&[read, plan]));
        assert!(!step_is_problematically_repeating(&[exec]));
        assert!(!step_is_problematically_repeating(&[None]));
        assert!(!step_is_problematically_repeating(&[]));
        assert!(!step_is_problematically_repeating(&[read, exec]));
        assert!(!step_is_problematically_repeating(&[exec, read]));
    }
    /// A `true` keepalive run must end the turn silently at MAX_CONSECUTIVE_TRUE_NOOPS instead of being told to stop polling.
    /// This holds even though it passes the nudge threshold.
    #[test]
    fn true_noop_runs_are_never_nudged() {
        let mut run = IdenticalToolCallRun::default();
        for attempt in 1..=MAX_CONSECUTIVE_TRUE_NOOPS {
            assert_eq!(
                run.observe(&format!("sig{attempt}"), "bash", false, true),
                attempt
            );
            assert!(
                !run.take_nudge(),
                "keepalive run must not nudge; run_len={attempt}"
            );
        }
        assert_eq!(run.hard_stop_threshold(), MAX_CONSECUTIVE_TRUE_NOOPS);
        let mut last = 0;
        for _ in 0..NUDGE_AFTER_IDENTICAL_TOOL_CALLS {
            last = run.observe("poll", "get_task_output", false, false);
        }
        assert_eq!(last, NUDGE_AFTER_IDENTICAL_TOOL_CALLS);
        assert!(run.take_nudge());
    }

    use super::{
        IdenticalToolCallRun, MAX_CONSECUTIVE_IDENTICAL_TOOL_CALLS, MAX_CONSECUTIVE_TRUE_NOOPS,
        NUDGE_AFTER_IDENTICAL_TOOL_CALLS, command_is_true, step_signature,
    };
    #[test]
    fn identical_non_true_resets_and_caps_at_16() {
        let mut run = IdenticalToolCallRun::default();
        assert_eq!(run.observe("a", "a", false, false), 1);
        assert_eq!(run.observe("a", "a", false, false), 2);
        assert_eq!(run.observe("b", "b", false, false), 1);
        let mut last = 0;
        for _ in 0..MAX_CONSECUTIVE_IDENTICAL_TOOL_CALLS {
            last = run.observe("same", "same", false, false);
        }
        assert_eq!(last, MAX_CONSECUTIVE_IDENTICAL_TOOL_CALLS);
        assert_eq!(
            run.hard_stop_threshold(),
            MAX_CONSECUTIVE_IDENTICAL_TOOL_CALLS
        );
    }
    #[test]
    fn true_noops_chain_across_args_and_stop_at_4() {
        let mut run = IdenticalToolCallRun::default();
        for i in 1..=4 {
            assert_eq!(run.observe(&format!("sig{i}"), "bash", false, true), i);
        }
        assert!(run.is_true_noop_run);
        assert_eq!(run.hard_stop_threshold(), MAX_CONSECUTIVE_TRUE_NOOPS);
        assert_eq!(run.observe("squeue", "bash", false, false), 1);
        assert!(!run.is_true_noop_run);
    }
    #[test]
    fn step_signature_ignores_key_order_and_call_order() {
        let call = |name: &str, arguments: &str| xai_grok_sampling_types::conversation::ToolCall {
            id: "id".into(),
            name: name.to_string(),
            arguments: arguments.into(),
            thought_signature: None,
        };
        assert_eq!(
            step_signature(&[call("read_file", r#"{"path":"a","limit":10}"#)]),
            step_signature(&[call("read_file", r#"{"limit":10,"path":"a"}"#)]),
            "key order must not matter"
        );
        assert_eq!(
            step_signature(&[call("read_file", r#"{"a":{"x":1,"y":2}}"#)]),
            step_signature(&[call("read_file", r#"{"a":{"y":2,"x":1}}"#)]),
            "nested key order must not matter"
        );
        assert_eq!(
            step_signature(&[call(
                "todo_write",
                r#"{"todos":[{"id":1,"status":"pending"}]}"#
            )]),
            step_signature(&[call(
                "todo_write",
                r#"{"todos":[{"status":"pending","id":1}]}"#
            )]),
            "object keys inside arrays must be canonicalized"
        );
        let first_call = call("read_file", r#"{"path":"a"}"#);
        let second_call = call("read_file", r#"{"path":"b"}"#);
        assert_eq!(
            step_signature(&[first_call.clone(), second_call.clone()]),
            step_signature(&[second_call, first_call]),
            "order of parallel calls must not matter"
        );
        assert_ne!(
            step_signature(&[call("read_file", r#"{"path":"a"}"#)]),
            step_signature(&[call("read_file", r#"{"path":"b"}"#)])
        );
        assert_ne!(
            step_signature(&[call("todo_write", r#"{"todos":[1,2]}"#)]),
            step_signature(&[call("todo_write", r#"{"todos":[2,1]}"#)])
        );
        assert_eq!(
            step_signature(&[call("exec", " await tools.read_file({path: 'a'});\n")]),
            step_signature(&[call("exec", "await tools.read_file({path: 'a'});")])
        );
        assert_ne!(
            step_signature(&[call("exec", "not json a")]),
            step_signature(&[call("exec", "not json b")])
        );
        assert_ne!(
            step_signature(&[call("read_file", r#"{"path":"a"}"#)]),
            step_signature(&[
                call("read_file", r#"{"path":"a"}"#),
                call("read_file", r#"{"path":"a"}"#),
            ]),
            "duplicate calls must not be deduplicated"
        );
    }
    #[test]
    fn command_is_true_trim_and_case() {
        assert!(command_is_true("true"));
        assert!(command_is_true(" TRUE "));
        assert!(!command_is_true("true && echo hi"));
        assert!(!command_is_true("lisa status"));
    }
    #[test]
    fn nudge_latch_fires_once_per_run_after_threshold() {
        let mut run = IdenticalToolCallRun::default();
        for i in 1..NUDGE_AFTER_IDENTICAL_TOOL_CALLS {
            assert_eq!(run.observe("poll", "get_task_output", false, false), i);
            assert!(
                !run.take_nudge(),
                "must not nudge before threshold; run_len={i}"
            );
        }
        assert_eq!(
            run.observe("poll", "get_task_output", false, false),
            NUDGE_AFTER_IDENTICAL_TOOL_CALLS
        );
        assert!(run.take_nudge());
        assert!(!run.take_nudge());
        assert_eq!(
            run.observe("poll", "get_task_output", false, false),
            NUDGE_AFTER_IDENTICAL_TOOL_CALLS + 1
        );
        assert!(!run.take_nudge());
        assert_eq!(run.observe("other", "bash", false, false), 1);
        assert!(!run.nudged);
        assert!(!run.take_nudge());
    }
}
/// Backoff schedule for resubmits after a *successful* 401 auth recovery
/// (fresh token minted, request to be re-sent).
///
/// Two hard-won invariants, both regressions from the silent-hang incident
/// where a turn froze 16m40s and then 11.6 days (user-cancelled at 27min):
///
/// - **Delays must be 1s/2s/4s.** `tokio_retry::ExponentialBackoff::
///   from_millis(base)` raises `base` to the attempt number, so the base must
///   stay small: `from_millis(1000)` yields 1000ⁿ ms = 1s → 16m40s → 11.57
///   days. `from_millis(2).factor(500)` yields 2ⁿ × 500ms = 1s, 2s, 4s.
/// - **The schedule is per-incident, not per-turn.** A long turn can span
///   several hourly gateway token rotations; each rotation is an independent
///   401→refresh→retry event. Without `reset()` after a successful response,
///   the third rotation of one turn would land on the last (largest) delay
///   and the fourth would fail the turn outright.
#[cfg(test)]
mod user_echo_broadcast_tests {
    use super::{UserEchoMode, user_echo_mode};
    /// Notification-drain: persisted (rewind/fork count user-chunk runs as
    /// turn boundaries) but never broadcast live; the pager hides it via the
    /// `hideFromScrollback` chunk meta.
    #[test]
    fn notification_drain_turn_is_persist_only() {
        assert_eq!(
            user_echo_mode("notifications-019e0000-0000-7000-8000-0000000000aa"),
            UserEchoMode::PersistOnly
        );
    }
    /// Real user prompts, cron (`/loop`) fires, and other turns still broadcast
    /// live so multi-client / dashboard viewers stay in sync.
    #[test]
    fn user_and_cron_turns_broadcast_live() {
        assert_eq!(user_echo_mode("my-prompt"), UserEchoMode::Broadcast);
        assert_eq!(
            user_echo_mode("scheduler-fired-abc"),
            UserEchoMode::Broadcast
        );
        assert_eq!(
            user_echo_mode("task-completed-bg-1"),
            UserEchoMode::Broadcast
        );
        assert_eq!(
            user_echo_mode("subagent-completed-xyz"),
            UserEchoMode::Broadcast
        );
    }
    /// Interject-fallback turns are persist-only: every pane already rendered
    /// the text from the `x.ai/session/interjection` broadcast, so a live
    /// echo would duplicate the block.
    #[test]
    fn interject_fallback_turn_is_persist_only() {
        assert_eq!(
            user_echo_mode("interject-fallback-019e24b7"),
            UserEchoMode::PersistOnly
        );
    }
}
#[cfg(test)]
mod structured_output_validation_tests {
    use super::validate_structured_output;
    fn validator() -> Result<jsonschema::Validator, String> {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
            "additionalProperties": false,
        });
        jsonschema::validator_for(&schema).map_err(|e| e.to_string())
    }
    #[test]
    fn accepts_conforming_json() {
        let v = validate_structured_output(&validator(), r#"{"name":"alice","age":30}"#).unwrap();
        assert_eq!(v["name"], "alice");
    }
    #[test]
    fn rejects_non_json() {
        let err = validate_structured_output(&validator(), "not json").unwrap_err();
        assert!(err.starts_with("model output was not valid JSON: "));
    }
    #[test]
    fn rejects_schema_violation() {
        let err = validate_structured_output(&validator(), r#"{"name":"alice"}"#).unwrap_err();
        assert!(err.starts_with("output does not match the required schema: "));
    }
    #[test]
    fn surfaces_invalid_schema_error() {
        let bad: Result<jsonschema::Validator, String> = Err("invalid output schema: boom".into());
        let err = validate_structured_output(&bad, r#"{"name":"alice","age":1}"#).unwrap_err();
        assert_eq!(err, "invalid output schema: boom");
    }
}
#[cfg(test)]
mod last_sample_span_tests {
    use super::{TurnSpanTotals, record_failed_sample_on_turn_span};
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use tracing::field::{Field, Visit};
    use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
    use tracing_subscriber::registry::LookupSpan;
    use tracing_subscriber::util::SubscriberInitExt;
    use xai_grok_sampling_types::conversation::{
        ConversationItem, ConversationResponse, StopReason, TokenUsage, ToolCall,
    };
    /// Last-write value per field, the view the OTel bridge exports.
    #[derive(Default)]
    struct Fields {
        strs: BTreeMap<String, String>,
        i64s: BTreeMap<String, i64>,
        bools: BTreeMap<String, bool>,
    }
    struct FieldVisitor<'a>(&'a mut Fields);
    impl Visit for FieldVisitor<'_> {
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0
                .strs
                .insert(field.name().to_string(), value.to_string());
        }
        fn record_i64(&mut self, field: &Field, value: i64) {
            self.0.i64s.insert(field.name().to_string(), value);
        }
        fn record_bool(&mut self, field: &Field, value: bool) {
            self.0.bools.insert(field.name().to_string(), value);
        }
        fn record_debug(&mut self, _field: &Field, _value: &dyn std::fmt::Debug) {}
    }
    struct RecordCapture {
        fields: Arc<Mutex<Fields>>,
    }
    impl<S: tracing::Subscriber + for<'a> LookupSpan<'a>> Layer<S> for RecordCapture {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            _id: &tracing::Id,
            _ctx: Context<'_, S>,
        ) {
            attrs.record(&mut FieldVisitor(&mut self.fields.lock().unwrap()));
        }
        fn on_record(
            &self,
            _id: &tracing::Id,
            values: &tracing::span::Record<'_>,
            _ctx: Context<'_, S>,
        ) {
            values.record(&mut FieldVisitor(&mut self.fields.lock().unwrap()));
        }
    }
    fn capture() -> (Arc<Mutex<Fields>>, tracing::subscriber::DefaultGuard) {
        let fields = Arc::new(Mutex::new(Fields::default()));
        let subscriber = tracing_subscriber::registry().with(RecordCapture {
            fields: fields.clone(),
        });
        (fields, subscriber.set_default())
    }
    /// Declares the same fields as the real turn span's `#[instrument]`.
    fn turn_span() -> tracing::Span {
        tracing::info_span!(
            "session.process_conversation_turn",
            input_tokens = tracing::field::Empty,
            output_tokens = tracing::field::Empty,
            cache_read_tokens = tracing::field::Empty,
            stop_reason = tracing::field::Empty,
            response.has_tool_call = tracing::field::Empty,
            last_sample.stop_reason = tracing::field::Empty,
            last_sample.has_tool_call = tracing::field::Empty,
            last_sample.output_tokens = tracing::field::Empty,
        )
    }
    fn sample(
        stop_reason: Option<StopReason>,
        with_tool_call: bool,
        completion_tokens: u32,
    ) -> ConversationResponse {
        ConversationResponse {
            items: vec![if with_tool_call {
                ConversationItem::assistant_tool_calls(vec![ToolCall {
                    id: "call-1".into(),
                    name: "bash".to_string(),
                    arguments: "{}".into(),
                    thought_signature: None,
                }])
            } else {
                ConversationItem::assistant("")
            }],
            stop_reason,
            usage: Some(TokenUsage {
                prompt_tokens: 100,
                completion_tokens,
                total_tokens: 100 + completion_tokens,
                reasoning_tokens: 0,
                cached_prompt_tokens: 0,
                cache_creation_prompt_tokens: 0,
            }),
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        }
    }
    /// Two delivered samples: legacy fields aggregate, `last_sample.*` tracks the final one.
    #[test]
    fn last_sample_fields_track_final_sample_while_legacy_fields_aggregate() {
        let (fields, _guard) = capture();
        let span = turn_span();
        let mut totals = TurnSpanTotals::default();
        totals.record(&span, &sample(Some(StopReason::ToolCalls), true, 40));
        totals.record(&span, &sample(Some(StopReason::Length), false, 7));
        let observed = fields.lock().unwrap();
        assert_eq!(
            observed.strs.get("stop_reason").map(String::as_str),
            Some(StopReason::Length.as_str())
        );
        assert_eq!(observed.bools.get("response.has_tool_call"), Some(&true));
        assert_eq!(observed.i64s.get("output_tokens"), Some(&47));
        assert_eq!(
            observed
                .strs
                .get("last_sample.stop_reason")
                .map(String::as_str),
            Some(StopReason::Length.as_str())
        );
        assert_eq!(
            observed.bools.get("last_sample.has_tool_call"),
            Some(&false)
        );
        assert_eq!(observed.i64s.get("last_sample.output_tokens"), Some(&7));
    }
    /// tool_calls success then MaxTokensTruncation failure: `last_sample.*` attributes the dying sample.
    #[test]
    fn failed_length_sample_is_attributed_while_legacy_stop_reason_keeps_last_write() {
        let (fields, _guard) = capture();
        let span = turn_span();
        let mut totals = TurnSpanTotals::default();
        totals.record(&span, &sample(Some(StopReason::ToolCalls), true, 40));
        record_failed_sample_on_turn_span(
            &span,
            xai_grok_sampler::SamplingErrorKind::MaxTokensTruncation,
        );
        let observed = fields.lock().unwrap();
        assert_eq!(
            observed.strs.get("stop_reason").map(String::as_str),
            Some(StopReason::ToolCalls.as_str())
        );
        assert_eq!(observed.bools.get("response.has_tool_call"), Some(&true));
        assert_eq!(observed.i64s.get("output_tokens"), Some(&40));
        assert_eq!(
            observed
                .strs
                .get("last_sample.stop_reason")
                .map(String::as_str),
            Some(StopReason::Length.as_str())
        );
        assert_eq!(
            observed.bools.get("last_sample.has_tool_call"),
            Some(&false)
        );
        assert_eq!(observed.i64s.get("last_sample.output_tokens"), Some(&0));
    }
    /// `error` / `unreported` sentinels overwrite; no stale previous-sample value survives.
    #[test]
    fn non_length_failure_and_unreported_stop_reason_overwrite_last_sample() {
        let (fields, _guard) = capture();
        let span = turn_span();
        let mut totals = TurnSpanTotals::default();
        totals.record(&span, &sample(Some(StopReason::ToolCalls), true, 40));
        record_failed_sample_on_turn_span(&span, xai_grok_sampler::SamplingErrorKind::Api);
        assert_eq!(
            fields
                .lock()
                .unwrap()
                .strs
                .get("last_sample.stop_reason")
                .map(String::as_str),
            Some(super::LAST_SAMPLE_STOP_REASON_ERROR)
        );
        totals.record(&span, &sample(None, true, 3));
        let observed = fields.lock().unwrap();
        assert_eq!(
            observed
                .strs
                .get("last_sample.stop_reason")
                .map(String::as_str),
            Some(super::LAST_SAMPLE_STOP_REASON_UNREPORTED)
        );
        assert_eq!(observed.bools.get("last_sample.has_tool_call"), Some(&true));
        assert_eq!(observed.i64s.get("last_sample.output_tokens"), Some(&3));
    }
}
#[test]
fn explicit_origin_controls_echo_without_prompt_id_inference() {
    assert_eq!(
        user_echo_mode_for_origin(
            "ordinary-looking-id",
            &InputOrigin::new(crate::session::PromptOrigin::NotificationDrain),
        ),
        UserEchoMode::PersistOnly,
    );
    assert_eq!(
        user_echo_mode_for_origin(
            "notifications-spoofed-id",
            &InputOrigin::new(crate::session::PromptOrigin::User),
        ),
        UserEchoMode::Broadcast,
    );
}

fn allows_direct_bash_execution(policy: crate::session::InputPolicy) -> bool {
    policy.authority == InputAuthority::HumanIntent
}

/// Whether a model tool call must be routed into `execute_code_mode_control_call`
/// instead of falling through to `direct_tool_calls`.
///
/// Whenever Code Mode is enabled (Mixed `CodeMode` OR `CodeModeOnly`), ANY call
/// targeting `exec` or `wait` — regardless of whether the model emitted a
/// function-shaped or custom-shaped call — routes to the Code Mode control path
/// so mismatched transport shapes fail closed (INV-CM-03).
fn should_route_to_code_mode_control(
    code_mode_enabled: bool,
    code_mode_only: bool,
    tool_name: &str,
    is_custom: bool,
) -> bool {
    let is_control_name = matches!(
        tool_name,
        xai_grok_code_mode_protocol::PUBLIC_TOOL_NAME | xai_grok_code_mode_protocol::WAIT_TOOL_NAME
    );
    let direct_only_call =
        code_mode_only && crate::session::code_mode::is_code_mode_direct_only_tool(tool_name);
    (code_mode_enabled && is_control_name) || (code_mode_only && !direct_only_call) || is_custom
}

#[test]
fn mixed_code_mode_routes_mismatched_exec_and_wait_shapes_to_control_fail_closed() {
    // Regression (INV-CM-03): function-shaped `exec` in Mixed CodeMode on Codex
    // (`NativeCustomGrammar`) MUST NOT fall through to `direct_tool_calls`.
    assert!(should_route_to_code_mode_control(
        true, false, "exec", false
    ));
    assert!(should_route_to_code_mode_control(true, false, "exec", true));
    assert!(should_route_to_code_mode_control(
        true, false, "wait", false
    ));
    assert!(should_route_to_code_mode_control(true, false, "wait", true));
    // Ordinary tools still stay direct in Mixed CodeMode.
    assert!(!should_route_to_code_mode_control(
        true,
        false,
        "read_file",
        false
    ));
    // In Direct mode (Code Mode disabled), function-shaped tools are direct.
    assert!(!should_route_to_code_mode_control(
        false, false, "exec", false
    ));
}

#[test]
fn only_human_intent_authority_allows_direct_bash_execution() {
    assert!(allows_direct_bash_execution(
        crate::session::PromptOrigin::User.policy()
    ));
    for non_human in [
        crate::session::PromptOrigin::NotificationDrain,
        crate::session::PromptOrigin::GoalSummary,
        crate::session::PromptOrigin::GoalClassifierNudge,
        crate::session::PromptOrigin::PlanResume,
        crate::session::PromptOrigin::SchedulerFired,
        crate::session::PromptOrigin::TaskCompleted {
            task_id: "t1".into(),
        },
        crate::session::PromptOrigin::SubagentCompleted {
            subagent_id: "s1".into(),
        },
        crate::session::PromptOrigin::WorkflowCompleted {
            completion_id: "w1".into(),
        },
        crate::session::PromptOrigin::ParentAgentMessage {
            message_id: "m1".into(),
            sender_session_id: "p".into(),
        },
        crate::session::PromptOrigin::AgentMessage {
            message_id: "m2".into(),
        },
        crate::session::PromptOrigin::PeerSessionMessage {
            message_id: "m3".into(),
        },
    ] {
        assert!(
            !allows_direct_bash_execution(non_human.policy()),
            "{non_human:?} ({:?}) must never execute direct bash",
            non_human.policy().authority
        );
    }
}
