//! Layer-2 stream transform for the OpenAI Responses API.
//!
//! Consumes a raw `rs::ResponseStreamEvent` stream and produces
//! [`SamplingEvent`]s. Pure: no I/O, no shell coupling.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::stream::{BoxStream, Stream};

use xai_grok_sampling_types::{
    ApiBackend, AssistantMessagePhase, BackendToolCallItem, BackendToolKind, ConversationItem,
    ConversationResponse, ModelProvider, ProviderTurnMetaItem, ResponseModelMetadata,
    SamplingError, StopReason, TokenUsage, encode_reasoning_origin_id, messages as messages_types,
    rs,
};

use crate::doom_loop_recovery::FailedResponseCapture;
use crate::events::{SamplingChannel, SamplingErrorInfo, SamplingEvent};
use crate::metrics::InferenceLatencyStats;
use crate::stream::display_citations::{DisplayCitationFilter, strip_display_citations_in_items};
use crate::types::RequestId;

/// Identity of the reasoning unit last emitted on the Reasoning display
/// channel: a summary part or a raw-text content block, keyed by
/// `(output_index, item_id, summary/content index)`. Used to place a
/// markdown paragraph break exactly when the stream switches units.
#[derive(Clone, PartialEq, Eq)]
enum ReasoningUnitKey {
    Summary(u32, String, u32),
    RawText(u32, String, u32),
}

/// Wire values of `incomplete_details.reason` on an `Incomplete` response.
/// The xAI server emits the three `max_*` values; `content_filter` is OpenAI vocabulary, kept for spec compatibility.
const INCOMPLETE_REASON_CONTENT_FILTER: &str = "content_filter";
const INCOMPLETE_REASON_MAX_OUTPUT_TOKENS: &str = "max_output_tokens";
/// The model's context window was exhausted mid-generation (xAI extension).
const INCOMPLETE_REASON_MAX_PROMPT_TOKENS: &str = "max_prompt_tokens";
/// A server-side time limit cut generation short (xAI extension).
const INCOMPLETE_REASON_MAX_TIME_LIMIT: &str = "max_time_limit";

/// Returns whether a Responses API event reflects real model progress rather than a liveness-only heartbeat or status transition.
pub(crate) fn responses_event_has_meaningful_content(event: &rs::ResponseStreamEvent) -> bool {
    use rs::ResponseStreamEvent;

    match event {
        ResponseStreamEvent::ResponseCreated(_)
        | ResponseStreamEvent::ResponseInProgress(_)
        | ResponseStreamEvent::ResponseQueued(_) => false,
        ResponseStreamEvent::ResponseOutputTextDelta(event) => !event.delta.is_empty(),
        ResponseStreamEvent::ResponseOutputTextDone(event) => !event.text.is_empty(),
        ResponseStreamEvent::ResponseRefusalDelta(event) => !event.delta.is_empty(),
        ResponseStreamEvent::ResponseRefusalDone(event) => !event.refusal.is_empty(),
        ResponseStreamEvent::ResponseFunctionCallArgumentsDelta(event) => !event.delta.is_empty(),
        ResponseStreamEvent::ResponseFunctionCallArgumentsDone(event) => {
            !event.arguments.is_empty() || event.name.as_ref().is_some_and(|name| !name.is_empty())
        }
        ResponseStreamEvent::ResponseReasoningSummaryTextDelta(event) => !event.delta.is_empty(),
        ResponseStreamEvent::ResponseReasoningSummaryTextDone(event) => !event.text.is_empty(),
        ResponseStreamEvent::ResponseReasoningTextDelta(event) => !event.delta.is_empty(),
        ResponseStreamEvent::ResponseReasoningTextDone(event) => !event.text.is_empty(),
        ResponseStreamEvent::ResponseMCPCallArgumentsDelta(event) => !event.delta.is_empty(),
        ResponseStreamEvent::ResponseMCPCallArgumentsDone(event) => !event.arguments.is_empty(),
        ResponseStreamEvent::ResponseCodeInterpreterCallCodeDelta(event) => !event.delta.is_empty(),
        ResponseStreamEvent::ResponseCodeInterpreterCallCodeDone(event) => !event.code.is_empty(),
        ResponseStreamEvent::ResponseCustomToolCallInputDelta(event) => !event.delta.is_empty(),
        ResponseStreamEvent::ResponseCustomToolCallInputDone(event) => !event.input.is_empty(),
        ResponseStreamEvent::ResponseFailed(event) => {
            !event.response.output.is_empty()
                || event
                    .response
                    .usage
                    .as_ref()
                    .is_some_and(|usage| usage.output_tokens > 0)
        }
        ResponseStreamEvent::ResponseCompleted(_)
        | ResponseStreamEvent::ResponseIncomplete(_)
        | ResponseStreamEvent::ResponseOutputItemAdded(_)
        | ResponseStreamEvent::ResponseOutputItemDone(_)
        | ResponseStreamEvent::ResponseContentPartAdded(_)
        | ResponseStreamEvent::ResponseContentPartDone(_)
        | ResponseStreamEvent::ResponseFileSearchCallInProgress(_)
        | ResponseStreamEvent::ResponseFileSearchCallSearching(_)
        | ResponseStreamEvent::ResponseFileSearchCallCompleted(_)
        | ResponseStreamEvent::ResponseWebSearchCallInProgress(_)
        | ResponseStreamEvent::ResponseWebSearchCallSearching(_)
        | ResponseStreamEvent::ResponseWebSearchCallCompleted(_)
        | ResponseStreamEvent::ResponseReasoningSummaryPartAdded(_)
        | ResponseStreamEvent::ResponseReasoningSummaryPartDone(_)
        | ResponseStreamEvent::ResponseImageGenerationCallCompleted(_)
        | ResponseStreamEvent::ResponseImageGenerationCallGenerating(_)
        | ResponseStreamEvent::ResponseImageGenerationCallInProgress(_)
        | ResponseStreamEvent::ResponseImageGenerationCallPartialImage(_)
        | ResponseStreamEvent::ResponseMCPCallCompleted(_)
        | ResponseStreamEvent::ResponseMCPCallFailed(_)
        | ResponseStreamEvent::ResponseMCPCallInProgress(_)
        | ResponseStreamEvent::ResponseMCPListToolsCompleted(_)
        | ResponseStreamEvent::ResponseMCPListToolsFailed(_)
        | ResponseStreamEvent::ResponseMCPListToolsInProgress(_)
        | ResponseStreamEvent::ResponseCodeInterpreterCallInProgress(_)
        | ResponseStreamEvent::ResponseCodeInterpreterCallInterpreting(_)
        | ResponseStreamEvent::ResponseCodeInterpreterCallCompleted(_)
        | ResponseStreamEvent::ResponseOutputTextAnnotationAdded(_)
        | ResponseStreamEvent::ResponseError(_) => true,
    }
}

pub(crate) fn responses_event_may_have_output(event: &rs::ResponseStreamEvent) -> bool {
    !matches!(event, rs::ResponseStreamEvent::ResponseError(_))
        && responses_event_has_meaningful_content(event)
}

fn missing_tool_input_suffix(streamed: &mut String, complete: &str) -> Option<String> {
    let suffix = complete.strip_prefix(streamed.as_str())?;
    if suffix.is_empty() {
        return None;
    }
    let suffix = suffix.to_owned();
    streamed.push_str(&suffix);
    Some(suffix)
}

/// Transform a raw Responses API event stream into a stream of
/// [`SamplingEvent`]s.
///
/// This is the single observation point: it runs for every frame *before* the abort gate.
/// The frame a confident signal aborts on is therefore observed exactly like any other.
/// A completed item is the authoritative copy of what the deltas approximated.
/// Any frame that names tool activity or compaction state vetoes the replay, since reasoning must never be retried without the item it is bound to.
fn observe_for_recovery(capture: &FailedResponseCapture, event: &rs::ResponseStreamEvent) {
    use rs::ResponseStreamEvent as Event;
    if !capture.is_armed() {
        return;
    }
    match event {
        Event::ResponseOutputTextDelta(text) => capture.record_output_delta(
            text.output_index,
            text.content_index,
            text.item_id.clone(),
            &text.delta,
        ),
        Event::ResponseOutputTextDone(text) => capture.record_output_done(
            text.output_index,
            text.content_index,
            text.item_id.clone(),
            text.text.clone(),
        ),
        Event::ResponseReasoningTextDelta(reasoning) => capture.record_reasoning_delta(
            reasoning.output_index,
            reasoning.content_index,
            reasoning.item_id.clone(),
            &reasoning.delta,
        ),
        Event::ResponseReasoningTextDone(reasoning) => capture.record_reasoning_done(
            reasoning.output_index,
            reasoning.content_index,
            reasoning.item_id.clone(),
            reasoning.text.clone(),
        ),
        Event::ResponseReasoningSummaryTextDelta(summary) => capture
            .record_reasoning_summary_delta(
                summary.output_index,
                summary.summary_index,
                summary.item_id.clone(),
                &summary.delta,
            ),
        Event::ResponseReasoningSummaryTextDone(summary) => capture.record_reasoning_summary_done(
            summary.output_index,
            summary.summary_index,
            summary.item_id.clone(),
            summary.text.clone(),
        ),
        Event::ResponseOutputItemAdded(added) => capture.record_item_start(&added.item),
        Event::ResponseOutputItemDone(done) => {
            capture.record_output_item(done.output_index, &done.item);
        }
        Event::ResponseCompleted(completed) => {
            capture.record_terminal_output(&completed.response.output);
        }
        Event::ResponseIncomplete(incomplete) => {
            capture.record_terminal_output(&incomplete.response.output);
        }
        Event::ResponseFunctionCallArgumentsDelta(_)
        | Event::ResponseFunctionCallArgumentsDone(_)
        | Event::ResponseCustomToolCallInputDelta(_)
        | Event::ResponseCustomToolCallInputDone(_)
        | Event::ResponseCodeInterpreterCallCodeDelta(_)
        | Event::ResponseCodeInterpreterCallCodeDone(_)
        | Event::ResponseCodeInterpreterCallInProgress(_)
        | Event::ResponseCodeInterpreterCallInterpreting(_)
        | Event::ResponseCodeInterpreterCallCompleted(_)
        | Event::ResponseFileSearchCallInProgress(_)
        | Event::ResponseFileSearchCallSearching(_)
        | Event::ResponseFileSearchCallCompleted(_)
        | Event::ResponseWebSearchCallInProgress(_)
        | Event::ResponseWebSearchCallSearching(_)
        | Event::ResponseWebSearchCallCompleted(_)
        | Event::ResponseImageGenerationCallInProgress(_)
        | Event::ResponseImageGenerationCallGenerating(_)
        | Event::ResponseImageGenerationCallCompleted(_)
        | Event::ResponseMCPCallInProgress(_)
        | Event::ResponseMCPCallCompleted(_)
        | Event::ResponseMCPCallFailed(_)
        | Event::ResponseMCPCallArgumentsDelta(_)
        | Event::ResponseMCPCallArgumentsDone(_) => capture.record_unreplayable(),
        _ => {}
    }
}

/// Transform a raw Responses API event stream into a stream of [`SamplingEvent`]s.
///
/// `doom_loop` is the collector returned alongside `raw_stream` by
/// `SamplingClient::conversation_stream_responses`; any signals the SSE
/// decoder recorded are drained onto the final `ConversationResponse`.
/// `None` (check disabled) leaves the response untouched.
pub fn stream_responses<'a>(
    raw_stream: BoxStream<'a, Result<rs::ResponseStreamEvent, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
    doom_loop: Option<crate::doom_loop::DoomLoopSignalCollector>,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    stream_responses_tracked(
        raw_stream,
        model_metadata,
        request_id,
        idle_timeout,
        doom_loop,
        Vec::new(),
        Arc::new(AtomicBool::new(false)),
        FailedResponseCapture::default(),
        None,
    )
}

/// Responses stream transform with request-scoped custom-tool declarations.
/// The names distinguish client-executed custom calls from backend x_search,
/// which uses the same Responses `CustomToolCall` wire item.
pub fn stream_responses_with_client_custom_tools<'a>(
    raw_stream: BoxStream<'a, Result<rs::ResponseStreamEvent, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
    doom_loop: Option<crate::doom_loop::DoomLoopSignalCollector>,
    client_custom_tool_names: Vec<String>,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    stream_responses_tracked(
        raw_stream,
        model_metadata,
        request_id,
        idle_timeout,
        doom_loop,
        client_custom_tool_names,
        Arc::new(AtomicBool::new(false)),
        FailedResponseCapture::default(),
        None,
    )
}

/// Responses stream transform with explicit provider provenance and
/// request-scoped custom-tool declarations.
pub fn stream_responses_for_provider<'a>(
    raw_stream: BoxStream<'a, Result<rs::ResponseStreamEvent, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
    doom_loop: Option<crate::doom_loop::DoomLoopSignalCollector>,
    client_custom_tool_names: Vec<String>,
    provider: ModelProvider,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    stream_responses_tracked(
        raw_stream,
        model_metadata,
        request_id,
        idle_timeout,
        doom_loop,
        client_custom_tool_names,
        Arc::new(AtomicBool::new(false)),
        FailedResponseCapture::default(),
        Some(provider),
    )
}

/// Core Responses stream transform. `client_custom_tool_names` distinguishes
/// client-executed custom calls from backend x_search (same Responses
/// `CustomToolCall` wire item); `output_observed` is set once any model output
/// is seen so the actor can suppress retries once a stream has produced output.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_responses_tracked<'a>(
    raw_stream: BoxStream<'a, Result<rs::ResponseStreamEvent, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
    doom_loop: Option<crate::doom_loop::DoomLoopSignalCollector>,
    client_custom_tool_names: Vec<String>,
    output_observed: Arc<AtomicBool>,
    failed_response: FailedResponseCapture,
    provider: Option<ModelProvider>,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    async_stream::stream! {
        use rs::{ResponseStreamEvent, Status};

        let stream_start = Instant::now();
        let mut chunk_timestamps: Vec<Instant> = Vec::new();

        yield SamplingEvent::StreamStarted {
            request_id: request_id.clone(),
            timestamp_ms: chrono::Utc::now().timestamp_millis(),
        };

        if let Some(metadata) = model_metadata {
            yield SamplingEvent::ModelMetadata {
                request_id: request_id.clone(),
                metadata,
            };
        }

        let mut final_response: Option<rs::Response> = None;
        let mut chunk_index: u64 = 0;
        let mut message_chunk_count: u64 = 0;
        let mut first_token_emitted = false;
        let mut reasoning_text_acc = String::new();
        let mut reasoning_summary_parts: BTreeMap<(u32, String, u32), String> = BTreeMap::new();
        // Reasoning arrives as discrete units — summary parts (each its own
        // headline paragraph) and raw-text content blocks. Display consumers
        // concatenate Reasoning channel tokens verbatim, so emit a markdown
        // paragraph break when the unit changes or consecutive parts render
        // on one line (`**A****B**`). The break is display-only: stored
        // parts and `reasoning_text_acc` stay separator-free because they
        // feed the durable item replayed to the provider.
        let mut last_reasoning_unit: Option<ReasoningUnitKey> = None;
        let mut reasoning_text_units: BTreeSet<(u32, String, u32)> = BTreeSet::new();
        // Codex treats `response.output_item.done` as the durable output
        // carrier. Its terminal `response.completed` frame can contain only
        // response metadata and usage, with an empty `response.output`.
        // Retain the finished items so encrypted reasoning, messages, and
        // complete tool calls survive conversion below.
        let mut completed_output_items: BTreeMap<u32, rs::OutputItem> = BTreeMap::new();
        let mut last_content_chunk_at = Instant::now();

        // Maps Responses API `output_index` to our tool-only `tool_index`.
        // Populated when `ResponseOutputItemAdded` carries a `FunctionCall`;
        // later `ResponseFunctionCallArgumentsDelta` events
        // look up `output_index` here to find the matching `tool_index`.
        let mut output_to_tool_index: BTreeMap<u32, u32> = BTreeMap::new();
        let mut custom_input_streamed: BTreeMap<u32, String> = BTreeMap::new();
        let mut completed_custom_inputs: BTreeSet<String> = BTreeSet::new();
        let mut function_arguments_streamed: BTreeMap<u32, String> = BTreeMap::new();
        // Exactly-once guard for `ToolCallArgumentsComplete`, keyed by
        // Responses `output_index`.
        let mut arguments_complete_emitted: BTreeSet<u32> = BTreeSet::new();
        let mut backend_output_started: BTreeSet<u32> = BTreeSet::new();
        let mut backend_tool_started: BTreeSet<String> = BTreeSet::new();
        let mut next_tool_index: u32 = 0;
        // Hosted web/file search trains models to emit PUA display-citation
        // widgets (`\ue200cite\ue202turnNsearchM\ue201`). Strip them from the
        // live text stream so the TUI never paints raw citation markers.
        let mut display_citation_filter = DisplayCitationFilter::new();

        let mut stream = raw_stream;
        loop {
            let event_result = match tokio::time::timeout(idle_timeout, stream.next()).await {
                Ok(Some(event_result)) => event_result,
                Ok(None) => break,
                Err(_elapsed) => {
                    let err = SamplingError::IdleTimeout {
                        elapsed_secs: idle_timeout.as_secs(),
                    };
                    yield SamplingEvent::Failed {
                        request_id: request_id.clone(),
                        error: SamplingErrorInfo::from(&err),
                    };
                    return;
                }
            };

            let event = match event_result {
                Ok(event) => event,
                Err(err) => {
                    yield SamplingEvent::Failed {
                        request_id: request_id.clone(),
                        error: SamplingErrorInfo::from(&err),
                    };
                    return;
                }
            };

            if responses_event_may_have_output(&event) {
                output_observed.store(true, Ordering::Relaxed);
            }

            let is_terminal_response = matches!(
                &event,
                ResponseStreamEvent::ResponseCompleted(_)
                    | ResponseStreamEvent::ResponseIncomplete(_)
            );
            observe_for_recovery(&failed_response, &event);

            if !is_terminal_response
                && let Some(triggers) = doom_loop.as_ref().and_then(|collector| collector.abort_triggers())
            {
                let all_triggers = doom_loop
                    .as_ref()
                    .map(|collector| {
                        collector
                            .take()
                            .into_iter()
                            .map(|signal| signal.raw)
                            .collect()
                    })
                    .unwrap_or_default();
                yield SamplingEvent::DoomLoopSignals {
                    request_id: request_id.clone(),
                    triggers: all_triggers,
                };
                let err = SamplingError::DoomLoopDetected {
                    triggers,
                    aborted_at_chunk: Some(chunk_index),
                };
                yield SamplingEvent::Failed {
                    request_id: request_id.clone(),
                    error: SamplingErrorInfo::from(&err),
                };
                return;
            }

            let event_has_content = responses_event_has_meaningful_content(&event);

            // Track whether ResponseIncomplete should break the loop
            // after the content-aware idle check below.
            let mut should_break = false;

            match event {
                ResponseStreamEvent::ResponseOutputTextDelta(text_delta_event) => {
                    let delta = text_delta_event.delta;
                    if !delta.is_empty() {
                        let visible = display_citation_filter.push(&delta);
                        if !visible.is_empty() {
                            if !first_token_emitted {
                                first_token_emitted = true;
                                yield SamplingEvent::FirstToken {
                                    request_id: request_id.clone(),
                                };
                            }
                            chunk_timestamps.push(Instant::now());
                            chunk_index += 1;
                            message_chunk_count += 1;
                            yield SamplingEvent::ChannelToken {
                                request_id: request_id.clone(),
                                channel: SamplingChannel::Text,
                                text: visible,
                                chunk_index,
                            };
                        }
                    }
                }

                ResponseStreamEvent::ResponseReasoningSummaryTextDelta(summary_event) => {
                    let delta = summary_event.delta;
                    if !delta.is_empty() {
                        if !first_token_emitted {
                            first_token_emitted = true;
                            yield SamplingEvent::FirstToken {
                                request_id: request_id.clone(),
                            };
                        }
                        chunk_index += 1;
                        let unit = ReasoningUnitKey::Summary(
                            summary_event.output_index,
                            summary_event.item_id.clone(),
                            summary_event.summary_index,
                        );
                        let needs_break = last_reasoning_unit
                            .replace(unit.clone())
                            .is_some_and(|prev| prev != unit);
                        reasoning_summary_parts
                            .entry((
                                summary_event.output_index,
                                summary_event.item_id.clone(),
                                summary_event.summary_index,
                            ))
                            .or_default()
                            .push_str(&delta);
                        yield SamplingEvent::ChannelToken {
                            request_id: request_id.clone(),
                            channel: SamplingChannel::Reasoning,
                            text: if needs_break {
                                format!("\n\n{delta}")
                            } else {
                                delta
                            },
                            chunk_index,
                        };
                    }
                }

                ResponseStreamEvent::ResponseReasoningSummaryTextDone(summary_event) => {
                    let unit = ReasoningUnitKey::Summary(
                        summary_event.output_index,
                        summary_event.item_id.clone(),
                        summary_event.summary_index,
                    );
                    let summary = reasoning_summary_parts
                        .entry((
                            summary_event.output_index,
                            summary_event.item_id,
                            summary_event.summary_index,
                        ))
                        .or_default();
                    // Some Codex deployments send only the terminal text,
                    // while others send deltas followed by the same complete
                    // text. Emit and fill an empty part without duplicating
                    // the latter.
                    if summary.is_empty() && !summary_event.text.is_empty() {
                        if !first_token_emitted {
                            first_token_emitted = true;
                            yield SamplingEvent::FirstToken {
                                request_id: request_id.clone(),
                            };
                        }
                        chunk_index += 1;
                        *summary = summary_event.text.clone();
                        let needs_break = last_reasoning_unit
                            .replace(unit.clone())
                            .is_some_and(|prev| prev != unit);
                        yield SamplingEvent::ChannelToken {
                            request_id: request_id.clone(),
                            channel: SamplingChannel::Reasoning,
                            text: if needs_break {
                                format!("\n\n{}", summary_event.text)
                            } else {
                                summary_event.text
                            },
                            chunk_index,
                        };
                    }
                }

                ResponseStreamEvent::ResponseReasoningTextDelta(reasoning_event) => {
                    let delta = reasoning_event.delta;
                    if !delta.is_empty() {
                        if !first_token_emitted {
                            first_token_emitted = true;
                            yield SamplingEvent::FirstToken {
                                request_id: request_id.clone(),
                            };
                        }
                        chunk_index += 1;
                        reasoning_text_units.insert((
                            reasoning_event.output_index,
                            reasoning_event.item_id.clone(),
                            reasoning_event.content_index,
                        ));
                        let unit = ReasoningUnitKey::RawText(
                            reasoning_event.output_index,
                            reasoning_event.item_id.clone(),
                            reasoning_event.content_index,
                        );
                        let needs_break = last_reasoning_unit
                            .replace(unit.clone())
                            .is_some_and(|prev| prev != unit);
                        reasoning_text_acc.push_str(&delta);
                        yield SamplingEvent::ChannelToken {
                            request_id: request_id.clone(),
                            channel: SamplingChannel::Reasoning,
                            text: if needs_break {
                                format!("\n\n{delta}")
                            } else {
                                delta
                            },
                            chunk_index,
                        };
                    }
                }

                ResponseStreamEvent::ResponseReasoningTextDone(reasoning_event) => {
                    let unit_key = (
                        reasoning_event.output_index,
                        reasoning_event.item_id.clone(),
                        reasoning_event.content_index,
                    );
                    if !reasoning_event.text.is_empty() && reasoning_text_units.insert(unit_key) {
                        if !first_token_emitted {
                            first_token_emitted = true;
                            yield SamplingEvent::FirstToken {
                                request_id: request_id.clone(),
                            };
                        }
                        chunk_index += 1;
                        let unit = ReasoningUnitKey::RawText(
                            reasoning_event.output_index,
                            reasoning_event.item_id,
                            reasoning_event.content_index,
                        );
                        let needs_break = last_reasoning_unit
                            .replace(unit.clone())
                            .is_some_and(|prev| prev != unit);
                        reasoning_text_acc.push_str(&reasoning_event.text);
                        yield SamplingEvent::ChannelToken {
                            request_id: request_id.clone(),
                            channel: SamplingChannel::Reasoning,
                            text: if needs_break {
                                format!("\n\n{}", reasoning_event.text)
                            } else {
                                reasoning_event.text
                            },
                            chunk_index,
                        };
                    }
                }

                // Start of a client-executable Responses tool call — emit
                // initial id+name and remember output_index → tool_index.
                ResponseStreamEvent::ResponseOutputItemAdded(added_event) => {
                    match added_event.item {
                        rs::OutputItem::FunctionCall(fc) => {
                            let tool_index = next_tool_index;
                            next_tool_index += 1;
                            output_to_tool_index.insert(added_event.output_index, tool_index);
                            let initial_arguments = (!fc.arguments.is_empty())
                                .then_some(fc.arguments.clone());
                            function_arguments_streamed
                                .insert(added_event.output_index, fc.arguments);

                            yield SamplingEvent::ToolCallDelta {
                                request_id: request_id.clone(),
                                tool_index,
                                id: Some(xai_grok_sampling_types::conversation::provider_tool_call_id(&fc.call_id).to_owned()),
                                name: Some(fc.name),
                                arguments_delta: initial_arguments,
                            };
                        }
                        rs::OutputItem::CustomToolCall(ct)
                            if client_custom_tool_names.iter().any(|name| name == &ct.name) =>
                        {
                            let tool_index = next_tool_index;
                            next_tool_index += 1;
                            output_to_tool_index.insert(added_event.output_index, tool_index);
                            let has_initial_input = !ct.input.is_empty();
                            custom_input_streamed
                                .insert(added_event.output_index, ct.input.clone());
                            let call = xai_grok_sampling_types::ToolCall::custom(
                                &ct.call_id,
                                &ct.id,
                                &ct.name,
                                ct.input.clone(),
                            );

                            yield SamplingEvent::ToolCallDelta {
                                request_id: request_id.clone(),
                                tool_index,
                                // ACP/UI consumers need the provider call ID;
                                // the opaque ID envelope remains on the final
                                // Conversation ToolCall for lossless replay.
                                id: Some(call.call_id().to_string()),
                                name: Some(ct.name),
                                arguments_delta: has_initial_input.then_some(ct.input),
                            };
                        }
                        rs::OutputItem::CustomToolCall(ct) => {
                            // xAI's Responses schema returns hosted X search (`xs_*`)
                            // and attachment search (`as_*`) as backend custom calls.
                            let backend_name = if ct.id.starts_with("as_")
                                || ct.call_id.starts_with("as_")
                                || ct.name.contains("attachment_search")
                            {
                                "attachment_search"
                            } else {
                                "x_search"
                            };
                            let was_started = backend_output_started.contains(&added_event.output_index)
                                || backend_tool_started.contains(&ct.id)
                                || backend_tool_started.contains(&ct.call_id);
                            backend_output_started.insert(added_event.output_index);
                            backend_tool_started.insert(ct.id.clone());
                            backend_tool_started.insert(ct.call_id.clone());
                            if !was_started {
                                yield SamplingEvent::BackendToolCallStarted {
                                    request_id: request_id.clone(),
                                    call_id: ct.id,
                                    name: backend_name.to_string(),
                                };
                            }
                        }
                        _ => {}
                    }
                }

                // Continuation chunk for a streaming FunctionCall's args.
                // Drop silently if no preceding OutputItemAdded mapped.
                ResponseStreamEvent::ResponseFunctionCallArgumentsDelta(args_event) => {
                    let delta = args_event.delta;
                    if !delta.is_empty()
                        && !arguments_complete_emitted.contains(&args_event.output_index)
                        && let Some(&tool_index) =
                            output_to_tool_index.get(&args_event.output_index)
                    {
                        function_arguments_streamed
                            .entry(args_event.output_index)
                            .or_default()
                            .push_str(&delta);
                        yield SamplingEvent::ToolCallDelta {
                            request_id: request_id.clone(),
                            tool_index,
                            id: None,
                            name: None,
                            arguments_delta: Some(delta),
                        };
                    }
                }

                // Function-call arguments are final mid-stream. The done event
                // carries the authoritative full `arguments`; when no delta
                // ever streamed for this output index, deliver them as one
                // catch-up delta first so consumers that accumulate fragments
                // hold the complete payload before the completion signal.
                ResponseStreamEvent::ResponseFunctionCallArgumentsDone(done_event) => {
                    if let Some(&tool_index) = output_to_tool_index.get(&done_event.output_index)
                        && !arguments_complete_emitted.contains(&done_event.output_index)
                    {
                        let streamed = function_arguments_streamed
                            .entry(done_event.output_index)
                            .or_default();
                        if let Some(arguments_delta) = missing_tool_input_suffix(
                            streamed,
                            &done_event.arguments,
                        ) {
                            yield SamplingEvent::ToolCallDelta {
                                request_id: request_id.clone(),
                                tool_index,
                                id: None,
                                name: None,
                                arguments_delta: Some(arguments_delta),
                            };
                        }
                        if arguments_complete_emitted.insert(done_event.output_index) {
                            yield SamplingEvent::ToolCallArgumentsComplete {
                                request_id: request_id.clone(),
                                tool_index,
                                // The done event carries the item id and
                                // model-facing name, not the provider call id.
                                id: None,
                                name: done_event.name.clone(),
                            };
                        }
                    }
                }

                // Native custom tools stream raw text rather than JSON args.
                ResponseStreamEvent::ResponseCustomToolCallInputDelta(input_event) => {
                    let delta = input_event.delta;
                    if !delta.is_empty()
                        && !arguments_complete_emitted.contains(&input_event.output_index)
                        && let Some(&tool_index) =
                            output_to_tool_index.get(&input_event.output_index)
                    {
                        custom_input_streamed
                            .entry(input_event.output_index)
                            .or_default()
                            .push_str(&delta);
                        yield SamplingEvent::ToolCallDelta {
                            request_id: request_id.clone(),
                            tool_index,
                            id: None,
                            name: None,
                            arguments_delta: Some(delta),
                        };
                    }
                }

                ResponseStreamEvent::ResponseCompleted(completed_event) => {
                    final_response = Some(completed_event.response);
                }

                ResponseStreamEvent::ResponseIncomplete(incomplete_event) => {
                    final_response = Some(incomplete_event.response);
                    should_break = true;
                }

                ResponseStreamEvent::ResponseFailed(failed_event) => {
                    let response = failed_event.response;
                    let error_message = response
                        .error
                        .as_ref()
                        .map(|e| format!("{}: {}", e.code, e.message))
                        .unwrap_or_else(|| "Response failed with unknown error".to_string());
                    let err = SamplingError::Api {
                        status: reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                        message: error_message,
                        model_metadata: None,
                        retry_after_secs: None,
                        should_retry: None,
                        error_code: response
                            .error
                            .as_ref()
                            .map(|e| xai_grok_sampling_types::ApiErrorCode::parse(&e.code)),
                    };
                    yield SamplingEvent::Failed {
                        request_id: request_id.clone(),
                        error: SamplingErrorInfo::from(&err),
                    };
                    return;
                }

                ResponseStreamEvent::ResponseError(error_event) => {
                    let error_message = format!(
                        "{}: {}",
                        error_event.code.as_deref().unwrap_or("error"),
                        error_event.message
                    );
                    let err = SamplingError::Api {
                        status: reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                        message: error_message,
                        model_metadata: None,
                        retry_after_secs: None,
                        should_retry: None,
                        // The wire code, absent when the event carried none.
                        error_code: error_event
                            .code
                            .as_deref()
                            .map(xai_grok_sampling_types::ApiErrorCode::parse),
                    };
                    yield SamplingEvent::Failed {
                        request_id: request_id.clone(),
                        error: SamplingErrorInfo::from(&err),
                    };
                    return;
                }

                // ── Backend-hosted tool lifecycle events ────────────
                // These tools are executed server-side by the agentic
                // sampler. We emit progress events so the shell/pager
                // can show status to the user.

                // Web search
                ResponseStreamEvent::ResponseWebSearchCallInProgress(ev) => {
                    let was_started = backend_output_started.contains(&ev.output_index)
                        || backend_tool_started.contains(&ev.item_id);
                    backend_output_started.insert(ev.output_index);
                    backend_tool_started.insert(ev.item_id.clone());
                    if !was_started {
                        yield SamplingEvent::BackendToolCallStarted {
                            request_id: request_id.clone(),
                            call_id: ev.item_id.clone(),
                            name: "web_search".to_string(),
                        };
                    }
                }
                // Completed/Searching carry no data — the real payload
                // arrives via ResponseOutputItemDone(WebSearchCall) below.
                ResponseStreamEvent::ResponseWebSearchCallCompleted(_)
                | ResponseStreamEvent::ResponseWebSearchCallSearching(_) => {}

                // Code interpreter (server-side, like web/x search). Surface it
                // the same way x_search is: a generic backend tool call that the
                // shell renders as a client `tool_use` + `user` `tool_result`
                // split (grok has no HostedTool::CodeInterpreter, so these events
                // are latent under the current hosted-tool set). The started
                // event fires on InProgress; the full payload (code + outputs)
                // rides ResponseOutputItemDone(CodeInterpreterCall) below.
                ResponseStreamEvent::ResponseCodeInterpreterCallInProgress(ev) => {
                    yield SamplingEvent::BackendToolCallStarted {
                        request_id: request_id.clone(),
                        call_id: ev.item_id.clone(),
                        name: "code_interpreter".to_string(),
                    };
                }
                // Interpreting/Completed carry no payload — the result arrives
                // via ResponseOutputItemDone(CodeInterpreterCall) below.
                ResponseStreamEvent::ResponseCodeInterpreterCallInterpreting(_)
                | ResponseStreamEvent::ResponseCodeInterpreterCallCompleted(_) => {}

                // OutputItemDone carries the full result for backend tools.
                // For WebSearchCall this includes the query and source URLs.
                // For CustomToolCall this includes x_search results.
                ResponseStreamEvent::ResponseOutputItemDone(done_event) => {
                    completed_output_items
                        .insert(done_event.output_index, done_event.item.clone());
                    match &done_event.item {
                        // Client-executable function calls finishing without a
                        // `function_call_arguments.done` event (non-streaming
                        // deployments): deliver the full arguments as a
                        // catch-up delta when nothing streamed, then the
                        // exactly-once completion signal.
                        rs::OutputItem::FunctionCall(fc) => {
                            if let Some(&tool_index) =
                                output_to_tool_index.get(&done_event.output_index)
                                && arguments_complete_emitted.insert(done_event.output_index)
                            {
                                let streamed = function_arguments_streamed
                                    .entry(done_event.output_index)
                                    .or_default();
                                if let Some(arguments_delta) =
                                    missing_tool_input_suffix(streamed, &fc.arguments)
                                {
                                    yield SamplingEvent::ToolCallDelta {
                                        request_id: request_id.clone(),
                                        tool_index,
                                        id: None,
                                        name: None,
                                        arguments_delta: Some(arguments_delta),
                                    };
                                }
                                yield SamplingEvent::ToolCallArgumentsComplete {
                                    request_id: request_id.clone(),
                                    tool_index,
                                    id: None,
                                    name: Some(fc.name.clone()),
                                };
                            }
                        }
                        // Client-executable custom calls finishing without an
                        // input done event: same catch-up + completion
                        // contract as function calls above.
                        rs::OutputItem::CustomToolCall(ct)
                            if client_custom_tool_names.iter().any(|name| name == &ct.name) =>
                        {
                            if let Some(&tool_index) =
                                output_to_tool_index.get(&done_event.output_index)
                                && arguments_complete_emitted.insert(done_event.output_index)
                            {
                                let streamed = custom_input_streamed
                                    .entry(done_event.output_index)
                                    .or_default();
                                if let Some(arguments_delta) =
                                    missing_tool_input_suffix(streamed, &ct.input)
                                {
                                    yield SamplingEvent::ToolCallDelta {
                                        request_id: request_id.clone(),
                                        tool_index,
                                        id: None,
                                        name: None,
                                        arguments_delta: Some(arguments_delta),
                                    };
                                }
                                yield SamplingEvent::ToolCallArgumentsComplete {
                                    request_id: request_id.clone(),
                                    tool_index,
                                    id: Some(ct.call_id.clone()),
                                    name: Some(ct.name.clone()),
                                };
                            }
                        }
                        rs::OutputItem::WebSearchCall(ws) => {
                            let was_started = backend_output_started.contains(&done_event.output_index)
                                || backend_tool_started.contains(&ws.id);
                            backend_output_started.insert(done_event.output_index);
                            backend_tool_started.insert(ws.id.clone());
                            if !was_started {
                                yield SamplingEvent::BackendToolCallStarted {
                                    request_id: request_id.clone(),
                                    call_id: ws.id.clone(),
                                    name: "web_search".to_string(),
                                };
                            }
                            let result = serde_json::to_value(ws).ok();
                            yield SamplingEvent::BackendToolCallCompleted {
                                request_id: request_id.clone(),
                                call_id: ws.id.clone(),
                                name: "web_search".to_string(),
                                result,
                            };
                        }
                        // X search results arrive as CustomToolCall with
                        // names like x_keyword_search, x_semantic_search, etc.
                        // Use "x_search" consistently (matching the Started event);
                        // the specific sub-type is in the serialized result payload
                        // and extracted by the pager from raw_output.name.
                        rs::OutputItem::CustomToolCall(ct)
                            if !client_custom_tool_names.iter().any(|name| name == &ct.name) =>
                        {
                            let backend_name = if ct.id.starts_with("as_")
                                || ct.call_id.starts_with("as_")
                                || ct.name.contains("attachment_search")
                            {
                                "attachment_search"
                            } else {
                                "x_search"
                            };
                            let was_started = backend_output_started.contains(&done_event.output_index)
                                || backend_tool_started.contains(&ct.id)
                                || backend_tool_started.contains(&ct.call_id);
                            backend_output_started.insert(done_event.output_index);
                            backend_tool_started.insert(ct.id.clone());
                            backend_tool_started.insert(ct.call_id.clone());
                            if !was_started {
                                yield SamplingEvent::BackendToolCallStarted {
                                    request_id: request_id.clone(),
                                    call_id: ct.id.clone(),
                                    name: backend_name.to_string(),
                                };
                            }
                            let result = serde_json::to_value(ct).ok();
                            yield SamplingEvent::BackendToolCallCompleted {
                                request_id: request_id.clone(),
                                call_id: ct.id.clone(),
                                name: backend_name.to_string(),
                                result,
                            };
                        }
                        // Code interpreter: the full call (code + outputs) rides
                        // the done item. Surfaced under the shared "code_interpreter"
                        // name (matching the Started event); the shell renders it via
                        // the client `tool_use` + `user` `tool_result` split.
                        rs::OutputItem::CodeInterpreterCall(ci) => {
                            let result = serde_json::to_value(ci).ok();
                            yield SamplingEvent::BackendToolCallCompleted {
                                request_id: request_id.clone(),
                                call_id: ci.id.clone(),
                                name: "code_interpreter".to_string(),
                                result,
                            };
                        }
                        _ => {}
                    }
                }

                // A done event without a preceding delta still carries the
                // complete custom input. For backend custom calls it remains
                // the x_search / attachment_search lifecycle start signal.
                ResponseStreamEvent::ResponseCustomToolCallInputDone(ev) => {
                    if let Some(&tool_index) = output_to_tool_index.get(&ev.output_index) {
                        completed_custom_inputs.insert(ev.item_id.clone());
                        if !arguments_complete_emitted.contains(&ev.output_index) {
                            let streamed = custom_input_streamed
                                .entry(ev.output_index)
                                .or_default();
                            if let Some(arguments_delta) =
                                missing_tool_input_suffix(streamed, &ev.input)
                            {
                                yield SamplingEvent::ToolCallDelta {
                                    request_id: request_id.clone(),
                                    tool_index,
                                    id: None,
                                    name: None,
                                    arguments_delta: Some(arguments_delta),
                                };
                            }
                            arguments_complete_emitted.insert(ev.output_index);
                            yield SamplingEvent::ToolCallArgumentsComplete {
                                request_id: request_id.clone(),
                                tool_index,
                                id: None,
                                // Input-done events carry no name; consumers
                                // already hold it from OutputItemAdded.
                                name: None,
                            };
                        }
                    } else {
                        let backend_name = if ev.item_id.starts_with("as_") {
                            "attachment_search"
                        } else {
                            "x_search"
                        };
                        let was_started = backend_output_started.contains(&ev.output_index)
                            || backend_tool_started.contains(&ev.item_id);
                        backend_output_started.insert(ev.output_index);
                        backend_tool_started.insert(ev.item_id.clone());
                        if !was_started {
                            yield SamplingEvent::BackendToolCallStarted {
                                request_id: request_id.clone(),
                                call_id: ev.item_id.clone(),
                                name: backend_name.to_string(),
                            };
                        }
                    }
                }

                // All other events (intermediate progress, annotations,
                // image gen, file search, etc.) — no action needed.
                _ => {}
            }

            if event_has_content {
                last_content_chunk_at = Instant::now();
            } else if last_content_chunk_at.elapsed() > idle_timeout {
                let err = SamplingError::IdleTimeout {
                    elapsed_secs: idle_timeout.as_secs(),
                };
                yield SamplingEvent::Failed {
                    request_id: request_id.clone(),
                    error: SamplingErrorInfo::from(&err),
                };
                return;
            }

            if should_break {
                break;
            }
        }

        // ── Build the final response ─────────────────────────────────
        let mut response = match final_response {
            Some(r) => r,
            None => {
                let err = SamplingError::Api {
                    status: reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                    message: "No ResponseCompleted or ResponseIncomplete event received from \
                              Responses API"
                        .to_string(),
                    model_metadata: None,
                    retry_after_secs: None,
                    should_retry: None,
                    // Synthesized client-side; no wire envelope to read.
                    error_code: None,
                };
                yield SamplingEvent::Failed {
                    request_id: request_id.clone(),
                    error: SamplingErrorInfo::from(&err),
                };
                return;
            }
        };

        // Normal xAI/Responses streams include the full output on the
        // terminal response. Keep that authoritative when present; otherwise
        // reconstruct the Codex response from its ordered done items. Never
        // merge both representations, which would duplicate messages and
        // tool calls.
        let completed_custom_calls: std::collections::HashSet<String> = completed_output_items
            .values()
            .filter_map(|item| match item {
                rs::OutputItem::CustomToolCall(call) => Some(call.call_id.clone()),
                _ => None,
            })
            .collect();
        let has_terminal_output = !response.output.is_empty();
        if !has_terminal_output {
            response.output = completed_output_items.into_values().collect();
        }
        if response.status == Status::Incomplete {
            response.output.retain(|item| match item {
                rs::OutputItem::CustomToolCall(call)
                    if client_custom_tool_names.iter().any(|name| name == &call.name) =>
                {
                    completed_custom_calls.contains(&call.call_id)
                        || completed_custom_inputs.contains(&call.id)
                }
                rs::OutputItem::FunctionCall(call) => !matches!(
                    call.status,
                    Some(rs::OutputStatus::InProgress | rs::OutputStatus::Incomplete)
                ),
                _ => true,
            });
        }

        // Streamed done items already emitted completion at their original
        // output index. After a partial stream, their indexes can have gaps.
        let terminal_output = if has_terminal_output { response.output.as_slice() } else { &[] };
        for (output_index, item) in terminal_output.iter().enumerate() {
            let Ok(output_index) = u32::try_from(output_index) else {
                continue;
            };
            let Some(&tool_index) = output_to_tool_index.get(&output_index) else {
                continue;
            };
            if !arguments_complete_emitted.insert(output_index) {
                continue;
            }

            let (streamed, complete, id, name) = match item {
                rs::OutputItem::FunctionCall(call) => (
                    function_arguments_streamed.entry(output_index).or_default(),
                    call.arguments.as_str(),
                    xai_grok_sampling_types::conversation::provider_tool_call_id(&call.call_id).to_owned(),
                    call.name.clone(),
                ),
                rs::OutputItem::CustomToolCall(call)
                    if client_custom_tool_names
                        .iter()
                        .any(|registered| registered == &call.name) =>
                {
                    (
                        custom_input_streamed.entry(output_index).or_default(),
                        call.input.as_str(),
                        call.call_id.clone(),
                        call.name.clone(),
                    )
                }
                _ => continue,
            };

            if let Some(arguments_delta) = missing_tool_input_suffix(streamed, complete) {
                yield SamplingEvent::ToolCallDelta {
                    request_id: request_id.clone(),
                    tool_index,
                    id: None,
                    name: None,
                    arguments_delta: Some(arguments_delta),
                };
            }
            yield SamplingEvent::ToolCallArgumentsComplete {
                request_id: request_id.clone(),
                tool_index,
                id: Some(id),
                name: Some(name),
            };
        }

        // Billing fields (`prompt_tokens`, `completion_tokens`,
        // `cached_prompt_tokens`, `reasoning_tokens`) are the cumulative
        // wire values — they sum across every server-side turn of the
        // agent loop and are what we bill on / log to telemetry.
        //
        // `total_tokens` is the live context length used to drive the
        // CLI `/context` bar, the auto-compact threshold, and
        // `meta.totalTokens` on persisted sessions. The SSE decoder
        // (`deserialize_response_event`) has already rewritten
        // `u.total_tokens` to `context_details.input + output` when
        // the backend emits it; on older deployments the wire
        // value passes through unchanged.
        let cache_creation_prompt_tokens = response
            .metadata
            .as_mut()
            .and_then(|m| m.remove(crate::client::CACHE_WRITE_TOKENS_METADATA_KEY))
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);

        let assistant_phase = response
            .metadata
            .as_mut()
            .and_then(|m| m.remove(crate::client::ASSISTANT_PHASE_METADATA_KEY))
            .and_then(|s| match s.as_str() {
                "commentary" => Some(AssistantMessagePhase::Commentary),
                "final_answer" => Some(AssistantMessagePhase::FinalAnswer),
                _ => None,
            });

        let usage = response.usage.as_ref().map(|u| TokenUsage {
            prompt_tokens: u.input_tokens,
            completion_tokens: u.output_tokens,
            total_tokens: u.total_tokens,
            reasoning_tokens: u.output_tokens_details.reasoning_tokens,
            cached_prompt_tokens: u.input_tokens_details.cached_tokens,
            cache_creation_prompt_tokens,
        });

        let cost_usd_ticks = response
            .metadata
            .as_mut()
            .and_then(|m| m.remove(crate::client::COST_USD_TICKS_METADATA_KEY))
            .and_then(|s| s.parse::<i64>().ok());

        let status = response.status.clone();
        let incomplete_reason = response
            .incomplete_details
            .as_ref()
            .map(|details| details.reason.clone());

        // Drop any mid-widget citation buffer so unfinished markers never
        // surface via fallback reconstruction paths.
        display_citation_filter.finish();

        // Convert to ConversationItem(s); patch in accumulated reasoning
        // text as a fallback when the final response lacks `content` /
        // `summary` (the streaming deltas may have arrived out of band).
        // Splice policy lives in `inject_streaming_reasoning_fallback`.
        let mut items =
            xai_grok_sampling_types::response_to_conversation_items_with_client_custom_tools(
                response,
                &client_custom_tool_names,
            );
        // Final response output still carries raw display citations; strip
        // them so chat history, resume, and next-turn context stay clean.
        strip_display_citations_in_items(&mut items);
        let mut summaries_by_item: BTreeMap<(u32, String), Vec<(u32, String)>> = BTreeMap::new();
        for ((output_index, item_id, summary_index), text) in reasoning_summary_parts {
            if !text.is_empty() {
                summaries_by_item
                    .entry((output_index, item_id))
                    .or_default()
                    .push((summary_index, text));
            }
        }
        if summaries_by_item.is_empty() {
            xai_grok_sampling_types::inject_streaming_reasoning_fallback(
                &mut items,
                reasoning_text_acc,
            );
        } else {
            let summaries = summaries_by_item
                .into_iter()
                .map(|((output_index, item_id), mut parts)| {
                    parts.sort_by_key(|(summary_index, _)| *summary_index);
                    (
                        output_index,
                        item_id,
                        parts.into_iter().map(|(_, text)| text).collect(),
                    )
                })
                .collect();
            xai_grok_sampling_types::inject_streaming_reasoning_summary_fallbacks(
                &mut items,
                summaries,
            );
        }
        if let Some(origin_provider) = provider {
            for item in &mut items {
                if let ConversationItem::Reasoning(reasoning) = item {
                    reasoning.id = encode_reasoning_origin_id(
                        origin_provider,
                        ApiBackend::Responses,
                        &reasoning.id,
                    );
                }
            }
            if let Some(phase) = assistant_phase {
                let insert_pos = items
                    .iter()
                    .rposition(|item| matches!(item, ConversationItem::Assistant(_)));
                if let Some(pos) = insert_pos {
                    items.insert(
                        pos,
                        ConversationItem::BackendToolCall(BackendToolCallItem {
                            kind: BackendToolKind::ProviderTurnMeta(ProviderTurnMetaItem {
                                id: format!("og_meta_{}", request_id.as_str()),
                                provider: origin_provider,
                                phase: Some(phase),
                                thought_signatures: Vec::new(),
                                reasoning_details: Vec::new(),
                                annotations: Vec::new(),
                            }),
                        }),
                    );
                }
            }
        }

        let has_tool_calls = items.iter().any(|i| match i {
            ConversationItem::Assistant(a) => !a.tool_calls.is_empty(),
            _ => false,
        });

        let incomplete_classification: Option<(StopReason, Option<messages_types::StopReason>)> =
            if matches!(status, Status::Incomplete) {
                Some(match incomplete_reason.as_deref() {
                    Some(INCOMPLETE_REASON_CONTENT_FILTER) => (StopReason::ContentFilter, None),
                    Some(INCOMPLETE_REASON_MAX_OUTPUT_TOKENS) => (
                        StopReason::Length,
                        Some(messages_types::StopReason::MaxTokens),
                    ),
                    Some(INCOMPLETE_REASON_MAX_PROMPT_TOKENS) => (
                        StopReason::Length,
                        Some(messages_types::StopReason::ModelContextWindowExceeded),
                    ),
                    Some(INCOMPLETE_REASON_MAX_TIME_LIMIT) => {
                        tracing::info!(
                            request_id = %request_id,
                            "response cut by the server-side time limit"
                        );
                        (StopReason::Length, None)
                    }
                    None => (StopReason::Length, None),
                    Some(other) => {
                        tracing::warn!(
                            reason = %other,
                            "unknown incomplete reason; treating as Length"
                        );
                        (StopReason::Length, None)
                    }
                })
            } else {
                None
            };

        let (stop_reason, raw_stop_reason) = if has_tool_calls && incomplete_classification.is_none() {
            (Some(StopReason::ToolCalls), None)
        } else {
            match status {
                Status::Completed => (Some(StopReason::Stop), None),
                Status::Incomplete => match incomplete_classification {
                    Some((stop, raw)) => (Some(stop), raw.map(|reason| reason.wire_str())),
                    None => (None, None),
                },
                _ => (None, None),
            }
        };

        let stream_end = Instant::now();
        let metrics =
            InferenceLatencyStats::from_timestamps(stream_start, &chunk_timestamps, stream_end);

        // Warn-only for now: surface the server-reported triggers once per
        // request (raw labels only — ZDR-safe) and attach them for callers.
        let doom_loop_signals = doom_loop
            .as_ref()
            .map(|collector| collector.take())
            .unwrap_or_default();
        if !doom_loop_signals.is_empty() {
            tracing::warn!(
                request_id = %request_id,
                triggers = ?doom_loop_signals.iter().map(|s| s.raw.as_str()).collect::<Vec<_>>(),
                "server reported doom-loop triggers for this response"
            );
        }

        let conversation_response = ConversationResponse {
            items,
            stop_reason,
            usage,
            cost_usd_ticks,
            message_chunks_emitted: message_chunk_count,
            doom_loop_signals,
            stop_message: None, // not reported on the Responses API
            message_id: None,   // no provider message id on the Responses API
            raw_stop_reason,
            stop_sequence: None,
        };

        yield SamplingEvent::Completed {
            request_id: request_id.clone(),
            response: Box::new(conversation_response),
            metrics,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_openai::types::responses as rs_types;
    use futures_util::stream;
    use std::pin::pin;

    fn rid() -> RequestId {
        RequestId::from("resp-test")
    }

    /// Build a minimal `rs_types::Response` for use in `ResponseCompleted`
    fn build_response(status: rs_types::Status) -> rs_types::Response {
        rs_types::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 0,
            completed_at: None,
            error: None,
            id: "resp_1".into(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "test-model".into(),
            object: "response".into(),
            output: vec![],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        }
    }

    fn empty_completed_response() -> rs_types::Response {
        build_response(rs_types::Status::Completed)
    }

    fn failed_response_with_error(message: &str) -> rs_types::Response {
        let mut r = build_response(rs_types::Status::Failed);
        r.error = Some(rs_types::ErrorObject {
            code: "server_error".into(),
            message: message.into(),
        });
        r
    }

    fn text_delta_event(delta: &str) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseOutputTextDelta(rs_types::ResponseTextDeltaEvent {
            sequence_number: 0,
            item_id: "item-1".into(),
            output_index: 0,
            content_index: 0,
            delta: delta.into(),
            logprobs: None,
        })
    }

    fn reasoning_summary_delta_event(summary_index: u32, delta: &str) -> rs::ResponseStreamEvent {
        reasoning_summary_delta_event_for(0, "reasoning-1", summary_index, delta)
    }

    fn reasoning_summary_delta_event_for(
        output_index: u32,
        item_id: &str,
        summary_index: u32,
        delta: &str,
    ) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseReasoningSummaryTextDelta(
            rs_types::ResponseReasoningSummaryTextDeltaEvent {
                sequence_number: 0,
                item_id: item_id.into(),
                output_index,
                summary_index,
                delta: delta.into(),
            },
        )
    }

    fn reasoning_summary_done_event(
        output_index: u32,
        item_id: &str,
        summary_index: u32,
        text: &str,
    ) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseReasoningSummaryTextDone(
            rs_types::ResponseReasoningSummaryTextDoneEvent {
                sequence_number: 0,
                item_id: item_id.into(),
                output_index,
                summary_index,
                text: text.into(),
            },
        )
    }

    fn empty_reasoning_output(item_id: &str) -> rs_types::OutputItem {
        rs_types::OutputItem::Reasoning(rs_types::ReasoningItem {
            id: item_id.into(),
            summary: Vec::new(),
            content: None,
            encrypted_content: Some(format!("encrypted-{item_id}")),
            status: None,
        })
    }

    fn completed_event() -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseCompleted(rs_types::ResponseCompletedEvent {
            response: empty_completed_response(),
            sequence_number: 0,
        })
    }

    fn output_item_done_event(
        output_index: u32,
        item: rs_types::OutputItem,
    ) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseOutputItemDone(rs_types::ResponseOutputItemDoneEvent {
            sequence_number: u64::from(output_index),
            output_index,
            item,
        })
    }

    fn assistant_message_output(id: &str, text: &str) -> rs_types::OutputItem {
        serde_json::from_value(serde_json::json!({
            "type": "message",
            "id": id,
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }]
        }))
        .expect("valid assistant message output")
    }

    async fn collect(s: impl Stream<Item = SamplingEvent>) -> Vec<SamplingEvent> {
        let mut out = Vec::new();
        let mut s = pin!(s);
        while let Some(ev) = s.next().await {
            out.push(ev);
        }
        out
    }

    #[tokio::test]
    async fn an_abort_on_a_tool_input_frame_vetoes_the_replay() {
        for tool_frame in [
            rs::ResponseStreamEvent::ResponseCustomToolCallInputDelta(
                rs_types::ResponseCustomToolCallInputDeltaEvent {
                    sequence_number: 1,
                    output_index: 1,
                    item_id: "custom-1".into(),
                    delta: "{\"q\":".into(),
                },
            ),
            rs::ResponseStreamEvent::ResponseCodeInterpreterCallCodeDelta(
                rs_types::ResponseCodeInterpreterCallCodeDeltaEvent {
                    sequence_number: 1,
                    output_index: 1,
                    item_id: "ci-1".into(),
                    delta: "print(".into(),
                },
            ),
        ] {
            let capture = FailedResponseCapture::armed();
            let collector = crate::doom_loop::DoomLoopSignalCollector::new(
                xai_grok_sampling_types::DoomLoopRecoveryPolicy::default(),
            );
            collector.absorb(
                xai_grok_sampling_types::doom_loop::DOOM_LOOP_CHECK_EVENT_TYPE,
                r#"{"type":"response.doom_loop_check","doom_loop_check":{"triggers":["tail_repetition:8@thinking"]}}"#,
            );

            capture.record_reasoning_delta(0, 0, "reasoning-1".into(), "looping thought");
            let raw = stream::iter(vec![Ok(tool_frame), Ok(completed_event())]).boxed();
            let events = collect(stream_responses_tracked(
                raw,
                None,
                rid(),
                Duration::from_secs(60),
                Some(collector),
                Vec::new(),
                Arc::new(AtomicBool::new(false)),
                capture.clone(),
                None,
            ))
            .await;

            assert!(
                matches!(events.last(), Some(SamplingEvent::Failed { .. })),
                "the confident signal aborts the attempt"
            );
            assert!(
                capture.take_items().is_empty(),
                "a turn with a call in flight replays nothing"
            );
        }
    }

    #[tokio::test]
    async fn missing_completed_event_yields_failed() {
        let raw =
            stream::iter(Vec::<Result<rs::ResponseStreamEvent, SamplingError>>::new()).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        match events.last().unwrap() {
            SamplingEvent::Failed { error, .. } => {
                assert_eq!(error.kind, crate::events::SamplingErrorKind::Api);
                assert_eq!(error.status_code, Some(500));
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    fn incomplete_event(reason: &str) -> rs::ResponseStreamEvent {
        let mut response = build_response(rs_types::Status::Incomplete);
        response.incomplete_details = Some(rs_types::IncompleteDetails {
            reason: reason.into(),
        });
        rs::ResponseStreamEvent::ResponseIncomplete(rs_types::ResponseIncompleteEvent {
            response,
            sequence_number: 0,
        })
    }

    /// Returns the (collapsed stop reason, raw wire stop reason) for an Incomplete response ending with the given `incomplete_details.reason`.
    async fn stop_reasons_for_incomplete(reason: &str) -> (Option<StopReason>, Option<String>) {
        let raw = stream::iter(vec![
            Ok(text_delta_event("cut")),
            Ok(incomplete_event(reason)),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;
        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                (response.stop_reason, response.raw_stop_reason.clone())
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    async fn stop_reason_for_incomplete(reason: &str) -> Option<StopReason> {
        stop_reasons_for_incomplete(reason).await.0
    }

    /// A token-budget cut maps to Length (the salvageable class).
    #[tokio::test]
    async fn incomplete_max_output_tokens_maps_to_length() {
        assert_eq!(
            stop_reasons_for_incomplete("max_output_tokens").await,
            (Some(StopReason::Length), Some("max_tokens".to_string()))
        );
    }

    /// Context-window exhaustion ("max_prompt_tokens", the xAI extension) is also a Length cut, not the unknown-reason fallback.
    /// It keeps its wire distinction in `raw_stop_reason`, in the Messages vocabulary.
    #[tokio::test]
    async fn incomplete_max_prompt_tokens_maps_to_length() {
        assert_eq!(
            stop_reasons_for_incomplete("max_prompt_tokens").await,
            (
                Some(StopReason::Length),
                Some("model_context_window_exceeded".to_string())
            )
        );
    }

    /// A server time-limit cut ("max_time_limit", the xAI extension) is a known Length cut, not the unknown-reason fallback.
    /// It carries no raw reason (the Messages vocabulary has no word for it).
    #[tokio::test]
    async fn incomplete_max_time_limit_maps_to_length() {
        assert_eq!(
            stop_reasons_for_incomplete("max_time_limit").await,
            (Some(StopReason::Length), None)
        );
    }

    /// A moderation cut maps to ContentFilter, never Length: a filter-cut response must not be salvaged and continued by `LengthPolicy`.
    #[tokio::test]
    async fn incomplete_content_filter_maps_to_content_filter() {
        assert_eq!(
            stop_reason_for_incomplete("content_filter").await,
            Some(StopReason::ContentFilter)
        );
    }

    /// A missing `incomplete_details` still maps to Length: an Incomplete response must never look like a clean Stop.
    #[tokio::test]
    async fn incomplete_without_details_maps_to_length() {
        let event =
            rs::ResponseStreamEvent::ResponseIncomplete(rs_types::ResponseIncompleteEvent {
                response: build_response(rs_types::Status::Incomplete),
                sequence_number: 0,
            });
        let raw = stream::iter(vec![Ok(text_delta_event("cut")), Ok(event)]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;
        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert_eq!(response.stop_reason, Some(StopReason::Length));
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    /// Partial function arguments retain Length so the salvage gate rejects execution.
    #[tokio::test]
    async fn incomplete_with_tool_calls_maps_to_tool_calls() {
        let mut response = build_response(rs_types::Status::Incomplete);
        response.incomplete_details = Some(rs_types::IncompleteDetails {
            reason: "max_output_tokens".into(),
        });
        response.output = vec![rs_types::OutputItem::FunctionCall(
            rs_types::FunctionToolCall {
                arguments: "{\"x\":1".into(),
                call_id: "call_1".into(),
                name: "do_thing".into(),
                id: None,
                status: None,
            },
        )];
        let event =
            rs::ResponseStreamEvent::ResponseIncomplete(rs_types::ResponseIncompleteEvent {
                response,
                sequence_number: 0,
            });
        let raw = stream::iter(vec![Ok(event)]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;
        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert_eq!(response.stop_reason, Some(StopReason::Length));
                assert_eq!(response.raw_stop_reason.as_deref(), Some("max_tokens"));
                assert_eq!(
                    xai_grok_sampling_types::LengthPolicy::default().verdict(response),
                    xai_grok_sampling_types::LengthVerdict::Fail,
                );
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn incomplete_native_custom_call_requires_completed_output_item() {
        for completion_event in ["missing", "output_done", "input_done"] {
            let completed = completion_event != "missing";
            let call: rs_types::OutputItem = serde_json::from_value(serde_json::json!({
                "type": "custom_tool_call",
                "call_id": "custom_call",
                "id": "custom_item",
                "name": "exec",
                "input": "text(await tools.read_file({file_path: '/tmp/input'}));",
            }))
            .unwrap();
            let mut response = build_response(rs_types::Status::Incomplete);
            response.incomplete_details = Some(rs_types::IncompleteDetails {
                reason: "max_output_tokens".into(),
            });
            response.output = vec![call.clone()];
            let mut wire = Vec::new();
            if completion_event == "output_done" {
                wire.push(Ok(output_item_done_event(0, call)));
            } else if completion_event == "input_done" {
                wire.push(Ok(serde_json::from_value(serde_json::json!({
                    "type": "response.output_item.added",
                    "sequence_number": 0,
                    "output_index": 0,
                    "item": call,
                }))
                .unwrap()));
                wire.push(Ok(serde_json::from_value(serde_json::json!({
                    "type": "response.custom_tool_call_input.done",
                    "sequence_number": 1,
                    "output_index": 0,
                    "item_id": "custom_item",
                    "input": "text(await tools.read_file({file_path: '/tmp/input'}));",
                }))
                .unwrap()));
            }
            wire.push(Ok(rs::ResponseStreamEvent::ResponseIncomplete(
                rs_types::ResponseIncompleteEvent {
                    response,
                    sequence_number: 1,
                },
            )));
            let events = collect(stream_responses_with_client_custom_tools(
                stream::iter(wire).boxed(),
                None,
                rid(),
                Duration::from_secs(60),
                None,
                vec!["exec".to_owned()],
            ))
            .await;
            let Some(SamplingEvent::Completed { response, .. }) = events.last() else {
                panic!("stream must complete before length policy");
            };
            assert_eq!(response.tool_calls().len(), usize::from(completed));
            assert_eq!(
                xai_grok_sampling_types::LengthPolicy::default().verdict(response),
                if completed {
                    xai_grok_sampling_types::LengthVerdict::SalvageToolCalls
                } else {
                    xai_grok_sampling_types::LengthVerdict::Fail
                },
            );
        }
    }

    /// The unknown-reason arm is the forward-compatibility story.
    /// A wire value this client has never seen collapses to Length (salvageable, never a parse failure) and carries no raw reason.
    #[tokio::test]
    async fn incomplete_unknown_reason_maps_to_length() {
        assert_eq!(
            stop_reasons_for_incomplete("some_future_reason").await,
            (Some(StopReason::Length), None)
        );
    }

    #[tokio::test]
    async fn text_delta_then_completed_yields_completed_with_stop() {
        let raw = stream::iter(vec![Ok(text_delta_event("hello")), Ok(completed_event())]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let text_tokens: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                SamplingEvent::ChannelToken {
                    channel: SamplingChannel::Text,
                    text,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text_tokens, vec!["hello"]);

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert_eq!(response.stop_reason, Some(StopReason::Stop));
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    /// A server-side code-interpreter run surfaces as a generic backend tool
    /// call (started on InProgress, completed on OutputItemDone) named
    /// "code_interpreter" — the same shape as x_search — so it is no longer
    /// silently dropped from the event stream.
    #[tokio::test]
    async fn code_interpreter_forwards_backend_tool_call() {
        let in_progress = rs::ResponseStreamEvent::ResponseCodeInterpreterCallInProgress(
            rs_types::ResponseCodeInterpreterCallInProgressEvent {
                sequence_number: 0,
                output_index: 0,
                item_id: "ci-1".into(),
            },
        );
        let done = rs::ResponseStreamEvent::ResponseOutputItemDone(
            rs_types::ResponseOutputItemDoneEvent {
                sequence_number: 1,
                output_index: 0,
                item: rs_types::OutputItem::CodeInterpreterCall(
                    rs_types::CodeInterpreterToolCall {
                        code: Some("print(1)".into()),
                        container_id: "cont-1".into(),
                        id: "ci-1".into(),
                        outputs: None,
                        status: rs_types::CodeInterpreterToolCallStatus::Completed,
                    },
                ),
            },
        );
        let raw = stream::iter(vec![Ok(in_progress), Ok(done), Ok(completed_event())]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        assert!(
            events.iter().any(|e| matches!(
                e,
                SamplingEvent::BackendToolCallStarted { call_id, name, .. }
                    if call_id == "ci-1" && name == "code_interpreter"
            )),
            "expected a code_interpreter BackendToolCallStarted, got {events:?}"
        );
        let completed = events.iter().find_map(|e| match e {
            SamplingEvent::BackendToolCallCompleted {
                call_id,
                name,
                result,
                ..
            } if name == "code_interpreter" => Some((call_id.clone(), result.clone())),
            _ => None,
        });
        let (call_id, result) = completed.expect("a code_interpreter BackendToolCallCompleted");
        assert_eq!(call_id, "ci-1");
        let result = result.expect("serialized code-interpreter payload");
        assert_eq!(result["code"], "print(1)");
    }

    #[test]
    fn empty_failed_response_is_not_treated_as_output() {
        let event = rs::ResponseStreamEvent::ResponseFailed(rs_types::ResponseFailedEvent {
            response: failed_response_with_error("boom"),
            sequence_number: 0,
        });
        assert!(!responses_event_may_have_output(&event));
    }

    #[tokio::test]
    async fn display_citation_widgets_are_stripped_from_stream_and_items() {
        use crate::stream::display_citations::{CITATION_DELIMITER, CITATION_START, CITATION_STOP};

        // Matches the Workouts-iOS session log shape for hosted web_search.
        let marker = format!(
            "{CITATION_START}cite{CITATION_DELIMITER}turn1search0\
             {CITATION_DELIMITER}turn7search0{CITATION_STOP}"
        );
        let stream_text = format!("available reports. {marker}\n\n**Validation**");
        let final_text = format!("final answer {marker} end");

        let mut completed = empty_completed_response();
        completed.output = vec![assistant_message_output("msg_1", &final_text)];

        // Split on a char boundary so multi-byte PUA sentinels stay intact.
        let split_at = marker
            .char_indices()
            .nth(marker.chars().count() / 2)
            .map(|(i, _)| i)
            .unwrap_or(marker.len());

        let raw = stream::iter(vec![
            Ok(text_delta_event("available reports. ")),
            // Split the widget across deltas so the stream filter must buffer.
            Ok(text_delta_event(&marker[..split_at])),
            Ok(text_delta_event(&marker[split_at..])),
            Ok(text_delta_event("\n\n**Validation**")),
            Ok(rs::ResponseStreamEvent::ResponseCompleted(
                rs_types::ResponseCompletedEvent {
                    response: completed,
                    sequence_number: 1,
                },
            )),
        ])
        .boxed();

        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let streamed: String = events
            .iter()
            .filter_map(|e| match e {
                SamplingEvent::ChannelToken {
                    channel: SamplingChannel::Text,
                    text,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed, "available reports. \n\n**Validation**");
        assert!(
            !streamed.contains(CITATION_START)
                && !streamed.contains("turn1search0")
                && !streamed.contains("cite"),
            "streamed text must not retain display citation widgets: {streamed:?}"
        );
        // Sanity: the unfiltered stream payload did contain the marker.
        assert!(stream_text.contains("turn1search0"));

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                let assistant = response
                    .assistant()
                    .expect("completed response should have assistant text");
                assert_eq!(assistant.content.as_ref(), "final answer  end");
                assert!(!assistant.content.contains(CITATION_START));
                assert!(!assistant.content.contains("turn1search0"));
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn reasoning_summary_deltas_survive_when_terminal_response_omits_summary() {
        let raw = stream::iter(vec![
            Ok(reasoning_summary_delta_event(0, "First part.")),
            Ok(reasoning_summary_delta_event(1, "Second part.")),
            Ok(completed_event()),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let reasoning_tokens = events
            .iter()
            .filter_map(|event| match event {
                SamplingEvent::ChannelToken {
                    channel: SamplingChannel::Reasoning,
                    text,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        // The display stream separates summary parts with a paragraph break
        // (each part is its own markdown paragraph); stored parts below
        // remain separator-free.
        assert_eq!(reasoning_tokens, vec!["First part.", "\n\nSecond part."]);

        let SamplingEvent::Completed { response, .. } = events.last().unwrap() else {
            panic!("expected completed response, got {:?}", events.last());
        };
        let summary_parts = response.items.iter().find_map(|item| match item {
            ConversationItem::Reasoning(reasoning) => Some(
                reasoning
                    .summary
                    .iter()
                    .map(|part| {
                        let rs::SummaryPart::SummaryText(text) = part;
                        text.text.as_str()
                    })
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        });
        assert_eq!(summary_parts, Some(vec!["First part.", "Second part."]));
    }

    #[tokio::test]
    async fn reasoning_summaries_are_scoped_to_their_output_item_ids() {
        let raw = stream::iter(vec![
            Ok(reasoning_summary_delta_event_for(
                0,
                "reasoning-a",
                0,
                "Summary A",
            )),
            Ok(reasoning_summary_delta_event_for(
                1,
                "reasoning-b",
                0,
                "Summary B",
            )),
            Ok(completed_event_with_output(vec![
                empty_reasoning_output("reasoning-a"),
                empty_reasoning_output("reasoning-b"),
            ])),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let SamplingEvent::Completed { response, .. } = events.last().unwrap() else {
            panic!("expected completed response, got {:?}", events.last());
        };
        let summaries = response
            .items
            .iter()
            .filter_map(|item| match item {
                ConversationItem::Reasoning(reasoning) => Some((
                    reasoning.id.as_str(),
                    reasoning.summary.first().map(|part| {
                        let rs::SummaryPart::SummaryText(text) = part;
                        text.text.as_str()
                    }),
                )),
                _ => None,
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(summaries.get("reasoning-a"), Some(&Some("Summary A")));
        assert_eq!(summaries.get("reasoning-b"), Some(&Some("Summary B")));
    }

    /// Codex emits each summary part as a separate paragraph opening with a
    /// bolded headline. Without a break between parts the concatenated
    /// display stream renders `**A****B**` on one line.
    #[tokio::test]
    async fn done_only_summary_parts_get_paragraph_breaks_on_display_stream() {
        let raw = stream::iter(vec![
            Ok(reasoning_summary_done_event(
                0,
                "reasoning-multi",
                0,
                "**First headline**",
            )),
            Ok(reasoning_summary_done_event(
                0,
                "reasoning-multi",
                1,
                "**Second headline**",
            )),
            Ok(completed_event_with_output(vec![empty_reasoning_output(
                "reasoning-multi",
            )])),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let tokens = events
            .iter()
            .filter_map(|event| match event {
                SamplingEvent::ChannelToken {
                    channel: SamplingChannel::Reasoning,
                    text,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            tokens,
            vec!["**First headline**", "\n\n**Second headline**"]
        );

        // Stored parts stay separator-free: they feed the durable item
        // replayed to the provider, not the display stream.
        let SamplingEvent::Completed { response, .. } = events.last().unwrap() else {
            panic!("expected completed response, got {:?}", events.last());
        };
        let summary_parts = response.items.iter().find_map(|item| match item {
            ConversationItem::Reasoning(reasoning) if reasoning.id == "reasoning-multi" => Some(
                reasoning
                    .summary
                    .iter()
                    .map(|part| {
                        let rs::SummaryPart::SummaryText(text) = part;
                        text.text.as_str()
                    })
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        });
        assert_eq!(
            summary_parts,
            Some(vec!["**First headline**", "**Second headline**"])
        );
    }

    #[tokio::test]
    async fn done_only_reasoning_summary_is_rendered_once_and_persisted() {
        let raw = stream::iter(vec![
            Ok(reasoning_summary_done_event(
                0,
                "reasoning-done",
                0,
                "Done-only summary",
            )),
            Ok(completed_event_with_output(vec![empty_reasoning_output(
                "reasoning-done",
            )])),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let tokens = events
            .iter()
            .filter_map(|event| match event {
                SamplingEvent::ChannelToken {
                    channel: SamplingChannel::Reasoning,
                    text,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(tokens, vec!["Done-only summary"]);

        let SamplingEvent::Completed { response, .. } = events.last().unwrap() else {
            panic!("expected completed response, got {:?}", events.last());
        };
        let summary = response.items.iter().find_map(|item| match item {
            ConversationItem::Reasoning(reasoning) if reasoning.id == "reasoning-done" => {
                reasoning.summary.first().map(|part| {
                    let rs::SummaryPart::SummaryText(text) = part;
                    text.text.as_str()
                })
            }
            _ => None,
        });
        assert_eq!(summary, Some("Done-only summary"));
    }

    #[tokio::test]
    async fn output_item_done_reconstructs_metadata_only_codex_completion() {
        let raw = stream::iter(vec![
            Ok(reasoning_summary_delta_event_for(
                0,
                "reasoning-durable",
                0,
                "Visible summary",
            )),
            Ok(text_delta_event("Durable answer")),
            Ok(output_item_done_event(
                0,
                empty_reasoning_output("reasoning-durable"),
            )),
            Ok(output_item_done_event(
                1,
                assistant_message_output("message-durable", "Durable answer"),
            )),
            Ok(completed_event()),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let streamed = events
            .iter()
            .filter_map(|event| match event {
                SamplingEvent::ChannelToken { channel, text, .. } => {
                    Some((channel.clone(), text.as_str()))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            streamed,
            vec![
                (SamplingChannel::Reasoning, "Visible summary"),
                (SamplingChannel::Text, "Durable answer"),
            ],
            "done items must not emit a second set of live tokens",
        );

        let SamplingEvent::Completed { response, .. } = events.last().unwrap() else {
            panic!("expected completed response, got {:?}", events.last());
        };
        assert_eq!(response.items.len(), 2);
        let ConversationItem::Reasoning(reasoning) = &response.items[0] else {
            panic!("expected durable reasoning item");
        };
        assert_eq!(
            reasoning.encrypted_content.as_deref(),
            Some("encrypted-reasoning-durable")
        );
        let rs::SummaryPart::SummaryText(summary) = &reasoning.summary[0];
        assert_eq!(summary.text, "Visible summary");
        let ConversationItem::Assistant(assistant) = &response.items[1] else {
            panic!("expected durable assistant message");
        };
        assert_eq!(assistant.content.as_ref(), "Durable answer");
    }

    #[tokio::test]
    async fn terminal_output_remains_authoritative_over_done_items() {
        let raw = stream::iter(vec![
            Ok(output_item_done_event(
                0,
                assistant_message_output("message-done", "from done item"),
            )),
            Ok(completed_event_with_output(vec![assistant_message_output(
                "message-terminal",
                "from terminal response",
            )])),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let SamplingEvent::Completed { response, .. } = events.last().unwrap() else {
            panic!("expected completed response, got {:?}", events.last());
        };
        assert_eq!(response.items.len(), 1);
        let ConversationItem::Assistant(assistant) = &response.items[0] else {
            panic!("expected terminal assistant message");
        };
        assert_eq!(assistant.content.as_ref(), "from terminal response");
    }

    #[tokio::test]
    async fn response_failed_yields_failed_500() {
        let failed = rs::ResponseStreamEvent::ResponseFailed(rs_types::ResponseFailedEvent {
            response: failed_response_with_error("boom"),
            sequence_number: 0,
        });
        let raw = stream::iter(vec![Ok(failed)]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        match events.last().unwrap() {
            SamplingEvent::Failed { error, .. } => {
                assert_eq!(error.kind, crate::events::SamplingErrorKind::Api);
                assert_eq!(error.status_code, Some(500));
                assert!(error.message.contains("boom"));
                // The wire code passes through verbatim — dropping it here
                // would disable strip recovery for coded Responses failures.
                assert_eq!(
                    error.error_code,
                    Some(xai_grok_sampling_types::ApiErrorCode::Other(
                        "server_error".into()
                    ))
                );
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    /// A coded `error` event must carry its code into the Failed info —
    /// this is the whole mid-stream strip-recovery chain for the Responses
    /// backend (the synthesized 500 + code classifies as an image error).
    #[tokio::test]
    async fn response_error_event_carries_code_into_failed() {
        let error_event = rs::ResponseStreamEvent::ResponseError(rs_types::ResponseErrorEvent {
            sequence_number: 0,
            code: Some(xai_grok_sampling_types::INVALID_IMAGE_ERROR_CODE.into()),
            message: "could not decode image".into(),
            param: None,
        });
        let raw = stream::iter(vec![Ok(error_event)]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        match events.last().unwrap() {
            SamplingEvent::Failed { error, .. } => {
                assert_eq!(
                    error.error_code,
                    Some(xai_grok_sampling_types::ApiErrorCode::InvalidImage)
                );
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn mid_stream_transport_error_yields_failed() {
        let raw = stream::iter(vec![
            Ok(text_delta_event("hi")),
            Err(SamplingError::EventStreamError("conn reset".into())),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        assert!(
            events
                .iter()
                .any(|e| matches!(e, SamplingEvent::Failed { .. }))
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, SamplingEvent::Completed { .. }))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn idle_timeout_when_stream_stalls() {
        let raw = stream::iter(vec![Ok(text_delta_event("hi"))])
            .chain(stream::pending())
            .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_millis(100),
            None,
        ))
        .await;

        match events.last().unwrap() {
            SamplingEvent::Failed { error, .. } => {
                assert_eq!(error.kind, crate::events::SamplingErrorKind::IdleTimeout);
            }
            other => panic!("expected Failed(IdleTimeout), got {other:?}"),
        }
    }

    #[tokio::test]
    async fn model_metadata_yielded_after_stream_started() {
        let raw = stream::iter(vec![Ok(completed_event())]).boxed();
        let metadata = ResponseModelMetadata {
            context_window: Some(8192),
            ..Default::default()
        };
        let events = collect(stream_responses(
            raw,
            Some(metadata),
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        assert!(matches!(events[0], SamplingEvent::StreamStarted { .. }));
        assert!(matches!(events[1], SamplingEvent::ModelMetadata { .. }));
    }

    #[test]
    fn meaningful_content_classifier_basics() {
        // Text delta with content is meaningful.
        let event = text_delta_event("foo");
        assert!(responses_event_has_meaningful_content(&event));
        // Empty text delta is not.
        let empty = text_delta_event("");
        assert!(!responses_event_has_meaningful_content(&empty));
        // Completed is meaningful (terminal).
        assert!(responses_event_has_meaningful_content(&completed_event()));
    }

    #[test]
    fn output_classifier_covers_non_forwarded_backend_events() {
        let queued = rs::ResponseStreamEvent::ResponseQueued(rs_types::ResponseQueuedEvent {
            sequence_number: 0,
            response: empty_completed_response(),
        });
        assert!(!responses_event_may_have_output(&queued));

        let response_error = rs::ResponseStreamEvent::ResponseError(rs_types::ResponseErrorEvent {
            sequence_number: 1,
            code: Some("server_error".into()),
            message: "failed before output".into(),
            param: None,
        });
        assert!(!responses_event_may_have_output(&response_error));

        let refusal =
            rs::ResponseStreamEvent::ResponseRefusalDelta(rs_types::ResponseRefusalDeltaEvent {
                sequence_number: 1,
                item_id: "item-1".into(),
                output_index: 0,
                content_index: 0,
                delta: "no".into(),
            });
        assert!(responses_event_may_have_output(&refusal));

        let backend_progress = rs::ResponseStreamEvent::ResponseWebSearchCallSearching(
            rs_types::ResponseWebSearchCallSearchingEvent {
                sequence_number: 2,
                output_index: 0,
                item_id: "search-1".into(),
            },
        );
        assert!(responses_event_may_have_output(&backend_progress));
    }

    #[tokio::test]
    async fn tracked_stream_marks_non_forwarded_refusal_as_output() {
        let output_observed = Arc::new(AtomicBool::new(false));
        let refusal =
            rs::ResponseStreamEvent::ResponseRefusalDelta(rs_types::ResponseRefusalDeltaEvent {
                sequence_number: 0,
                item_id: "item-1".into(),
                output_index: 0,
                content_index: 0,
                delta: "no".into(),
            });
        let raw = stream::iter(vec![Ok(refusal), Ok(completed_event())]).boxed();
        let _ = collect(stream_responses_tracked(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            Vec::new(),
            Arc::clone(&output_observed),
            FailedResponseCapture::default(),
            None,
        ))
        .await;

        assert!(output_observed.load(Ordering::Relaxed));
    }

    fn function_call_added_event(
        output_index: u32,
        call_id: &str,
        name: &str,
    ) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseOutputItemAdded(rs_types::ResponseOutputItemAddedEvent {
            sequence_number: 0,
            output_index,
            item: rs_types::OutputItem::FunctionCall(rs_types::FunctionToolCall {
                arguments: String::new(),
                call_id: call_id.into(),
                name: name.into(),
                id: None,
                status: None,
            }),
        })
    }

    fn function_call_args_delta_event(output_index: u32, delta: &str) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseFunctionCallArgumentsDelta(
            rs_types::ResponseFunctionCallArgumentsDeltaEvent {
                sequence_number: 0,
                item_id: format!("item-{output_index}"),
                output_index,
                delta: delta.into(),
            },
        )
    }

    fn custom_tool_call(
        call_id: &str,
        item_id: &str,
        name: &str,
        input: &str,
    ) -> rs_types::CustomToolCall {
        serde_json::from_value(serde_json::json!({
            "call_id": call_id,
            "id": item_id,
            "name": name,
            "input": input,
        }))
        .unwrap()
    }

    fn custom_call_added_event(
        output_index: u32,
        call_id: &str,
        item_id: &str,
        name: &str,
    ) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseOutputItemAdded(rs_types::ResponseOutputItemAddedEvent {
            sequence_number: 0,
            output_index,
            item: rs_types::OutputItem::CustomToolCall(custom_tool_call(
                call_id, item_id, name, "",
            )),
        })
    }

    fn custom_call_added_event_with_input(
        output_index: u32,
        call_id: &str,
        item_id: &str,
        name: &str,
        input: &str,
    ) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseOutputItemAdded(rs_types::ResponseOutputItemAddedEvent {
            sequence_number: 0,
            output_index,
            item: rs_types::OutputItem::CustomToolCall(custom_tool_call(
                call_id, item_id, name, input,
            )),
        })
    }

    fn custom_call_input_delta_event(output_index: u32, delta: &str) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseCustomToolCallInputDelta(
            rs_types::ResponseCustomToolCallInputDeltaEvent {
                sequence_number: 0,
                output_index,
                item_id: format!("ctc_{output_index}"),
                delta: delta.into(),
            },
        )
    }

    fn custom_call_input_done_event(output_index: u32, input: &str) -> rs::ResponseStreamEvent {
        rs::ResponseStreamEvent::ResponseCustomToolCallInputDone(
            rs_types::ResponseCustomToolCallInputDoneEvent {
                sequence_number: 0,
                output_index,
                item_id: format!("ctc_{output_index}"),
                input: input.into(),
            },
        )
    }

    fn completed_event_with_output(output: Vec<rs_types::OutputItem>) -> rs::ResponseStreamEvent {
        let mut response = empty_completed_response();
        response.output = output;
        rs::ResponseStreamEvent::ResponseCompleted(rs_types::ResponseCompletedEvent {
            response,
            sequence_number: 0,
        })
    }

    type Delta = (u32, Option<String>, Option<String>, Option<String>);

    /// Extract all ToolCallDelta events as (tool_index, id, name, arguments_delta).
    fn tool_call_deltas(evs: &[SamplingEvent]) -> Vec<Delta> {
        evs.iter()
            .filter_map(|e| match e {
                SamplingEvent::ToolCallDelta {
                    tool_index,
                    id,
                    name,
                    arguments_delta,
                    ..
                } => Some((
                    *tool_index,
                    id.clone(),
                    name.clone(),
                    arguments_delta.clone(),
                )),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn native_agent_stream_uses_stable_public_ids_and_retains_completed_metadata() {
        for emit_done in [false, true] {
            let mut added = serde_json::json!({
                "type":"function_call", "call_id":"call_native", "name":"send_message",
                "namespace":"functions", "id":"fc_native", "status":"in_progress", "arguments":"",
            });
            let mut completed = added.clone();
            completed["status"] = serde_json::json!("completed");
            completed["encrypted_function_args"] = serde_json::json!([]);
            completed["arguments"] =
                serde_json::json!("{\"target\":\"/root/worker\",\"message\":\"hello\"}");
            xai_grok_sampling_types::conversation::encode_codex_function_call(&mut added);
            xai_grok_sampling_types::conversation::encode_codex_function_call(&mut completed);
            assert_ne!(added["call_id"], completed["call_id"]);
            let completed_item: rs_types::OutputItem =
                serde_json::from_value(completed.clone()).unwrap();
            let mut events = vec![Ok(function_call_added_event(
                0,
                added["call_id"].as_str().unwrap(),
                "send_message",
            ))];
            if emit_done {
                events.push(Ok(output_item_done_event(0, completed_item.clone())));
            }
            events.push(Ok(completed_event_with_output(vec![completed_item])));
            let events = collect(stream_responses(
                stream::iter(events).boxed(),
                None,
                rid(),
                Duration::from_secs(60),
                None,
            ))
            .await;
            let mut observed_ids = Vec::new();
            for event in &events {
                match event {
                    SamplingEvent::ToolCallDelta { id: Some(id), .. }
                    | SamplingEvent::ToolCallArgumentsComplete { id: Some(id), .. } => {
                        observed_ids.push(id.as_str());
                    }
                    _ => {}
                }
            }
            assert!(!observed_ids.is_empty());
            assert!(observed_ids.iter().all(|id| *id == "call_native"));
            let SamplingEvent::Completed { response, .. } = events.last().unwrap() else {
                panic!("expected completion");
            };
            let ConversationItem::Assistant(assistant) = response.items.last().unwrap() else {
                panic!("expected assistant tool call");
            };
            let call = &assistant.tool_calls[0];
            assert_eq!(call.call_id(), "call_native");
            assert_eq!(call.id.as_ref(), completed["call_id"].as_str().unwrap());
            assert_eq!(
                call.arguments.as_ref(),
                completed["arguments"].as_str().unwrap()
            );
        }
    }

    #[tokio::test]
    async fn output_item_done_preserves_complete_codex_function_call() {
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(function_call_added_event(0, "call_complete", "do_thing")),
            Ok(function_call_args_delta_event(0, "{\"x\":")),
            Ok(function_call_args_delta_event(0, "1}")),
            Ok(output_item_done_event(
                0,
                rs_types::OutputItem::FunctionCall(rs_types::FunctionToolCall {
                    arguments: "{\"x\":1}".into(),
                    call_id: "call_complete".into(),
                    name: "do_thing".into(),
                    id: Some("fc_complete".into()),
                    status: Some(rs_types::OutputStatus::Completed),
                }),
            )),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        assert_eq!(tool_call_deltas(&evs).len(), 3);
        let SamplingEvent::Completed { response, .. } = evs.last().unwrap() else {
            panic!("expected completed response");
        };
        assert_eq!(response.stop_reason, Some(StopReason::ToolCalls));
        let ConversationItem::Assistant(assistant) = response.items.last().unwrap() else {
            panic!("expected trailing assistant");
        };
        let call = assistant
            .tool_calls
            .first()
            .expect("complete function call");
        assert_eq!(call.call_id(), "call_complete");
        assert_eq!(call.name, "do_thing");
        assert_eq!(call.arguments.as_ref(), "{\"x\":1}");
    }

    #[tokio::test]
    async fn function_call_emits_initial_id_name_then_arg_deltas() {
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(function_call_added_event(0, "call_xyz", "do_thing")),
            Ok(function_call_args_delta_event(0, "{\"x\":")),
            Ok(function_call_args_delta_event(0, "1}")),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;
        let deltas = tool_call_deltas(&evs);

        assert_eq!(deltas.len(), 3);
        assert_eq!(deltas[0].0, 0);
        assert_eq!(deltas[0].1.as_deref(), Some("call_xyz"));
        assert_eq!(deltas[0].2.as_deref(), Some("do_thing"));
        assert_eq!(deltas[0].3, None);
        assert_eq!(deltas[1].0, 0);
        assert_eq!(deltas[1].1, None);
        assert_eq!(deltas[1].2, None);
        assert_eq!(deltas[1].3.as_deref(), Some("{\"x\":"));
        assert_eq!(deltas[2].3.as_deref(), Some("1}"));
    }

    #[tokio::test]
    async fn function_call_args_delta_without_added_event_is_dropped() {
        // ArgumentsDelta with no preceding OutputItemAdded has no
        // output_index → tool_index mapping; drop silently.
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(function_call_args_delta_event(7, "{\"oops\":1}")),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;
        assert_eq!(tool_call_deltas(&evs).len(), 0);
    }

    #[tokio::test]
    async fn client_custom_call_streams_raw_input_and_completes_as_tool_call() {
        let final_call =
            custom_tool_call("call_code", "ctc_code", "code", "const answer = 40 + 2;");
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(custom_call_added_event(0, "call_code", "ctc_code", "code")),
            Ok(custom_call_input_delta_event(0, "const answer = ")),
            Ok(custom_call_input_delta_event(0, "40 + 2;")),
            Ok(custom_call_input_done_event(0, "const answer = 40 + 2;")),
            Ok(completed_event_with_output(vec![
                rs_types::OutputItem::CustomToolCall(final_call),
            ])),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["code".into()],
        ))
        .await;

        let deltas = tool_call_deltas(&evs);
        assert_eq!(deltas.len(), 3);
        assert_eq!(deltas[0].1.as_deref(), Some("call_code"));
        assert_eq!(deltas[0].2.as_deref(), Some("code"));
        assert_eq!(deltas[0].3, None);
        assert_eq!(deltas[1].3.as_deref(), Some("const answer = "));
        assert_eq!(deltas[2].3.as_deref(), Some("40 + 2;"));
        assert!(!evs.iter().any(|event| matches!(
            event,
            SamplingEvent::BackendToolCallStarted { .. }
                | SamplingEvent::BackendToolCallCompleted { .. }
        )));

        let SamplingEvent::Completed { response, .. } = evs.last().unwrap() else {
            panic!("expected completed response");
        };
        assert_eq!(response.stop_reason, Some(StopReason::ToolCalls));
        let ConversationItem::Assistant(assistant) = response.items.last().unwrap() else {
            panic!("expected trailing assistant");
        };
        let call = assistant.tool_calls.first().expect("custom tool call");
        assert!(call.is_custom());
        assert_eq!(call.call_id(), "call_code");
        assert_eq!(call.custom_item_id(), Some("ctc_code"));
        assert_eq!(call.custom_input(), Some("const answer = 40 + 2;"));
    }

    #[tokio::test]
    async fn client_custom_input_is_not_duplicated_after_added_and_delta_events() {
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(custom_call_added_event_with_input(
                0,
                "call_code",
                "ctc_code",
                "code",
                "const answer = ",
            )),
            Ok(custom_call_input_delta_event(0, "40 + 2;")),
            Ok(custom_call_input_done_event(0, "const answer = 40 + 2;")),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["code".into()],
        ))
        .await;

        let streamed_input: String = tool_call_deltas(&evs)
            .into_iter()
            .filter_map(|(_, _, _, delta)| delta)
            .collect();
        assert_eq!(streamed_input, "const answer = 40 + 2;");
    }

    #[tokio::test]
    async fn undeclared_custom_call_remains_backend_xsearch() {
        let final_call = custom_tool_call(
            "call_search",
            "ctc_search",
            "x_keyword_search",
            "custom tools",
        );
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(custom_call_added_event(
                0,
                "call_search",
                "ctc_search",
                "x_keyword_search",
            )),
            Ok(custom_call_input_done_event(0, "custom tools")),
            Ok(rs::ResponseStreamEvent::ResponseOutputItemDone(
                rs_types::ResponseOutputItemDoneEvent {
                    sequence_number: 0,
                    output_index: 0,
                    item: rs_types::OutputItem::CustomToolCall(final_call.clone()),
                },
            )),
            Ok(completed_event_with_output(vec![
                rs_types::OutputItem::CustomToolCall(final_call),
            ])),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["code".into()],
        ))
        .await;

        assert!(tool_call_deltas(&evs).is_empty());
        assert_eq!(
            evs.iter()
                .filter(|event| matches!(
                    event,
                    SamplingEvent::BackendToolCallStarted { name, .. } if name == "x_search"
                ))
                .count(),
            1,
            "output-item and input-done frames must share one hosted-tool lifecycle",
        );
        assert!(evs.iter().any(|event| matches!(
            event,
            SamplingEvent::BackendToolCallCompleted { name, .. } if name == "x_search"
        )));
        let SamplingEvent::Completed { response, .. } = evs.last().unwrap() else {
            panic!("expected completed response");
        };
        assert_eq!(response.stop_reason, Some(StopReason::Stop));
        assert!(matches!(
            &response.items[0],
            ConversationItem::BackendToolCall(_)
        ));
    }

    #[tokio::test]
    async fn normalized_xsearch_item_needs_no_custom_input_event_for_lifecycle() {
        let final_call = custom_tool_call(
            "xs_123",
            "xs_123",
            "x_search",
            r#"{"query":"current xAI news"}"#,
        );
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(custom_call_added_event(0, "xs_123", "xs_123", "x_search")),
            Ok(rs::ResponseStreamEvent::ResponseOutputItemDone(
                rs_types::ResponseOutputItemDoneEvent {
                    sequence_number: 1,
                    output_index: 0,
                    item: rs_types::OutputItem::CustomToolCall(final_call.clone()),
                },
            )),
            Ok(completed_event_with_output(vec![
                rs_types::OutputItem::CustomToolCall(final_call),
            ])),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["code".into()],
        ))
        .await;

        assert_eq!(
            evs.iter()
                .filter(|event| matches!(
                    event,
                    SamplingEvent::BackendToolCallStarted { name, .. } if name == "x_search"
                ))
                .count(),
            1,
        );
        assert_eq!(
            evs.iter()
                .filter(|event| matches!(
                    event,
                    SamplingEvent::BackendToolCallCompleted { name, .. } if name == "x_search"
                ))
                .count(),
            1,
        );
    }

    #[tokio::test]
    async fn multiple_function_calls_get_distinct_tool_indices() {
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(function_call_added_event(0, "call_a", "tool_a")),
            Ok(function_call_added_event(1, "call_b", "tool_b")),
            Ok(function_call_args_delta_event(0, "a-args")),
            Ok(function_call_args_delta_event(1, "b-args")),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;
        let deltas = tool_call_deltas(&evs);

        assert_eq!(deltas.len(), 4);
        assert_eq!(deltas[0].0, 0);
        assert_eq!(deltas[0].1.as_deref(), Some("call_a"));
        assert_eq!(deltas[1].0, 1);
        assert_eq!(deltas[1].1.as_deref(), Some("call_b"));
        assert_eq!(deltas[2].0, 0);
        assert_eq!(deltas[2].3.as_deref(), Some("a-args"));
        assert_eq!(deltas[3].0, 1);
        assert_eq!(deltas[3].3.as_deref(), Some("b-args"));
    }

    #[tokio::test]
    async fn doom_loop_collector_signals_land_on_completed_response() {
        use xai_grok_sampling_types::doom_loop::{
            DOOM_LOOP_CHECK_EVENT_TYPE, SAMPLE_CHECK_EVENT_DATA,
        };
        let collector = crate::doom_loop::DoomLoopSignalCollector::default();
        assert!(collector.absorb(DOOM_LOOP_CHECK_EVENT_TYPE, SAMPLE_CHECK_EVENT_DATA));
        let raw = stream::iter(vec![Ok(text_delta_event("hello")), Ok(completed_event())]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            Some(collector),
        ))
        .await;

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert_eq!(response.doom_loop_signals.len(), 1);
                assert_eq!(
                    response.doom_loop_signals[0].raw,
                    "tail_repetition:4@response"
                );
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    /// An armed collector holding a confident signal aborts the attempt with
    /// a retryable doom-loop failure; disarmed, the same stream completes and
    /// the signals ride the response instead.
    #[tokio::test]
    async fn confident_signal_aborts_stream_unless_disarmed() {
        let confident = r#"{"type":"response.doom_loop_check","doom_loop_check":{"triggers":["tail_repetition:8@thinking","exact_repetition:42x3@thinking"]}}"#;

        let collector = crate::doom_loop::DoomLoopSignalCollector::default();
        assert!(collector.absorb("response.doom_loop_check", confident));
        let raw = stream::iter(vec![Ok(text_delta_event("hi")), Ok(completed_event())]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            Some(collector),
        ))
        .await;
        assert!(matches!(
            events.get(events.len().saturating_sub(2)),
            Some(SamplingEvent::DoomLoopSignals { triggers, .. })
                if triggers == &[
                    "tail_repetition:8@thinking".to_string(),
                    "exact_repetition:42x3@thinking".to_string(),
                ]
        ));
        match events.last().unwrap() {
            SamplingEvent::Failed { error, .. } => {
                assert_eq!(
                    error.kind,
                    crate::events::SamplingErrorKind::DoomLoopDetected
                );
                assert!(error.is_retryable);
                assert_eq!(
                    error.doom_loop_triggers.as_deref(),
                    Some(&["tail_repetition:8@thinking".to_string()][..])
                );
            }
            other => panic!("expected Failed(DoomLoopDetected), got {other:?}"),
        }
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, SamplingEvent::Completed { .. }))
        );

        let collector = crate::doom_loop::DoomLoopSignalCollector::default();
        assert!(collector.absorb("response.doom_loop_check", confident));
        collector.disarm_abort();
        let raw = stream::iter(vec![Ok(text_delta_event("hi")), Ok(completed_event())]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            Some(collector),
        ))
        .await;
        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert_eq!(response.doom_loop_signals.len(), 2);
            }
            other => panic!("expected Completed after disarm, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn doom_loop_signals_empty_without_collector_or_triggers() {
        let raw = stream::iter(vec![Ok(completed_event())]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;
        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert!(response.doom_loop_signals.is_empty());
            }
            other => panic!("expected Completed, got {other:?}"),
        }

        // A collector that never saw a trigger also leaves the field empty.
        let raw = stream::iter(vec![Ok(completed_event())]).boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            Some(crate::doom_loop::DoomLoopSignalCollector::default()),
        ))
        .await;
        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert!(response.doom_loop_signals.is_empty());
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    type Complete = (u32, Option<String>, Option<String>);

    /// Extract ToolCallArgumentsComplete events as
    /// (tool_index, id, name) with their stream position.
    fn tool_call_completes(evs: &[SamplingEvent]) -> Vec<Complete> {
        evs.iter()
            .filter_map(|e| match e {
                SamplingEvent::ToolCallArgumentsComplete {
                    tool_index,
                    id,
                    name,
                    ..
                } => Some((*tool_index, id.clone(), name.clone())),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn function_call_arguments_complete_emitted_once_after_deltas() {
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(function_call_added_event(0, "call_1", "do_thing")),
            Ok(function_call_args_delta_event(0, "{\"x\":")),
            Ok(function_call_args_delta_event(0, "1}")),
            Ok(rs::ResponseStreamEvent::ResponseFunctionCallArgumentsDone(
                rs_types::ResponseFunctionCallArgumentsDoneEvent {
                    sequence_number: 0,
                    item_id: "item-0".into(),
                    output_index: 0,
                    name: Some("do_thing".into()),
                    arguments: "{\"x\":1}".into(),
                },
            )),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        assert!(evs.iter().all(|event| event.request_id() == &rid()));
        let completes = tool_call_completes(&evs);
        assert_eq!(completes.len(), 1, "exactly one completion per call");
        assert_eq!(completes[0].0, 0);
        assert_eq!(completes[0].2.as_deref(), Some("do_thing"));
        // The completion lands after the last delta and before Completed.
        let last_delta = evs
            .iter()
            .position(|e| matches!(e, SamplingEvent::ToolCallDelta { .. }))
            .expect("deltas present");
        let complete_pos = evs
            .iter()
            .position(|e| matches!(e, SamplingEvent::ToolCallArgumentsComplete { .. }))
            .unwrap();
        let completed_pos = evs
            .iter()
            .position(|e| matches!(e, SamplingEvent::Completed { .. }))
            .unwrap();
        assert!(last_delta < complete_pos && complete_pos < completed_pos);
    }

    #[tokio::test]
    async fn custom_tool_input_complete_emitted_once_at_input_done() {
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(custom_call_added_event(0, "call_c1", "ctc_0", "exec")),
            Ok(custom_call_input_delta_event(0, "console.log(")),
            Ok(custom_call_input_delta_event(0, "\"hi\")")),
            Ok(custom_call_input_done_event(0, "console.log(\"hi\")")),
            Ok(output_item_done_event(
                0,
                rs_types::OutputItem::CustomToolCall(custom_tool_call(
                    "call_c1",
                    "ctc_0",
                    "exec",
                    "console.log(\"hi\")",
                )),
            )),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["exec".into()],
        ))
        .await;

        assert!(evs.iter().all(|event| event.request_id() == &rid()));
        // Item-done arrives after input-done but must not duplicate the
        // completion signal.
        let completes = tool_call_completes(&evs);
        assert_eq!(completes.len(), 1);
        assert_eq!(completes[0].0, 0);
    }

    #[tokio::test]
    async fn custom_call_added_with_full_input_completes_at_item_done() {
        // Non-streaming deployment: the full input rides OutputItemAdded and
        // no input delta/done events follow. The item-done backstop must
        // deliver exactly one completion without re-sending the bytes.
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(custom_call_added_event_with_input(
                0,
                "call_c2",
                "ctc_0",
                "exec",
                "return store.k",
            )),
            Ok(output_item_done_event(
                0,
                rs_types::OutputItem::CustomToolCall(custom_tool_call(
                    "call_c2",
                    "ctc_0",
                    "exec",
                    "return store.k",
                )),
            )),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["exec".into()],
        ))
        .await;

        let deltas = tool_call_deltas(&evs);
        // Only the initial added-time delta carries the input.
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].3.as_deref(), Some("return store.k"));

        let completes = tool_call_completes(&evs);
        assert_eq!(completes.len(), 1);
        assert_eq!(completes[0].1.as_deref(), Some("call_c2"));
        assert_eq!(completes[0].2.as_deref(), Some("exec"));
    }

    #[tokio::test]
    async fn function_call_done_without_deltas_sends_full_arguments_first() {
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(function_call_added_event(0, "call_ns", "do_thing")),
            Ok(rs::ResponseStreamEvent::ResponseFunctionCallArgumentsDone(
                rs_types::ResponseFunctionCallArgumentsDoneEvent {
                    sequence_number: 0,
                    item_id: "item-0".into(),
                    output_index: 0,
                    name: None,
                    arguments: "{\"a\":2}".into(),
                },
            )),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        // Catch-up delta precedes the completion so fragment accumulators are
        // complete when it fires.
        let deltas = tool_call_deltas(&evs);
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[1].3.as_deref(), Some("{\"a\":2}"));
        assert_eq!(tool_call_completes(&evs).len(), 1);
    }

    #[tokio::test]
    async fn duplicate_function_call_done_events_emit_single_completion() {
        let done = || {
            rs::ResponseStreamEvent::ResponseFunctionCallArgumentsDone(
                rs_types::ResponseFunctionCallArgumentsDoneEvent {
                    sequence_number: 0,
                    item_id: "item-0".into(),
                    output_index: 0,
                    name: Some("do_thing".into()),
                    arguments: "{}".into(),
                },
            )
        };
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(function_call_added_event(0, "call_dup", "do_thing")),
            Ok(done()),
            Ok(done()),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;
        assert_eq!(tool_call_completes(&evs).len(), 1);
    }

    #[tokio::test]
    async fn two_function_calls_complete_independently() {
        let events: Vec<Result<rs::ResponseStreamEvent, SamplingError>> = vec![
            Ok(function_call_added_event(0, "call_a", "first")),
            Ok(function_call_args_delta_event(0, "{}")),
            Ok(function_call_added_event(1, "call_b", "second")),
            Ok(function_call_args_delta_event(1, "{}")),
            Ok(rs::ResponseStreamEvent::ResponseFunctionCallArgumentsDone(
                rs_types::ResponseFunctionCallArgumentsDoneEvent {
                    sequence_number: 0,
                    item_id: "item-1".into(),
                    output_index: 1,
                    name: Some("second".into()),
                    arguments: "{}".into(),
                },
            )),
            Ok(rs::ResponseStreamEvent::ResponseFunctionCallArgumentsDone(
                rs_types::ResponseFunctionCallArgumentsDoneEvent {
                    sequence_number: 1,
                    item_id: "item-0".into(),
                    output_index: 0,
                    name: Some("first".into()),
                    arguments: "{}".into(),
                },
            )),
            Ok(completed_event()),
        ];
        let raw = stream::iter(events).boxed();
        let evs = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let mut indexes: Vec<u32> = tool_call_completes(&evs)
            .into_iter()
            .map(|(index, _, _)| index)
            .collect();
        indexes.sort_unstable();
        assert_eq!(indexes, vec![0, 1]);
    }

    #[tokio::test]
    async fn function_done_appends_only_missing_authoritative_suffix() {
        let raw = stream::iter(vec![
            Ok(function_call_added_event(0, "call_exec", "exec")),
            Ok(function_call_args_delta_event(0, "{\"source\":")),
            Ok(rs::ResponseStreamEvent::ResponseFunctionCallArgumentsDone(
                rs_types::ResponseFunctionCallArgumentsDoneEvent {
                    sequence_number: 0,
                    item_id: "item-0".into(),
                    output_index: 0,
                    name: Some("exec".into()),
                    arguments: "{\"source\":\"return 1\"}".into(),
                },
            )),
            Ok(completed_event()),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let fragments: Vec<_> = tool_call_deltas(&events)
            .into_iter()
            .filter_map(|(_, _, _, arguments)| arguments)
            .collect();
        assert_eq!(fragments, ["{\"source\":", "\"return 1\"}"]);
        assert_eq!(tool_call_completes(&events).len(), 1);
    }

    #[tokio::test]
    async fn function_initial_arguments_are_streamed_before_remaining_fragments() {
        let added = rs::ResponseStreamEvent::ResponseOutputItemAdded(
            rs_types::ResponseOutputItemAddedEvent {
                sequence_number: 0,
                output_index: 0,
                item: rs_types::OutputItem::FunctionCall(rs_types::FunctionToolCall {
                    arguments: "{\"source\":".into(),
                    call_id: "call_exec".into(),
                    name: "exec".into(),
                    id: None,
                    status: None,
                }),
            },
        );
        let raw = stream::iter(vec![
            Ok(added),
            Ok(function_call_args_delta_event(0, "\"return 1\"}")),
            Ok(rs::ResponseStreamEvent::ResponseFunctionCallArgumentsDone(
                rs_types::ResponseFunctionCallArgumentsDoneEvent {
                    sequence_number: 0,
                    item_id: "item-0".into(),
                    output_index: 0,
                    name: Some("exec".into()),
                    arguments: "{\"source\":\"return 1\"}".into(),
                },
            )),
            Ok(completed_event()),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let deltas = tool_call_deltas(&events);
        assert_eq!(deltas[0].1.as_deref(), Some("call_exec"));
        assert_eq!(deltas[0].3.as_deref(), Some("{\"source\":"));
        assert_eq!(deltas[1].3.as_deref(), Some("\"return 1\"}"));
        assert_eq!(deltas.len(), 2);
    }

    #[tokio::test]
    async fn duplicate_custom_done_and_late_delta_never_follow_completion() {
        let raw = stream::iter(vec![
            Ok(custom_call_added_event(0, "call_exec", "ctc_0", "exec")),
            Ok(custom_call_input_done_event(0, "return 1")),
            Ok(custom_call_input_done_event(0, "return 1")),
            Ok(custom_call_input_delta_event(0, ";late()")),
            Ok(completed_event()),
        ])
        .boxed();
        let events = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["exec".into()],
        ))
        .await;

        let fragments: Vec<_> = tool_call_deltas(&events)
            .into_iter()
            .filter_map(|(_, _, _, arguments)| arguments)
            .collect();
        assert_eq!(fragments, ["return 1"]);
        assert_eq!(tool_call_completes(&events).len(), 1);
    }

    #[tokio::test]
    async fn custom_done_appends_missing_authoritative_suffix() {
        let raw = stream::iter(vec![
            Ok(custom_call_added_event(0, "call_exec", "ctc_0", "exec")),
            Ok(custom_call_input_delta_event(0, "return ")),
            Ok(custom_call_input_done_event(0, "return 42")),
            Ok(completed_event()),
        ])
        .boxed();
        let events = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["exec".into()],
        ))
        .await;

        let fragments: Vec<_> = tool_call_deltas(&events)
            .into_iter()
            .filter_map(|(_, _, _, arguments)| arguments)
            .collect();
        assert_eq!(fragments, ["return ", "42"]);
        assert_eq!(tool_call_completes(&events).len(), 1);
    }

    #[tokio::test]
    async fn terminal_response_finalizes_function_without_item_done() {
        let output = rs_types::OutputItem::FunctionCall(rs_types::FunctionToolCall {
            arguments: "{\"source\":\"return 1\"}".into(),
            call_id: "call_exec".into(),
            name: "exec".into(),
            id: None,
            status: None,
        });
        let raw = stream::iter(vec![
            Ok(function_call_added_event(0, "call_exec", "exec")),
            Ok(function_call_args_delta_event(0, "{\"source\":")),
            Ok(completed_event_with_output(vec![output])),
        ])
        .boxed();
        let events = collect(stream_responses(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
        ))
        .await;

        let fragments: Vec<_> = tool_call_deltas(&events)
            .into_iter()
            .filter_map(|(_, _, _, arguments)| arguments)
            .collect();
        assert_eq!(fragments, ["{\"source\":", "\"return 1\"}"]);
        assert_eq!(
            tool_call_completes(&events),
            [(0, Some("call_exec".into()), Some("exec".into()))]
        );
        assert!(matches!(
            events.last(),
            Some(SamplingEvent::Completed { .. })
        ));
    }

    #[tokio::test]
    async fn terminal_response_finalizes_custom_exec_without_item_done() {
        let output = rs_types::OutputItem::CustomToolCall(custom_tool_call(
            "call_exec",
            "ctc_0",
            "exec",
            "return 42",
        ));
        let raw = stream::iter(vec![
            Ok(custom_call_added_event(0, "call_exec", "ctc_0", "exec")),
            Ok(custom_call_input_delta_event(0, "return ")),
            Ok(completed_event_with_output(vec![output])),
        ])
        .boxed();
        let events = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["exec".into()],
        ))
        .await;

        let fragments: Vec<_> = tool_call_deltas(&events)
            .into_iter()
            .filter_map(|(_, _, _, arguments)| arguments)
            .collect();
        assert_eq!(fragments, ["return ", "42"]);
        assert_eq!(
            tool_call_completes(&events),
            [(0, Some("call_exec".into()), Some("exec".into()))]
        );
    }

    #[tokio::test]
    async fn empty_custom_exec_input_completes_once_without_synthetic_delta() {
        let raw = stream::iter(vec![
            Ok(custom_call_added_event(0, "call_exec", "ctc_0", "exec")),
            Ok(custom_call_input_done_event(0, "")),
            Ok(custom_call_input_done_event(0, "")),
            Ok(completed_event()),
        ])
        .boxed();
        let events = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["exec".into()],
        ))
        .await;

        assert_eq!(tool_call_deltas(&events).len(), 1);
        assert_eq!(tool_call_completes(&events).len(), 1);
    }

    #[tokio::test]
    async fn interrupted_custom_exec_never_emits_arguments_completion() {
        let raw = stream::iter(vec![
            Ok(custom_call_added_event(0, "call_exec", "ctc_0", "exec")),
            Ok(custom_call_input_delta_event(0, "await tools.run(")),
            Err(SamplingError::EventStreamError("connection closed".into())),
        ])
        .boxed();
        let events = collect(stream_responses_with_client_custom_tools(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
            None,
            vec!["exec".into()],
        ))
        .await;

        assert!(tool_call_completes(&events).is_empty());
        assert!(matches!(events.last(), Some(SamplingEvent::Failed { .. })));
    }
}
