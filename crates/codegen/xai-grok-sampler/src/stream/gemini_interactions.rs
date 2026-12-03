//! Layer-2 stream transform for Google Gemini Interactions API (`POST /{api_version}/interactions`).
//!
//! Consumes a raw [`InteractionSseEvent`] stream and produces [`SamplingEvent`]s. Pure: no I/O.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::stream::{BoxStream, Stream};

use xai_grok_sampling_types::gemini_interactions::{
    InteractionSseEvent, InteractionStatus, InteractionUsage, Step, StepDeltaData,
};
use xai_grok_sampling_types::{
    ApiErrorCode, AssistantItem, ConversationItem, ConversationResponse, ResponseModelMetadata,
    SamplingError, StopReason, TokenUsage, ToolCall, rs,
};

use crate::events::{SamplingChannel, SamplingErrorInfo, SamplingEvent};
use crate::metrics::InferenceLatencyStats;
use crate::types::RequestId;

#[derive(Default)]
struct PendingThought {
    summary: String,
    signature: Option<String>,
}

struct PendingFunctionCall {
    tool_index: u32,
    id: String,
    name: String,
    arguments_buf: String,
    emitted_any_args: bool,
    /// Signature carried on the `function_call` step itself (provider-tagged).
    thought_signature: Option<String>,
}

fn apply_usage(target: &mut InteractionUsage, incoming: &InteractionUsage) {
    if incoming.total_input_tokens.is_some() {
        target.total_input_tokens = incoming.total_input_tokens;
    }
    if incoming.initial_input_tokens.is_some() {
        target.initial_input_tokens = incoming.initial_input_tokens;
    }
    if incoming.total_cached_tokens.is_some() {
        target.total_cached_tokens = incoming.total_cached_tokens;
    }
    if incoming.total_output_tokens.is_some() {
        target.total_output_tokens = incoming.total_output_tokens;
    }
    if incoming.total_tool_use_tokens.is_some() {
        target.total_tool_use_tokens = incoming.total_tool_use_tokens;
    }
    if incoming.total_thought_tokens.is_some() {
        target.total_thought_tokens = incoming.total_thought_tokens;
    }
    if incoming.total_tokens.is_some() {
        target.total_tokens = incoming.total_tokens;
    }
}

/// Transform a raw Gemini Interactions API SSE stream into [`SamplingEvent`]s.
///
/// Thought signatures are dropped because the originating provider is unknown;
/// production callers use [`stream_gemini_interactions_for_provider`].
pub fn stream_gemini_interactions<'a>(
    raw_stream: BoxStream<'a, Result<InteractionSseEvent, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    stream_gemini_interactions_for_provider(
        raw_stream,
        model_metadata,
        request_id,
        idle_timeout,
        None,
    )
}

/// [`stream_gemini_interactions`] that keeps thought signatures, scoped to
/// `signature_origin` so they can only be replayed to the same provider.
pub fn stream_gemini_interactions_for_provider<'a>(
    raw_stream: BoxStream<'a, Result<InteractionSseEvent, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
    signature_origin: Option<xai_grok_sampling_types::ModelProvider>,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    async_stream::stream! {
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

        let mut interaction_id: Option<String> = None;
        let mut final_model: Option<String> = None;
        let mut final_status: Option<InteractionStatus> = None;
        let mut final_usage: InteractionUsage = InteractionUsage::default();

        let mut assistant_text = String::new();
        let mut pending_thoughts: BTreeMap<u32, PendingThought> = BTreeMap::new();
        let mut completed_thoughts: Vec<PendingThought> = Vec::new();
        let mut pending_calls: BTreeMap<u32, PendingFunctionCall> = BTreeMap::new();
        let mut assistant_tool_calls: BTreeMap<u32, ToolCall> = BTreeMap::new();
        let mut next_tool_index: u32 = 0;

        let mut chunk_index: u64 = 0;
        let mut message_chunk_count: u64 = 0;
        let mut first_token_emitted = false;
        let mut response_started_emitted = false;

        let mut stream = raw_stream;
        loop {
            let chunk_result = match tokio::time::timeout(idle_timeout, stream.next()).await {
                Ok(Some(res)) => res,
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

            let event = match chunk_result {
                Ok(event) => event,
                Err(err) => {
                    yield SamplingEvent::Failed {
                        request_id: request_id.clone(),
                        error: SamplingErrorInfo::from(&err),
                    };
                    return;
                }
            };

            chunk_timestamps.push(Instant::now());

            match event {
                InteractionSseEvent::InteractionCreated { interaction, .. } => {
                    if interaction_id.is_none() {
                        interaction_id = interaction.id.clone();
                    }
                    if final_model.is_none() {
                        final_model = interaction.model.clone();
                    }
                    if let Some(status) = interaction.status {
                        final_status = Some(status);
                    }
                    if let Some(usage) = &interaction.usage {
                        apply_usage(&mut final_usage, usage);
                    }
                    if !response_started_emitted {
                        response_started_emitted = true;
                        yield SamplingEvent::ResponseStarted {
                            request_id: request_id.clone(),
                            message_id: interaction_id
                                .clone()
                                .unwrap_or_else(|| format!("gemini-interactions-{}", request_id.as_str())),
                            model: final_model.clone().unwrap_or_default(),
                            input_tokens: u64::from(final_usage.total_input_tokens.unwrap_or(0)),
                            cache_read_input_tokens: u64::from(
                                final_usage.total_cached_tokens.unwrap_or(0),
                            ),
                            cache_creation_input_tokens: 0,
                        };
                    }
                }
                InteractionSseEvent::InteractionStatusUpdate {
                    interaction_id: id,
                    status,
                    usage,
                    ..
                } => {
                    if interaction_id.is_none() {
                        interaction_id = id;
                    }
                    final_status = Some(status);
                    if let Some(usage) = &usage {
                        apply_usage(&mut final_usage, usage);
                    }
                }
                InteractionSseEvent::StepStart { index, step, .. } => {
                    if !response_started_emitted {
                        response_started_emitted = true;
                        yield SamplingEvent::ResponseStarted {
                            request_id: request_id.clone(),
                            message_id: interaction_id
                                .clone()
                                .unwrap_or_else(|| format!("gemini-interactions-{}", request_id.as_str())),
                            model: final_model.clone().unwrap_or_default(),
                            input_tokens: u64::from(final_usage.total_input_tokens.unwrap_or(0)),
                            cache_read_input_tokens: u64::from(
                                final_usage.total_cached_tokens.unwrap_or(0),
                            ),
                            cache_creation_input_tokens: 0,
                        };
                    }
                    match step {
                        Step::Thought { signature, summary } => {
                            let mut pending = PendingThought {
                                summary: String::new(),
                                signature: signature.filter(|s| !s.is_empty()),
                            };
                            if let Some(parts) = summary {
                                for part in parts {
                                    if let Some(text) = part.as_text()
                                        && !text.is_empty()
                                    {
                                        pending.summary.push_str(text);
                                        if !first_token_emitted {
                                            first_token_emitted = true;
                                            yield SamplingEvent::FirstToken {
                                                request_id: request_id.clone(),
                                            };
                                        }
                                        chunk_index += 1;
                                        yield SamplingEvent::ChannelToken {
                                            request_id: request_id.clone(),
                                            channel: SamplingChannel::Reasoning,
                                            text: text.to_owned(),
                                            chunk_index,
                                        };
                                    }
                                }
                            }
                            pending_thoughts.insert(index, pending);
                        }
                        Step::ModelOutput { content } => {
                            for part in content {
                                if let Some(text) = part.as_text()
                                    && !text.is_empty()
                                {
                                    assistant_text.push_str(text);
                                    if !first_token_emitted {
                                        first_token_emitted = true;
                                        yield SamplingEvent::FirstToken {
                                            request_id: request_id.clone(),
                                        };
                                    }
                                    chunk_index += 1;
                                    message_chunk_count += 1;
                                    yield SamplingEvent::ChannelToken {
                                        request_id: request_id.clone(),
                                        channel: SamplingChannel::Text,
                                        text: text.to_owned(),
                                        chunk_index,
                                    };
                                }
                            }
                        }
                        Step::FunctionCall {
                            id,
                            name,
                            arguments,
                            signature,
                        } => {
                            let tool_idx = next_tool_index;
                            next_tool_index += 1;
                            let call_id = if id.is_empty() {
                                format!("call_{tool_idx}_{name}")
                            } else {
                                id
                            };
                            let initial_args = arguments
                                .as_object()
                                .filter(|obj| !obj.is_empty())
                                .and_then(|_| serde_json::to_string(&arguments).ok());
                            let (arguments_buf, emitted_any_args, initial_delta) =
                                match initial_args {
                                    Some(args) => (args.clone(), true, Some(args)),
                                    None => (String::new(), false, None),
                                };
                            yield SamplingEvent::ToolCallDelta {
                                request_id: request_id.clone(),
                                tool_index: tool_idx,
                                id: Some(call_id.clone()),
                                name: Some(name.clone()),
                                arguments_delta: initial_delta,
                            };
                            pending_calls.insert(
                                index,
                                PendingFunctionCall {
                                    tool_index: tool_idx,
                                    id: call_id,
                                    name,
                                    arguments_buf,
                                    emitted_any_args,
                                    thought_signature: signature
                                        .filter(|sig| !sig.is_empty())
                                        .and_then(|sig| {
                                            signature_origin.map(|origin| {
                                                xai_grok_sampling_types::encode_thought_signature(
                                                    origin, &sig,
                                                )
                                            })
                                        }),
                                },
                            );
                        }
                        _ => {}
                    }
                }
                InteractionSseEvent::StepDelta { index, delta, .. } => {
                    if !response_started_emitted {
                        response_started_emitted = true;
                        yield SamplingEvent::ResponseStarted {
                            request_id: request_id.clone(),
                            message_id: interaction_id
                                .clone()
                                .unwrap_or_else(|| format!("gemini-interactions-{}", request_id.as_str())),
                            model: final_model.clone().unwrap_or_default(),
                            input_tokens: u64::from(final_usage.total_input_tokens.unwrap_or(0)),
                            cache_read_input_tokens: u64::from(
                                final_usage.total_cached_tokens.unwrap_or(0),
                            ),
                            cache_creation_input_tokens: 0,
                        };
                    }
                    match delta {
                        StepDeltaData::Text { text } => {
                            if !text.is_empty() {
                                assistant_text.push_str(&text);
                                if !first_token_emitted {
                                    first_token_emitted = true;
                                    yield SamplingEvent::FirstToken {
                                        request_id: request_id.clone(),
                                    };
                                }
                                chunk_index += 1;
                                message_chunk_count += 1;
                                yield SamplingEvent::ChannelToken {
                                    request_id: request_id.clone(),
                                    channel: SamplingChannel::Text,
                                    text,
                                    chunk_index,
                                };
                            }
                        }
                        StepDeltaData::ThoughtSummary { content } => {
                            if let Some(text) = content.as_ref().and_then(|c| c.as_text())
                                && !text.is_empty()
                            {
                                pending_thoughts
                                    .entry(index)
                                    .or_default()
                                    .summary
                                    .push_str(text);
                                if !first_token_emitted {
                                    first_token_emitted = true;
                                    yield SamplingEvent::FirstToken {
                                        request_id: request_id.clone(),
                                    };
                                }
                                chunk_index += 1;
                                yield SamplingEvent::ChannelToken {
                                    request_id: request_id.clone(),
                                    channel: SamplingChannel::Reasoning,
                                    text: text.to_owned(),
                                    chunk_index,
                                };
                            }
                        }
                        StepDeltaData::ThoughtSignature { signature } => {
                            if !signature.is_empty() {
                                pending_thoughts
                                    .entry(index)
                                    .or_default()
                                    .signature = Some(signature);
                            }
                        }
                        StepDeltaData::ArgumentsDelta { arguments } => {
                            if !arguments.is_empty()
                                && let Some(pending) = pending_calls.get_mut(&index)
                            {
                                pending.arguments_buf.push_str(&arguments);
                                pending.emitted_any_args = true;
                                yield SamplingEvent::ToolCallDelta {
                                    request_id: request_id.clone(),
                                    tool_index: pending.tool_index,
                                    id: None,
                                    name: None,
                                    arguments_delta: Some(arguments),
                                };
                            }
                        }
                        StepDeltaData::Unknown => {}
                    }
                }
                InteractionSseEvent::StepStop { index, usage, .. } => {
                    if let Some(usage) = &usage {
                        apply_usage(&mut final_usage, usage);
                    }
                    if let Some(thought) = pending_thoughts.remove(&index) {
                        completed_thoughts.push(thought);
                    }
                    if let Some(pending) = pending_calls.remove(&index) {
                        let args = if pending.arguments_buf.is_empty() {
                            "{}".to_owned()
                        } else {
                            pending.arguments_buf
                        };
                        if !pending.emitted_any_args {
                            yield SamplingEvent::ToolCallDelta {
                                request_id: request_id.clone(),
                                tool_index: pending.tool_index,
                                id: None,
                                name: None,
                                arguments_delta: Some(args.clone()),
                            };
                        }
                        yield SamplingEvent::ToolCallArgumentsComplete {
                            request_id: request_id.clone(),
                            tool_index: pending.tool_index,
                            id: Some(pending.id.clone()),
                            name: Some(pending.name.clone()),
                        };
                        assistant_tool_calls.insert(
                            pending.tool_index,
                            ToolCall {
                                id: Arc::<str>::from(pending.id),
                                name: pending.name,
                                arguments: Arc::<str>::from(args),
                                thought_signature: pending.thought_signature,
                            },
                        );
                    }
                }
                InteractionSseEvent::InteractionCompleted { interaction, .. } => {
                    if interaction_id.is_none() {
                        interaction_id = interaction.id;
                    }
                    if final_model.is_none() {
                        final_model = interaction.model;
                    }
                    if let Some(status) = interaction.status {
                        final_status = Some(status);
                    }
                    if let Some(usage) = &interaction.usage {
                        apply_usage(&mut final_usage, usage);
                    }
                }
                InteractionSseEvent::Error { error, .. } => {
                    let code_str = error.as_ref().and_then(|e| e.code.clone());
                    let message = error
                        .and_then(|e| e.message)
                        .unwrap_or_else(|| "Gemini Interactions stream error".to_owned());
                    let err = SamplingError::StreamError {
                        error_type: code_str
                            .clone()
                            .unwrap_or_else(|| "interaction_error".to_owned()),
                        message,
                        code: code_str.as_deref().map(ApiErrorCode::parse),
                    };
                    yield SamplingEvent::Failed {
                        request_id: request_id.clone(),
                        error: SamplingErrorInfo::from(&err),
                    };
                    return;
                }
                InteractionSseEvent::Unknown => {}
            }
        }

        // Flush any steps that were opened without an explicit step.stop event.
        for (_, thought) in pending_thoughts {
            completed_thoughts.push(thought);
        }
        for (_, pending) in pending_calls {
            let args = if pending.arguments_buf.is_empty() {
                "{}".to_owned()
            } else {
                pending.arguments_buf
            };
            if !pending.emitted_any_args {
                yield SamplingEvent::ToolCallDelta {
                    request_id: request_id.clone(),
                    tool_index: pending.tool_index,
                    id: None,
                    name: None,
                    arguments_delta: Some(args.clone()),
                };
            }
            yield SamplingEvent::ToolCallArgumentsComplete {
                request_id: request_id.clone(),
                tool_index: pending.tool_index,
                id: Some(pending.id.clone()),
                name: Some(pending.name.clone()),
            };
            assistant_tool_calls.insert(
                pending.tool_index,
                ToolCall {
                    id: Arc::<str>::from(pending.id),
                    name: pending.name,
                    arguments: Arc::<str>::from(args),
                    thought_signature: pending.thought_signature,
                },
            );
        }

        if final_status == Some(InteractionStatus::Failed)
            && assistant_text.is_empty()
            && assistant_tool_calls.is_empty()
        {
            let err = SamplingError::StreamError {
                error_type: "interaction_failed".to_owned(),
                message: "Gemini interaction ended with status failed".to_owned(),
                code: None,
            };
            yield SamplingEvent::Failed {
                request_id,
                error: SamplingErrorInfo::from(&err),
            };
            return;
        }

        let mut items = Vec::new();
        for thought in completed_thoughts {
            let encoded_signature = thought.signature.and_then(|sig| {
                signature_origin.map(|origin| {
                    xai_grok_sampling_types::encode_thought_signature(origin, &sig)
                })
            });
            if !thought.summary.is_empty() || encoded_signature.is_some() {
                let summary = if thought.summary.is_empty() {
                    Vec::new()
                } else {
                    vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                        text: thought.summary,
                    })]
                };
                items.push(ConversationItem::Reasoning(rs::ReasoningItem {
                    id: String::new(),
                    summary,
                    content: None,
                    encrypted_content: encoded_signature,
                    status: None,
                }));
            }
        }

        let stop_reason = match final_status {
            Some(InteractionStatus::Incomplete) => Some(StopReason::Length),
            Some(InteractionStatus::RequiresAction) => Some(StopReason::ToolCalls),
            _ if !assistant_tool_calls.is_empty() => Some(StopReason::ToolCalls),
            _ => Some(StopReason::Stop),
        };

        items.push(ConversationItem::Assistant(AssistantItem {
            content: Arc::<str>::from(assistant_text),
            tool_calls: assistant_tool_calls.into_values().collect(),
            model_id: final_model,
            model_fingerprint: None,
            reasoning_effort: None,
        }));

        let response = ConversationResponse {
            items,
            stop_reason,
            usage: Some(TokenUsage {
                prompt_tokens: final_usage.total_input_tokens.unwrap_or(0),
                completion_tokens: final_usage.total_output_tokens.unwrap_or(0),
                total_tokens: final_usage.total_tokens.unwrap_or(0),
                reasoning_tokens: final_usage.total_thought_tokens.unwrap_or(0),
                cached_prompt_tokens: final_usage.total_cached_tokens.unwrap_or(0),
                cache_creation_prompt_tokens: 0,
            }),
            cost_usd_ticks: None,
            message_chunks_emitted: message_chunk_count,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: interaction_id,
            raw_stop_reason: final_status.map(|s| format!("{s:?}")),
            stop_sequence: None,
        };

        let stream_end = Instant::now();
        let metrics =
            InferenceLatencyStats::from_timestamps(stream_start, &chunk_timestamps, stream_end);
        yield SamplingEvent::Completed {
            request_id,
            response: Box::new(response),
            metrics,
        };
    }
}

#[cfg(test)]
#[path = "gemini_interactions_tests.rs"]
mod tests;
