//! Layer-2 stream transform for the Anthropic Messages API.
//!
//! Consumes a raw `MessageStreamEvent` stream and produces
//! [`SamplingEvent`]s. Pure: no I/O, no shell coupling.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::stream::{BoxStream, Stream};

use xai_grok_sampling_types::messages::{self, MessageStreamEvent};
use xai_grok_sampling_types::{
    ApiBackend, AssistantItem, BackendToolCallItem, BackendToolKind, ConversationItem,
    ConversationResponse, ModelProvider, ProviderRawInputItem, ResponseModelMetadata,
    SamplingError, StopReason, TokenUsage, ToolCall, encode_reasoning_origin_id, rs,
};

use crate::events::{SamplingChannel, SamplingErrorInfo, SamplingEvent};
use crate::metrics::InferenceLatencyStats;
use crate::types::RequestId;

/// Returns whether a Messages API event reflects real model progress rather than a liveness-only heartbeat (Ping).
pub(crate) fn messages_event_has_meaningful_content(event: &MessageStreamEvent) -> bool {
    match event {
        MessageStreamEvent::Ping | MessageStreamEvent::Unknown => false,
        MessageStreamEvent::MessageStart { .. }
        | MessageStreamEvent::MessageDelta { .. }
        | MessageStreamEvent::MessageStop
        | MessageStreamEvent::ContentBlockStart { .. }
        | MessageStreamEvent::ContentBlockDelta { .. }
        | MessageStreamEvent::ContentBlockStop { .. }
        | MessageStreamEvent::Error { .. } => true,
    }
}

struct BlockState {
    block_type: BlockType,
    text_acc: String,
    tool_name: String,
    tool_id: String,
    args_acc: String,
    thinking_acc: String,
    signature: String,
    signature_delta_seen: bool,
    compaction_acc: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockType {
    Text,
    ToolUse,
    Thinking,
    Compaction,
}

/// Transform a raw Anthropic Messages API stream into a stream of
/// [`SamplingEvent`]s.
pub fn stream_messages<'a>(
    raw_stream: BoxStream<'a, Result<MessageStreamEvent, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    stream_messages_for_provider(
        raw_stream,
        model_metadata,
        request_id,
        idle_timeout,
        ModelProvider::Custom,
    )
}

/// Transform a raw Anthropic Messages API stream into a stream of
/// [`SamplingEvent`]s with explicit provider provenance.
pub fn stream_messages_for_provider<'a>(
    raw_stream: BoxStream<'a, Result<MessageStreamEvent, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
    provider: ModelProvider,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    async_stream::stream! {
        use messages::{ContentBlock, StreamDelta};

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

        let mut blocks: BTreeMap<u32, BlockState> = BTreeMap::new();

        let mut final_model: Option<String> = None;
        let mut final_input_tokens: u32 = 0;
        let mut final_cache_read_input_tokens: u32 = 0;
        let mut final_cache_creation_input_tokens: u32 = 0;
        let mut final_output_tokens: u32 = 0;
        let mut final_stop_reason: Option<StopReason> = None;
        let mut final_stop_message: Option<String> = None;
        let mut final_message_id: Option<String> = None;
        let mut final_raw_stop_reason: Option<String> = None;
        let mut final_stop_sequence: Option<String> = None;

        let mut assistant_text = String::new();
        let mut assistant_tool_calls: BTreeMap<u32, ToolCall> = BTreeMap::new();
        let mut assistant_reasoning: Vec<rs::ReasoningItem> = Vec::new();
        let mut compaction_items: Vec<ConversationItem> = Vec::new();

        let mut chunk_index: u64 = 0;
        let mut message_chunk_count: u64 = 0;
        let mut first_token_emitted = false;
        let mut last_content_chunk_at = Instant::now();

        let mut next_tool_index: u32 = 0;
        let mut block_to_tool_index: BTreeMap<u32, u32> = BTreeMap::new();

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

            let event_has_content = messages_event_has_meaningful_content(&event);

            match event {
                MessageStreamEvent::MessageStart { message } => {
                    final_message_id = Some(message.id.clone());
                    final_model = Some(message.model.clone());
                    if !message.usage.iterations.is_empty() {
                        final_input_tokens = message
                            .usage
                            .iterations
                            .iter()
                            .fold(0u32, |acc, it| acc.saturating_add(it.input_tokens));
                        final_cache_read_input_tokens = message
                            .usage
                            .iterations
                            .iter()
                            .fold(0u32, |acc, it| acc.saturating_add(it.cache_read_input_tokens));
                        final_cache_creation_input_tokens = message
                            .usage
                            .iterations
                            .iter()
                            .fold(0u32, |acc, it| {
                                acc.saturating_add(it.cache_creation_input_tokens)
                            });
                    } else {
                        final_input_tokens = message.usage.input_tokens;
                        final_cache_read_input_tokens = message.usage.cache_read_input_tokens;
                        final_cache_creation_input_tokens =
                            message.usage.cache_creation_input_tokens;
                    }
                    yield SamplingEvent::ResponseStarted {
                        request_id: request_id.clone(),
                        message_id: message.id,
                        model: message.model,
                        input_tokens: u64::from(final_input_tokens),
                        cache_read_input_tokens: u64::from(final_cache_read_input_tokens),
                        cache_creation_input_tokens: u64::from(final_cache_creation_input_tokens),
                    };
                }

                MessageStreamEvent::ContentBlockStart {
                    index,
                    content_block,
                } => match content_block {
                    ContentBlock::Thinking {
                        thinking,
                        signature,
                    } => {
                        blocks.insert(
                            index,
                            BlockState {
                                block_type: BlockType::Thinking,
                                text_acc: String::new(),
                                tool_name: String::new(),
                                tool_id: String::new(),
                                args_acc: String::new(),
                                thinking_acc: thinking.clone(),
                                signature: signature.clone(),
                                signature_delta_seen: false,
                                compaction_acc: String::new(),
                            },
                        );
                        if !first_token_emitted {
                            first_token_emitted = true;
                            yield SamplingEvent::FirstToken {
                                request_id: request_id.clone(),
                            };
                        }
                    }
                    ContentBlock::Text { text, .. } => {
                        blocks.insert(
                            index,
                            BlockState {
                                block_type: BlockType::Text,
                                text_acc: text.clone(),
                                tool_name: String::new(),
                                tool_id: String::new(),
                                args_acc: String::new(),
                                thinking_acc: String::new(),
                                signature: String::new(),
                                signature_delta_seen: false,
                                compaction_acc: String::new(),
                            },
                        );
                        if !first_token_emitted {
                            first_token_emitted = true;
                            yield SamplingEvent::FirstToken {
                                request_id: request_id.clone(),
                            };
                        }
                    }
                    ContentBlock::ToolUse { id, name, input, .. } => {
                        let tool_index = next_tool_index;
                        next_tool_index += 1;
                        block_to_tool_index.insert(index, tool_index);
                        let initial_arguments = (!input
                            .as_object()
                            .is_some_and(serde_json::Map::is_empty))
                            .then(|| input.to_string());

                        blocks.insert(
                            index,
                            BlockState {
                                block_type: BlockType::ToolUse,
                                text_acc: String::new(),
                                tool_name: name.clone(),
                                tool_id: id.clone(),
                                args_acc: initial_arguments.clone().unwrap_or_default(),
                                thinking_acc: String::new(),
                                signature: String::new(),
                                signature_delta_seen: false,
                                compaction_acc: String::new(),
                            },
                        );

                        yield SamplingEvent::ToolCallDelta {
                            request_id: request_id.clone(),
                            tool_index,
                            id: Some(id),
                            name: Some(name),
                            arguments_delta: initial_arguments,
                        };
                    }
                    ContentBlock::Compaction { content } => {
                        blocks.insert(
                            index,
                            BlockState {
                                block_type: BlockType::Compaction,
                                text_acc: String::new(),
                                tool_name: String::new(),
                                tool_id: String::new(),
                                args_acc: String::new(),
                                thinking_acc: String::new(),
                                signature: String::new(),
                                signature_delta_seen: false,
                                compaction_acc: content.unwrap_or_default(),
                            },
                        );
                    }
                    ContentBlock::ServerToolUse { id, name, .. } => {
                        yield SamplingEvent::BackendToolCallStarted {
                            request_id: request_id.clone(),
                            call_id: id,
                            name,
                        };
                    }
                    ContentBlock::WebSearchToolResult {
                        tool_use_id,
                        content,
                    } => {
                        yield SamplingEvent::BackendToolCallCompleted {
                            request_id: request_id.clone(),
                            call_id: tool_use_id,
                            name: "web_search".to_owned(),
                            result: Some(content),
                        };
                    }
                    ContentBlock::ToolSearchToolResult {
                        tool_use_id,
                        content,
                    } => {
                        yield SamplingEvent::BackendToolCallCompleted {
                            request_id: request_id.clone(),
                            call_id: tool_use_id,
                            name: "tool_search".to_owned(),
                            result: Some(content),
                        };
                    }
                    ContentBlock::RedactedThinking { .. } => {}
                    _ => {}
                },

                MessageStreamEvent::ContentBlockDelta { index, delta } => {
                    if let Some(state) = blocks.get_mut(&index) {
                        match delta {
                            StreamDelta::ThinkingDelta { thinking } => {
                                if !thinking.is_empty() {
                                    state.thinking_acc.push_str(&thinking);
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
                                        text: thinking,
                                        chunk_index,
                                    };
                                }
                            }
                            StreamDelta::SignatureDelta { signature } => {
                                if !state.signature_delta_seen {
                                    state.signature_delta_seen = true;
                                    state.signature.clear();
                                }
                                state.signature.push_str(&signature);
                            }
                            StreamDelta::TextDelta { text } => {
                                if !text.is_empty() {
                                    state.text_acc.push_str(&text);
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
                                        text,
                                        chunk_index,
                                    };
                                }
                            }
                            StreamDelta::InputJsonDelta { partial_json } => {
                                state.args_acc.push_str(&partial_json);
                                if let Some(&tool_index) = block_to_tool_index.get(&index) {
                                    yield SamplingEvent::ToolCallDelta {
                                        request_id: request_id.clone(),
                                        tool_index,
                                        id: None,
                                        name: None,
                                        arguments_delta: Some(partial_json),
                                    };
                                }
                            }
                            StreamDelta::CompactionDelta { content } => {
                                if let Some(text) = content {
                                    state.compaction_acc.push_str(&text);
                                }
                            }
                            StreamDelta::CitationsDelta { .. } | StreamDelta::Unknown => {}
                        }
                    }
                }

                MessageStreamEvent::ContentBlockStop { index } => {
                    if let Some(state) = blocks.remove(&index) {
                        match state.block_type {
                            BlockType::Text => {
                                if !state.text_acc.is_empty() {
                                    if !assistant_text.is_empty() {
                                        assistant_text.push('\n');
                                    }
                                    assistant_text.push_str(&state.text_acc);
                                }
                            }
                            BlockType::Thinking => {
                                if !state.signature.is_empty() {
                                    yield SamplingEvent::ReasoningCompleted {
                                        request_id: request_id.clone(),
                                        signature: state.signature.clone(),
                                    };
                                }
                                if !state.thinking_acc.is_empty()
                                    && signature_marks_narration(&state.signature)
                                {
                                    chunk_index += 1;
                                    yield SamplingEvent::ChannelToken {
                                        request_id: request_id.clone(),
                                        channel: SamplingChannel::Narration,
                                        text: state.thinking_acc.clone(),
                                        chunk_index,
                                    };
                                }
                                if !state.thinking_acc.is_empty() || !state.signature.is_empty() {
                                    let summary = if state.thinking_acc.is_empty() {
                                        vec![]
                                    } else {
                                        vec![rs::SummaryPart::SummaryText(
                                            rs::SummaryTextContent {
                                                text: state.thinking_acc,
                                            },
                                        )]
                                    };
                                    let encrypted_content = if state.signature.is_empty() {
                                        None
                                    } else {
                                        Some(state.signature)
                                    };
                                    assistant_reasoning.push(rs::ReasoningItem {
                                        id: encode_reasoning_origin_id(
                                            provider,
                                            ApiBackend::Messages,
                                            "",
                                        ),
                                        summary,
                                        content: None,
                                        encrypted_content,
                                        status: None,
                                    });
                                }
                            }
                            BlockType::ToolUse => {
                                let arguments = state.args_acc;
                                if let Some(&tool_index) = block_to_tool_index.get(&index) {
                                    if serde_json::from_str::<serde::de::IgnoredAny>(&arguments).is_ok() {
                                        yield SamplingEvent::ToolCallArgumentsComplete {
                                            request_id: request_id.clone(),
                                            tool_index,
                                            id: Some(state.tool_id.clone()),
                                            name: Some(state.tool_name.clone()),
                                        };
                                    }
                                    assistant_tool_calls.insert(tool_index, ToolCall {
                                        id: std::sync::Arc::<str>::from(state.tool_id),
                                        name: state.tool_name,
                                        arguments: std::sync::Arc::<str>::from(arguments),
                                    });
                                }
                            }
                            BlockType::Compaction => {
                                if !state.compaction_acc.is_empty() {
                                    let compaction_text = state.compaction_acc;
                                    compaction_items.push(ConversationItem::BackendToolCall(
                                        BackendToolCallItem {
                                            kind: BackendToolKind::ProviderRawInput(
                                                ProviderRawInputItem {
                                                    id: format!(
                                                        "anthropic_compact_{}_{index}",
                                                        request_id.as_str()
                                                    ),
                                                    provider,
                                                    raw: serde_json::json!({
                                                        "type": "compaction",
                                                        "content": compaction_text,
                                                    }),
                                                    cross_provider_fallback: Some(compaction_text),
                                                },
                                            ),
                                        },
                                    ));
                                }
                            }
                        }
                    }
                }

                MessageStreamEvent::MessageDelta { delta, usage } => {
                    if let Some(details) = delta.stop_details {
                        final_stop_message = details.explanation;
                    }
                    final_raw_stop_reason = delta
                        .stop_reason
                        .as_ref()
                        .map(messages::StopReason::wire_str)
                        .or(final_raw_stop_reason);
                    if delta.stop_sequence.is_some() {
                        final_stop_sequence = delta.stop_sequence.clone();
                    }
                    final_stop_reason = delta.stop_reason.map(|sr| match sr {
                        messages::StopReason::EndTurn => StopReason::Stop,
                        messages::StopReason::MaxTokens => StopReason::Length,
                        messages::StopReason::StopSequence => StopReason::Stop,
                        messages::StopReason::ToolUse => StopReason::ToolCalls,
                        messages::StopReason::Refusal => StopReason::ContentFilter,
                        messages::StopReason::PauseTurn => {
                            tracing::warn!(
                                wire_stop_reason = "pause_turn",
                                "pause_turn ended the turn like stop (no auto-continue)"
                            );
                            StopReason::Stop
                        }
                        messages::StopReason::ModelContextWindowExceeded => {
                            tracing::warn!(
                                wire_stop_reason = "model_context_window_exceeded",
                                "context window hit mid-generation; mapping to the Length stop class"
                            );
                            StopReason::Length
                        }
                        messages::StopReason::Unknown(wire) => {
                            tracing::warn!(
                                wire_stop_reason = %wire,
                                "unrecognized stop_reason in messages stream; treating as stop"
                            );
                            StopReason::Stop
                        }
                    }).or(final_stop_reason);
                    if !usage.iterations.is_empty() {
                        final_input_tokens = usage
                            .iterations
                            .iter()
                            .fold(0u32, |acc, it| acc.saturating_add(it.input_tokens));
                        final_output_tokens = usage
                            .iterations
                            .iter()
                            .fold(0u32, |acc, it| acc.saturating_add(it.output_tokens));
                        final_cache_read_input_tokens = usage
                            .iterations
                            .iter()
                            .fold(0u32, |acc, it| acc.saturating_add(it.cache_read_input_tokens));
                        final_cache_creation_input_tokens = usage
                            .iterations
                            .iter()
                            .fold(0u32, |acc, it| {
                                acc.saturating_add(it.cache_creation_input_tokens)
                            });
                    } else {
                        final_output_tokens = usage.output_tokens;
                        if let Some(input) = usage.input_tokens {
                            final_input_tokens = input;
                        }
                        if let Some(cache_read) = usage.cache_read_input_tokens {
                            final_cache_read_input_tokens = cache_read;
                        }
                        if let Some(cache_creation) = usage.cache_creation_input_tokens {
                            final_cache_creation_input_tokens = cache_creation;
                        }
                    }
                }

                MessageStreamEvent::MessageStop => {}
                MessageStreamEvent::Ping | MessageStreamEvent::Unknown => {}

                MessageStreamEvent::Error { error } => {
                    let error_message = format!("{}: {}", error.r#type, error.message);
                    let err = SamplingError::Api {
                        status: reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                        message: error_message,
                        model_metadata: None,
                        retry_after_secs: None,
                        should_retry: None,
                        error_code: None,
                    };
                    yield SamplingEvent::Failed {
                        request_id: request_id.clone(),
                        error: SamplingErrorInfo::from(&err),
                    };
                    return;
                }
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
        }

        if matches!(final_stop_reason, Some(StopReason::Stop | StopReason::ToolCalls)) {
            for (&tool_index, call) in &mut assistant_tool_calls {
                if call.arguments.is_empty() {
                    call.arguments = std::sync::Arc::from("{}");
                    yield SamplingEvent::ToolCallDelta {
                        request_id: request_id.clone(),
                        tool_index,
                        id: None,
                        name: None,
                        arguments_delta: Some(call.arguments.to_string()),
                    };
                    yield SamplingEvent::ToolCallArgumentsComplete {
                        request_id: request_id.clone(),
                        tool_index,
                        id: Some(call.id.to_string()),
                        name: Some(call.name.clone()),
                    };
                }
            }
        }

        let model_id = final_model.unwrap_or_default();
        let total_prompt_tokens = final_input_tokens
            .saturating_add(final_cache_read_input_tokens)
            .saturating_add(final_cache_creation_input_tokens);
        let usage = if total_prompt_tokens > 0 || final_output_tokens > 0 {
            Some(TokenUsage {
                prompt_tokens: total_prompt_tokens,
                completion_tokens: final_output_tokens,
                total_tokens: total_prompt_tokens.saturating_add(final_output_tokens),
                reasoning_tokens: 0,
                cached_prompt_tokens: final_cache_read_input_tokens,
                cache_creation_prompt_tokens: final_cache_creation_input_tokens,
            })
        } else {
            None
        };

        let stop_reason = if final_stop_reason == Some(StopReason::Length) {
            final_stop_reason
        } else if !assistant_tool_calls.is_empty() {
            Some(StopReason::ToolCalls)
        } else {
            final_stop_reason
        };

        let assistant_item = ConversationItem::Assistant(AssistantItem {
            content: std::sync::Arc::<str>::from(assistant_text),
            tool_calls: assistant_tool_calls.into_values().collect(),
            model_id: Some(model_id),
            model_fingerprint: None,
            reasoning_effort: None,
        });

        let mut items: Vec<ConversationItem> = Vec::new();
        items.extend(compaction_items);
        items.extend(assistant_reasoning.into_iter().map(ConversationItem::Reasoning));
        items.push(assistant_item);

        let stream_end = Instant::now();
        let metrics =
            InferenceLatencyStats::from_timestamps(stream_start, &chunk_timestamps, stream_end);

        let response = ConversationResponse {
            items,
            stop_reason,
            usage,
            cost_usd_ticks: None,
            message_chunks_emitted: message_chunk_count,
            doom_loop_signals: Vec::new(),
            stop_message: final_stop_message,
            message_id: final_message_id,
            raw_stop_reason: final_raw_stop_reason,
            stop_sequence: final_stop_sequence,
        };

        yield SamplingEvent::Completed {
            request_id: request_id.clone(),
            response: Box::new(response),
            metrics,
        };
    }
}

/// Whether a thinking block's signature marks it as narration, a progress update for the user.
///
/// Models that write progress updates over the Anthropic Messages API send those mid-turn notes as thinking blocks.
/// Under `display: "summarized"` the API gives no documented way to tell them from reasoning.
/// The signature, however, begins with a readable header naming the block kind, `"thinking"` or `"narration"`, ahead of the opaque payload; this checks the decoded prefix for that word.
/// If the header layout ever changes, the block falls back to plain reasoning display.
fn signature_marks_narration(signature: &str) -> bool {
    use base64::Engine as _;
    // The kind string sits about 15 bytes into the decoded header
    // 48 base64 chars decode to 36 bytes, enough to cover the header's variable-width length varints
    let prefix_len = signature.len().min(48);
    let Some(prefix) = signature.get(..prefix_len) else {
        return false;
    };
    let aligned_len = prefix.len() - prefix.len() % 4;
    let Some(aligned) = prefix.get(..aligned_len) else {
        return false;
    };
    let Ok(bytes) = base64::engine::general_purpose::STANDARD_NO_PAD.decode(aligned) else {
        return false;
    };
    bytes.windows(b"narration".len()).any(|w| w == b"narration")
}

#[cfg(test)]
#[path = "messages_tests.rs"]
mod tests;
