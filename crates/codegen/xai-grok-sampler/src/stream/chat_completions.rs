//! Layer-2 stream transform for the Chat Completions API.
//!
//! Consumes a raw `ChatCompletionChunk` stream and produces
//! [`SamplingEvent`]s. Pure: no I/O, no shell coupling.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::stream::{BoxStream, Stream};

use xai_grok_sampling_types::{
    ApiBackend, AssistantItem, BackendToolCallItem, BackendToolKind, ChatCompletionChunk,
    ConversationItem, ConversationResponse, FinishReason, ModelProvider, ProviderTurnMetaItem,
    ResponseModelMetadata, SamplingError, StopReason, ThoughtSignatureEntry, TokenUsage, ToolCall,
    encode_reasoning_origin_id,
};

use crate::events::{SamplingChannel, SamplingErrorInfo, SamplingEvent};
use crate::metrics::InferenceLatencyStats;
use crate::types::RequestId;

/// Transform a raw Chat Completions chunk stream into a stream of
/// [`SamplingEvent`]s.
///
/// Uses [`ModelProvider::Xai`] as the default provenance stamp when the caller
/// does not supply a provider; prefer [`stream_chat_completions_for_provider`]
/// when the active provider is known.
pub fn stream_chat_completions<'a>(
    raw_stream: BoxStream<'a, Result<ChatCompletionChunk, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    stream_chat_completions_for_provider(
        raw_stream,
        model_metadata,
        request_id,
        idle_timeout,
        ModelProvider::Xai,
    )
}

/// Transform a raw Chat Completions chunk stream into a stream of
/// [`SamplingEvent`]s with explicit provider provenance for cross-provider
/// history sanitization and lossless turn metadata (`reasoning_details`,
/// Gemini `extra_content.google.thought_signature`).
pub fn stream_chat_completions_for_provider<'a>(
    raw_stream: BoxStream<'a, Result<ChatCompletionChunk, SamplingError>>,
    model_metadata: Option<ResponseModelMetadata>,
    request_id: RequestId,
    idle_timeout: Duration,
    provider: ModelProvider,
) -> impl Stream<Item = SamplingEvent> + Send + 'a {
    async_stream::stream! {
        let stream_start = Instant::now();
        let mut chunk_timestamps: Vec<Instant> = Vec::new();

        // Emit StreamStarted before reading any chunks so subscribers
        // can record TTFB / TTLB baselines.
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

        // Per-response accumulators
        let mut first_chunk_seen = false;
        let mut first_choice_seen = false;
        let mut first_token_emitted = false;
        let mut model: String = String::new();
        let mut model_fingerprint: Option<String> = None;
        let mut usage: Option<TokenUsage> = None;
        let mut cost_usd_ticks: Option<i64> = None;
        let mut finish_reason: Option<StopReason> = None;
        let mut raw_finish_reason: Option<FinishReason> = None;

        let mut content_acc = String::new();
        let mut reasoning_acc = String::new();
        let mut reasoning_details_acc: Vec<serde_json::Value> = Vec::new();
        // Tool call deltas keyed by positional index. Each entry is
        // (id, name, arguments_buffer, thought_signature).
        let mut tool_call_acc: BTreeMap<u32, (String, String, String, Option<String>)> =
            BTreeMap::new();
        let mut arguments_complete_emitted: BTreeSet<u32> = BTreeSet::new();

        let mut chunk_index: u64 = 0;
        let mut message_chunk_count: u64 = 0;
        let mut last_content_chunk_at = Instant::now();

        let mut stream = raw_stream;
        loop {
            let next = match tokio::time::timeout(idle_timeout, stream.next()).await {
                Ok(Some(next)) => next,
                Ok(None) => break, // stream ended normally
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
            let chunk = match next {
                Ok(chunk) => chunk,
                Err(err) => {
                    yield SamplingEvent::Failed {
                        request_id: request_id.clone(),
                        error: SamplingErrorInfo::from(&err),
                    };
                    return;
                }
            };

            if !first_chunk_seen {
                model = chunk.model.clone();
                model_fingerprint = chunk
                    .system_fingerprint
                    .clone()
                    .filter(|s| !s.is_empty());
                first_chunk_seen = true;
            }

            if let Some(u) = chunk.usage.clone() {
                let chunk_cost = u.resolved_cost_usd_ticks();
                cost_usd_ticks = match (cost_usd_ticks, chunk_cost) {
                    (_, Some(n)) => Some(n),
                    (prev, None) => prev,
                };
                usage = Some(u.into());
            }

            let mut chunk_has_content = false;
            let mut finish_seen = false;

            for choice in chunk.choices.into_iter() {
                first_choice_seen = true;
                if let Some(fr) = choice.finish_reason {
                    raw_finish_reason = Some(fr);
                    finish_reason = Some(fr.into());
                    chunk_has_content = true;
                    finish_seen = true;
                }

                let delta = choice.delta;

                if let Some(text) = delta.content.as_ref()
                    && !text.is_empty()
                {
                    if !first_token_emitted {
                        first_token_emitted = true;
                        yield SamplingEvent::FirstToken {
                            request_id: request_id.clone(),
                        };
                    }
                    chunk_has_content = true;
                    chunk_timestamps.push(Instant::now());
                    chunk_index += 1;
                    message_chunk_count += 1;
                    let text = text.clone();
                    content_acc.push_str(&text);
                    yield SamplingEvent::ChannelToken {
                        request_id: request_id.clone(),
                        channel: SamplingChannel::Text,
                        text,
                        chunk_index,
                    };
                }

                let thought = delta.reasoning_text();
                if !thought.is_empty() {
                    if !first_token_emitted {
                        first_token_emitted = true;
                        yield SamplingEvent::FirstToken {
                            request_id: request_id.clone(),
                        };
                    }
                    chunk_has_content = true;
                    chunk_index += 1;
                    let thought = thought.into_owned();
                    reasoning_acc.push_str(&thought);
                    yield SamplingEvent::ChannelToken {
                        request_id: request_id.clone(),
                        channel: SamplingChannel::Reasoning,
                        text: thought,
                        chunk_index,
                    };
                }

                if !delta.reasoning_details.is_empty() {
                    chunk_has_content = true;
                    for detail in &delta.reasoning_details {
                        if let Ok(val) = serde_json::to_value(detail) {
                            merge_reasoning_detail(&mut reasoning_details_acc, val);
                        }
                    }
                }

                for tc_delta in delta.tool_calls.into_iter() {
                    chunk_has_content = true;

                    let entry = tool_call_acc
                        .entry(tc_delta.index)
                        .or_insert_with(|| (String::new(), String::new(), String::new(), None));

                    let mut id_for_event: Option<String> = None;
                    let mut name_for_event: Option<String> = None;
                    let mut args_for_event: Option<String> = None;

                    if let Some(id) = tc_delta.id {
                        entry.0 = id.clone();
                        id_for_event = Some(id);
                    }
                    if let Some(func) = tc_delta.function {
                        if let Some(name) = func.name {
                            entry.1 = name.clone();
                            name_for_event = Some(name);
                        }
                        if let Some(args) = func.arguments {
                            entry.2.push_str(&args);
                            args_for_event = Some(args);
                        }
                    }
                    if let Some(sig) = tc_delta
                        .extra_content
                        .as_ref()
                        .and_then(|v| v.pointer("/google/thought_signature"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        entry.3 = Some(sig.to_owned());
                    }

                    yield SamplingEvent::ToolCallDelta {
                        request_id: request_id.clone(),
                        tool_index: tc_delta.index,
                        id: id_for_event,
                        name: name_for_event,
                        arguments_delta: args_for_event,
                    };
                }
            }

            if finish_seen {
                for (index, (id, name, _, _)) in tool_call_acc.iter() {
                    if arguments_complete_emitted.insert(*index) {
                        yield SamplingEvent::ToolCallArgumentsComplete {
                            request_id: request_id.clone(),
                            tool_index: *index,
                            id: Some(id.clone()),
                            name: Some(name.clone()),
                        };
                    }
                }
            }

            if chunk_has_content {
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

        // Terminal error finish reasons indicate mid-stream provider failure;
        // fail cleanly so the retry loop can recover instead of emitting a
        // truncated turn as Stop.
        if let Some(
            fr @ (FinishReason::Error
            | FinishReason::NetworkError
            | FinishReason::InsufficientSystemResource
            | FinishReason::Aborted),
        ) = raw_finish_reason
        {
            let err = SamplingError::EventStreamError(format!(
                "Chat Completions stream terminated with provider finish_reason `{fr:?}`"
            ));
            yield SamplingEvent::Failed {
                request_id: request_id.clone(),
                error: SamplingErrorInfo::from(&err),
            };
            return;
        }

        // EOF (including [DONE] without a finish chunk) does not establish
        // that streamed text or tool arguments are complete. Retry through the
        // normal transport-error path and never finalize partial tool calls.
        if finish_reason.is_none() {
            let err = SamplingError::EventStreamError(
                "Chat Completions stream ended without a finish_reason".to_string(),
            );
            yield SamplingEvent::Failed {
                request_id: request_id.clone(),
                error: SamplingErrorInfo::from(&err),
            };
            return;
        }

        // ── Build the final response ─────────────────────────────────
        let mut thought_signatures: Vec<ThoughtSignatureEntry> = Vec::new();
        let tool_calls: Vec<ToolCall> = tool_call_acc
            .into_values()
            .map(|(id, name, arguments, thought_sig)| {
                if let Some(signature) = thought_sig {
                    thought_signatures.push(ThoughtSignatureEntry {
                        call_id: Some(id.clone()),
                        part_index: None,
                        signature,
                    });
                }
                ToolCall {
                    id: std::sync::Arc::<str>::from(id),
                    name,
                    arguments: std::sync::Arc::<str>::from(arguments),
                }
            })
            .collect();

        // Honor tool calls even if the provider used a generic stop reason.
        if !tool_calls.is_empty() && finish_reason != Some(StopReason::Length) {
            finish_reason = Some(StopReason::ToolCalls);
        }

        // Build the trailing Assistant + any reasoning/metadata siblings.
        let mut items: Vec<ConversationItem> = Vec::new();
        if first_choice_seen {
            if !reasoning_acc.is_empty() {
                if let Some(u) = usage.as_mut()
                    && u.reasoning_tokens == 0
                {
                    u.reasoning_tokens = estimate_reasoning_tokens(&reasoning_acc);
                }
                let mut reasoning =
                    xai_grok_sampling_types::synthesized_reasoning_item(reasoning_acc);
                reasoning.id =
                    encode_reasoning_origin_id(provider, ApiBackend::ChatCompletions, "");
                items.push(ConversationItem::Reasoning(reasoning));
            }
            if !reasoning_details_acc.is_empty() || !thought_signatures.is_empty() {
                items.push(ConversationItem::BackendToolCall(BackendToolCallItem {
                    kind: BackendToolKind::ProviderTurnMeta(ProviderTurnMetaItem {
                        id: format!("og_meta_{}", request_id.as_str()),
                        provider,
                        phase: None,
                        thought_signatures,
                        reasoning_details: reasoning_details_acc,
                        annotations: Vec::new(),
                    }),
                }));
            }
            items.push(ConversationItem::Assistant(AssistantItem {
                content: std::sync::Arc::<str>::from(content_acc),
                tool_calls,
                model_id: Some(model),
                model_fingerprint,
                reasoning_effort: None,
            }));
        } else {
            items.push(ConversationItem::assistant(""));
        }

        let stream_end = Instant::now();
        let metrics =
            InferenceLatencyStats::from_timestamps(stream_start, &chunk_timestamps, stream_end);

        let response = ConversationResponse {
            items,
            stop_reason: finish_reason,
            usage,
            cost_usd_ticks,
            message_chunks_emitted: message_chunk_count,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };

        yield SamplingEvent::Completed {
            request_id: request_id.clone(),
            response: Box::new(response),
            metrics,
        };
    }
}

/// Rough token estimate for streamed reasoning text, used when the provider's
/// usage chunk omits `completion_tokens_details.reasoning_tokens`. ~4 chars
/// per token matches the heuristic used elsewhere for English/code text.
fn estimate_reasoning_tokens(reasoning_text: &str) -> u32 {
    (reasoning_text.chars().count() as u32).div_ceil(4)
}

/// Merge chunked OpenRouter `delta.reasoning_details` entries that share the
/// same `(index, id, type)` slot so multi-chunk Anthropic/Gemini signatures and
/// text fragments round-trip cleanly instead of duplicating partial entries.
fn merge_reasoning_detail(acc: &mut Vec<serde_json::Value>, incoming: serde_json::Value) {
    let Some(in_obj) = incoming.as_object() else {
        acc.push(incoming);
        return;
    };
    let in_index = in_obj.get("index").and_then(serde_json::Value::as_u64);
    let in_id = in_obj.get("id").and_then(serde_json::Value::as_str);
    let in_type = in_obj.get("type").and_then(serde_json::Value::as_str);

    if let Some(existing) = acc.iter_mut().rev().find(|entry| {
        let Some(obj) = entry.as_object() else {
            return false;
        };
        let same_type = obj.get("type").and_then(serde_json::Value::as_str) == in_type;
        if !same_type {
            return false;
        }
        if in_index.is_some() {
            return obj.get("index").and_then(serde_json::Value::as_u64) == in_index
                && (in_id.is_none()
                    || obj.get("id").and_then(serde_json::Value::as_str).is_none()
                    || obj.get("id").and_then(serde_json::Value::as_str) == in_id);
        }
        in_id.is_some() && obj.get("id").and_then(serde_json::Value::as_str) == in_id
    }) && let Some(ex_obj) = existing.as_object_mut()
    {
        for (key, value) in in_obj {
            if matches!(key.as_str(), "text" | "summary" | "data")
                && let Some(delta_str) = value.as_str()
            {
                if let Some(serde_json::Value::String(existing_str)) = ex_obj.get_mut(key) {
                    existing_str.push_str(delta_str);
                } else {
                    ex_obj.insert(key.clone(), serde_json::Value::String(delta_str.to_owned()));
                }
            } else if !value.is_null()
                && (!ex_obj.contains_key(key)
                    || matches!(key.as_str(), "signature" | "format" | "id"))
            {
                ex_obj.insert(key.clone(), value.clone());
            }
        }
        return;
    }

    acc.push(incoming);
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream;
    use std::pin::pin;
    use xai_grok_sampling_types::{
        ChatChunkChoice, ChatChunkDelta, FinishReason, OpenRouterReasoningDetail, Role,
        ToolCallDelta as ChunkToolCallDelta, ToolCallFunctionDelta, Usage, rs,
    };

    fn rid() -> RequestId {
        RequestId::from("test-req")
    }

    fn make_chunk(deltas: Vec<ChatChunkDelta>) -> ChatCompletionChunk {
        ChatCompletionChunk {
            id: "chunk-1".into(),
            object: "chat.completion.chunk".into(),
            created: 0,
            model: "test-model".into(),
            choices: deltas
                .into_iter()
                .enumerate()
                .map(|(i, delta)| ChatChunkChoice {
                    index: i as u32,
                    delta,
                    finish_reason: None,
                    runinfra: None,
                })
                .collect(),
            usage: None,
            system_fingerprint: None,
        }
    }

    fn text_chunk(text: &str) -> ChatCompletionChunk {
        make_chunk(vec![ChatChunkDelta {
            role: Some(Role::Assistant),
            content: Some(text.to_string()),
            reasoning_content: None,
            reasoning: None,
            reasoning_details: Vec::new(),
            tool_calls: vec![],
            tool_call_id: None,
        }])
    }

    fn final_chunk(reason: FinishReason) -> ChatCompletionChunk {
        let mut chunk = make_chunk(vec![ChatChunkDelta::default()]);
        chunk.choices[0].finish_reason = Some(reason);
        chunk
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
    async fn empty_stream_yields_started_then_retryable_failure() {
        let raw = stream::iter(Vec::<Result<ChatCompletionChunk, SamplingError>>::new()).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        assert_eq!(events.len(), 2);
        assert!(matches!(events[0], SamplingEvent::StreamStarted { .. }));
        assert!(matches!(&events[1], SamplingEvent::Failed { error, .. } if error.is_retryable));
    }

    #[tokio::test]
    async fn text_only_stream_emits_first_token_then_channel_tokens_then_completed() {
        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(text_chunk("Hello, ")),
            Ok(text_chunk("world!")),
            Ok(final_chunk(FinishReason::Stop)),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        // Expected sequence: StreamStarted, FirstToken, ChannelToken(Text)
        // x 2, Completed.
        assert!(matches!(events[0], SamplingEvent::StreamStarted { .. }));
        assert!(matches!(events[1], SamplingEvent::FirstToken { .. }));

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
        assert_eq!(text_tokens, vec!["Hello, ", "world!"]);

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                let a = response.assistant().expect("assistant item present");
                assert_eq!(a.content.as_ref(), "Hello, world!");
                assert_eq!(response.stop_reason, Some(StopReason::Stop));
                assert_eq!(response.message_chunks_emitted, 2);
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn partial_text_at_eof_without_finish_reason_fails() {
        let raw = stream::iter(vec![Ok(text_chunk("partial"))]).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;
        assert!(events.iter().any(
            |event| matches!(event, SamplingEvent::ChannelToken { text, .. } if text == "partial")
        ));
        assert!(
            matches!(events.last(), Some(SamplingEvent::Failed { error, .. }) if error.is_retryable)
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, SamplingEvent::Completed { .. }))
        );
    }

    #[tokio::test]
    async fn reasoning_chunk_emits_reasoning_channel_and_first_token_once() {
        let mut reasoning_chunk = make_chunk(vec![ChatChunkDelta {
            role: Some(Role::Assistant),
            content: None,
            reasoning_content: Some("thinking...".into()),
            reasoning: None,
            reasoning_details: Vec::new(),
            tool_calls: vec![],
            tool_call_id: None,
        }]);
        reasoning_chunk.choices[0].finish_reason = None;

        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(reasoning_chunk),
            Ok(text_chunk("done")),
            Ok(final_chunk(FinishReason::Stop)),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        // FirstToken should appear exactly once.
        let first_token_count = events
            .iter()
            .filter(|e| matches!(e, SamplingEvent::FirstToken { .. }))
            .count();
        assert_eq!(first_token_count, 1);

        let mut saw_reasoning = false;
        let mut saw_text = false;
        for e in &events {
            if let SamplingEvent::ChannelToken { channel, text, .. } = e {
                match channel {
                    SamplingChannel::Reasoning => {
                        assert_eq!(text, "thinking...");
                        saw_reasoning = true;
                    }
                    SamplingChannel::Text => {
                        assert_eq!(text, "done");
                        saw_text = true;
                    }
                    SamplingChannel::Narration => {
                        panic!("chat completions never emits narration tokens")
                    }
                }
            }
        }
        assert!(saw_reasoning && saw_text);

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                let r = response
                    .reasoning_items()
                    .next()
                    .expect("reasoning sibling preserved");
                let rs::SummaryPart::SummaryText(t) = &r.summary[0];
                assert_eq!(t.text, "thinking...");
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    /// OpenRouter streams reasoning as `delta.reasoning` (not the DeepSeek-style
    /// `reasoning_content`). The parser must fall back to it so thought chunks
    /// render and the reasoning sibling is preserved.
    #[tokio::test]
    async fn openrouter_reasoning_field_emits_reasoning_channel() {
        let mut reasoning_chunk = make_chunk(vec![ChatChunkDelta {
            role: Some(Role::Assistant),
            content: None,
            reasoning_content: None,
            reasoning: Some("openrouter thinking".into()),
            reasoning_details: Vec::new(),
            tool_calls: vec![],
            tool_call_id: None,
        }]);
        reasoning_chunk.choices[0].finish_reason = None;

        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(reasoning_chunk),
            Ok(text_chunk("done")),
            Ok(final_chunk(FinishReason::Stop)),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        let mut saw_reasoning = false;
        for e in &events {
            if let SamplingEvent::ChannelToken {
                channel: SamplingChannel::Reasoning,
                text,
                ..
            } = e
            {
                assert_eq!(text, "openrouter thinking");
                saw_reasoning = true;
            }
        }
        assert!(
            saw_reasoning,
            "delta.reasoning must reach the Reasoning channel"
        );

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                let r = response
                    .reasoning_items()
                    .next()
                    .expect("reasoning sibling preserved from delta.reasoning");
                let rs::SummaryPart::SummaryText(t) = &r.summary[0];
                assert_eq!(t.text, "openrouter thinking");
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    /// OpenRouter (and other Chat Completions gateways) stream reasoning as
    /// token-sized deltas whose leading space is the word separator. Trimming
    /// each chunk concatenates words (`"Now" + " I"` → `"NowI"`).
    #[tokio::test]
    async fn reasoning_deltas_preserve_leading_spaces() {
        fn reasoning_chunk(text: &str) -> ChatCompletionChunk {
            let mut chunk = make_chunk(vec![ChatChunkDelta {
                role: Some(Role::Assistant),
                content: None,
                reasoning_content: None,
                reasoning: Some(text.to_string()),
                reasoning_details: Vec::new(),
                tool_calls: vec![],
                tool_call_id: None,
            }]);
            chunk.choices[0].finish_reason = None;
            chunk
        }

        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(reasoning_chunk("Now")),
            Ok(reasoning_chunk(" I")),
            Ok(reasoning_chunk(" have")),
            Ok(text_chunk("done")),
            Ok(final_chunk(FinishReason::Stop)),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        let reasoning: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                SamplingEvent::ChannelToken {
                    channel: SamplingChannel::Reasoning,
                    text,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, ["Now", " I", " have"]);

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                let r = response
                    .reasoning_items()
                    .next()
                    .expect("reasoning sibling preserved");
                let rs::SummaryPart::SummaryText(t) = &r.summary[0];
                assert_eq!(t.text, "Now I have");
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    /// OpenRouter structured `reasoning_details` entries with text variants
    /// must also feed the Reasoning channel.
    #[tokio::test]
    async fn openrouter_reasoning_details_emit_reasoning_channel() {
        let mut reasoning_chunk = make_chunk(vec![ChatChunkDelta {
            role: Some(Role::Assistant),
            content: None,
            reasoning_content: None,
            reasoning: None,
            reasoning_details: vec![OpenRouterReasoningDetail {
                r#type: "reasoning.text".into(),
                text: Some("details thinking".into()),
                summary: None,
                extra: Default::default(),
            }],
            tool_calls: vec![],
            tool_call_id: None,
        }]);
        reasoning_chunk.choices[0].finish_reason = None;

        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(reasoning_chunk),
            Ok(text_chunk("done")),
            Ok(final_chunk(FinishReason::Stop)),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        let mut saw_reasoning = false;
        for e in &events {
            if let SamplingEvent::ChannelToken {
                channel: SamplingChannel::Reasoning,
                text,
                ..
            } = e
            {
                assert_eq!(text, "details thinking");
                saw_reasoning = true;
            }
        }
        assert!(
            saw_reasoning,
            "delta.reasoning_details text must reach the Reasoning channel"
        );
    }

    /// When the usage chunk omits `completion_tokens_details.reasoning_tokens`
    /// (OpenRouter does this), the streamed reasoning text backs into a
    /// non-zero estimate instead of reporting 0.
    #[tokio::test]
    async fn reasoning_tokens_fall_back_to_stream_estimate_when_usage_omits_detail() {
        let mut reasoning_chunk = make_chunk(vec![ChatChunkDelta {
            role: Some(Role::Assistant),
            content: None,
            reasoning_content: None,
            reasoning: Some("x".repeat(400)),
            reasoning_details: Vec::new(),
            tool_calls: vec![],
            tool_call_id: None,
        }]);
        reasoning_chunk.choices[0].finish_reason = None;

        let mut chunk_with_usage = make_chunk(vec![ChatChunkDelta::default()]);
        chunk_with_usage.usage = Some(Usage {
            prompt_tokens: 100,
            completion_tokens: 150,
            total_tokens: 250,
            ..Default::default()
        });

        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(reasoning_chunk),
            Ok(text_chunk("done")),
            Ok(chunk_with_usage),
            Ok(final_chunk(FinishReason::Stop)),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                let u = response.usage.as_ref().expect("usage extracted");
                assert_eq!(
                    u.reasoning_tokens, 100,
                    "400 chars / 4 = 100 estimated reasoning tokens"
                );
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn length_finish_completes_with_length_stop() {
        let raw = stream::iter::<Vec<Result<ChatCompletionChunk, SamplingError>>>(vec![
            Ok(text_chunk("truncated answ")),
            Ok(final_chunk(FinishReason::Length)),
        ])
        .boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert_eq!(response.stop_reason, Some(StopReason::Length));
                assert_eq!(response.assistant_text(), "truncated answ");
            }
            other => panic!("expected Completed(Length), got {other:?}"),
        }
    }

    /// A truncated tool call retains its length stop for the common salvage gate.
    #[tokio::test]
    async fn tool_calls_override_length_finish() {
        let tool_chunk = make_chunk(vec![ChatChunkDelta {
            role: None,
            content: None,
            reasoning_content: None,
            reasoning: None,
            reasoning_details: Vec::new(),
            tool_calls: vec![ChunkToolCallDelta {
                index: 0,
                id: Some("call_cut".into()),
                kind: Some("function".into()),
                function: Some(ToolCallFunctionDelta {
                    name: Some("do_thing".into()),
                    arguments: Some("{\"x\": \"trunc".into()),
                }),
                extra_content: None,
            }],
            tool_call_id: None,
        }]);
        let raw = stream::iter::<Vec<Result<ChatCompletionChunk, SamplingError>>>(vec![
            Ok(tool_chunk),
            Ok(final_chunk(FinishReason::Length)),
        ])
        .boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert_eq!(response.stop_reason, Some(StopReason::Length));
                assert_eq!(response.tool_calls().len(), 1);
                assert_eq!(
                    xai_grok_sampling_types::LengthPolicy::default().verdict(response),
                    xai_grok_sampling_types::LengthVerdict::Fail,
                );
            }
            other => panic!("expected Completed(ToolCalls), got {other:?}"),
        }
    }

    #[tokio::test]
    async fn openrouter_reasoning_wire_fields_do_not_duplicate_tokens() {
        let chunk = |delta: serde_json::Value| {
            serde_json::from_value::<ChatCompletionChunk>(serde_json::json!({
                "id": "chunk-or",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "anthropic/claude-sonnet-4",
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": null
                }]
            }))
            .expect("OpenRouter reasoning delta deserializes")
        };

        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(chunk(serde_json::json!({
                "role": "assistant",
                "reasoning_content": null,
                "reasoning": "gateway",
                "reasoning_details": [{"type": "reasoning.text", "text": "gateway"}]
            }))),
            Ok(chunk(serde_json::json!({
                "reasoning_content": " thoughts",
                "reasoning": " duplicate thoughts"
            }))),
            Ok(text_chunk("done")),
            Ok(final_chunk(FinishReason::Stop)),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        let reasoning_tokens: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                SamplingEvent::ChannelToken {
                    channel: SamplingChannel::Reasoning,
                    text,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning_tokens, vec!["gateway", " thoughts"]);
        match events.last().expect("terminal event") {
            SamplingEvent::Completed { response, .. } => {
                let reasoning = response
                    .reasoning_items()
                    .next()
                    .expect("reasoning sibling");
                let rs::SummaryPart::SummaryText(text) = &reasoning.summary[0];
                assert_eq!(text.text, "gateway thoughts");
                assert_eq!(response.assistant_text(), "done");
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn tool_call_stream_emits_deltas_and_assembles_final_call() {
        // First chunk has id + name + part of arguments.
        let chunk1 = make_chunk(vec![ChatChunkDelta {
            role: None,
            content: None,
            reasoning_content: None,
            reasoning: None,
            reasoning_details: Vec::new(),
            tool_calls: vec![ChunkToolCallDelta {
                index: 0,
                id: Some("call_abc".into()),
                kind: Some("function".into()),
                function: Some(ToolCallFunctionDelta {
                    name: Some("do_thing".into()),
                    arguments: Some("{\"x\":".into()),
                }),
                extra_content: None,
            }],
            tool_call_id: None,
        }]);
        // Second chunk has only argument fragment.
        let chunk2 = make_chunk(vec![ChatChunkDelta {
            role: None,
            content: None,
            reasoning_content: None,
            reasoning: None,
            reasoning_details: Vec::new(),
            tool_calls: vec![ChunkToolCallDelta {
                index: 0,
                id: None,
                kind: None,
                function: Some(ToolCallFunctionDelta {
                    name: None,
                    arguments: Some("1}".into()),
                }),
                extra_content: None,
            }],
            tool_call_id: None,
        }]);

        let raw = stream::iter::<Vec<Result<ChatCompletionChunk, SamplingError>>>(vec![
            Ok(chunk1),
            Ok(chunk2),
            Ok(final_chunk(FinishReason::ToolCalls)),
        ])
        .boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        let deltas: Vec<_> = events
            .iter()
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
            .collect();

        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[0].0, 0);
        assert_eq!(deltas[0].1.as_deref(), Some("call_abc"));
        assert_eq!(deltas[0].2.as_deref(), Some("do_thing"));
        assert_eq!(deltas[0].3.as_deref(), Some("{\"x\":"));
        assert_eq!(deltas[1].1, None);
        assert_eq!(deltas[1].2, None);
        assert_eq!(deltas[1].3.as_deref(), Some("1}"));

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                let calls = response.tool_calls();
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id.as_ref(), "call_abc");
                assert_eq!(calls[0].name, "do_thing");
                assert_eq!(calls[0].arguments.as_ref(), "{\"x\":1}");
                // Tool calls force ToolCalls stop reason.
                assert_eq!(response.stop_reason, Some(StopReason::ToolCalls));
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn mid_stream_error_yields_failed_no_completed() {
        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(text_chunk("hi")),
            Err(SamplingError::EventStreamError("conn reset".into())),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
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
        // A stream that yields one chunk then hangs forever.
        let raw = stream::iter(vec![Ok(text_chunk("hello"))])
            .chain(stream::pending())
            .boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_millis(100),
        ))
        .await;

        // Stream should emit StreamStarted, FirstToken, ChannelToken
        // then Failed(IdleTimeout) when the stall hits the deadline.
        match events.last().unwrap() {
            SamplingEvent::Failed { error, .. } => {
                assert_eq!(error.kind, crate::events::SamplingErrorKind::IdleTimeout);
            }
            other => panic!("expected Failed(IdleTimeout), got {other:?}"),
        }
    }

    #[tokio::test]
    async fn model_metadata_yielded_after_stream_started() {
        let raw = stream::iter(Vec::<Result<ChatCompletionChunk, SamplingError>>::new()).boxed();
        let metadata = ResponseModelMetadata {
            context_window: Some(8192),
            max_completion_tokens: Some(4096),
            models_etag: None,
        };
        let events = collect(stream_chat_completions(
            raw,
            Some(metadata.clone()),
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        assert!(matches!(events[0], SamplingEvent::StreamStarted { .. }));
        match &events[1] {
            SamplingEvent::ModelMetadata { metadata: m, .. } => {
                assert_eq!(m.context_window, Some(8192));
                assert_eq!(m.max_completion_tokens, Some(4096));
            }
            other => panic!("expected ModelMetadata second, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn usage_is_extracted_from_chunk() {
        let mut chunk_with_usage = make_chunk(vec![ChatChunkDelta::default()]);
        chunk_with_usage.usage = Some(Usage {
            prompt_tokens: 100,
            completion_tokens: 50,
            total_tokens: 150,
            ..Default::default()
        });

        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(text_chunk("ok")),
            Ok(chunk_with_usage),
            Ok(final_chunk(FinishReason::Stop)),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                let u = response.usage.as_ref().expect("usage extracted");
                assert_eq!(u.prompt_tokens, 100);
                assert_eq!(u.completion_tokens, 50);
                assert_eq!(u.total_tokens, 150);
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    /// Server-reported cost lands on the response; the REST mapper's `0`
    /// backfill means "unreported" and must yield `None`.
    #[tokio::test]
    async fn cost_is_extracted_and_zero_is_unreported() {
        for (wire, expected) in [(Some(78), Some(78)), (Some(0), None), (None, None)] {
            let mut chunk_with_usage = make_chunk(vec![ChatChunkDelta::default()]);
            chunk_with_usage.usage = Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                cost_in_usd_ticks: wire,
                ..Default::default()
            });
            let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
                Ok(text_chunk("ok")),
                Ok(chunk_with_usage),
                Ok(final_chunk(FinishReason::Stop)),
            ];
            let raw = stream::iter(chunks).boxed();
            let events = collect(stream_chat_completions(
                raw,
                None,
                rid(),
                Duration::from_secs(60),
            ))
            .await;
            match events.last().unwrap() {
                SamplingEvent::Completed { response, .. } => {
                    assert_eq!(response.cost_usd_ticks, expected, "wire {wire:?}");
                }
                other => panic!("expected Completed, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn later_missing_cost_does_not_clobber_earlier_ticks() {
        let mut first = make_chunk(vec![ChatChunkDelta::default()]);
        first.usage = Some(Usage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            cost_in_usd_ticks: Some(99),
            ..Default::default()
        });
        let mut second = make_chunk(vec![ChatChunkDelta::default()]);
        second.usage = Some(Usage {
            prompt_tokens: 12,
            completion_tokens: 6,
            total_tokens: 18,
            cost_in_usd_ticks: Some(0),
            ..Default::default()
        });
        let chunks: Vec<Result<ChatCompletionChunk, SamplingError>> = vec![
            Ok(text_chunk("ok")),
            Ok(first),
            Ok(second),
            Ok(final_chunk(FinishReason::Stop)),
        ];
        let raw = stream::iter(chunks).boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;
        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                assert_eq!(response.cost_usd_ticks, Some(99));
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    fn tool_delta_chunk(
        index: u32,
        id: Option<&str>,
        name: Option<&str>,
        args: Option<&str>,
    ) -> ChatCompletionChunk {
        make_chunk(vec![ChatChunkDelta {
            role: None,
            content: None,
            reasoning_content: None,
            reasoning: None,
            reasoning_details: Vec::new(),
            tool_calls: vec![ChunkToolCallDelta {
                index,
                id: id.map(Into::into),
                kind: None,
                function: Some(ToolCallFunctionDelta {
                    name: name.map(Into::into),
                    arguments: args.map(Into::into),
                }),
                extra_content: None,
            }],
            tool_call_id: None,
        }])
    }

    fn completes(evs: &[SamplingEvent]) -> Vec<u32> {
        evs.iter()
            .filter_map(|e| match e {
                SamplingEvent::ToolCallArgumentsComplete { tool_index, .. } => Some(*tool_index),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn interleaved_tool_calls_complete_only_after_their_last_fragments() {
        let raw = stream::iter(vec![
            Ok(tool_delta_chunk(
                0,
                Some("call_a"),
                Some("first"),
                Some("{\"a\":"),
            )),
            Ok(tool_delta_chunk(
                1,
                Some("call_b"),
                Some("second"),
                Some("{}"),
            )),
            Ok(tool_delta_chunk(0, None, None, Some("1}"))),
            Ok(final_chunk(FinishReason::ToolCalls)),
        ])
        .boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        assert_eq!(completes(&events), vec![0, 1]);
        let final_first_call_delta = events
            .iter()
            .rposition(|event| {
                matches!(
                    event,
                    SamplingEvent::ToolCallDelta {
                        tool_index: 0,
                        arguments_delta: Some(arguments),
                        ..
                    } if arguments == "1}"
                )
            })
            .unwrap();
        let first_call_completion = events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    SamplingEvent::ToolCallArgumentsComplete { tool_index: 0, .. }
                )
            })
            .unwrap();
        assert!(final_first_call_delta < first_call_completion);

        match events.last().unwrap() {
            SamplingEvent::Completed { response, .. } => {
                let calls = response.tool_calls();
                assert_eq!(calls.len(), 2);
                assert_eq!(calls[0].arguments.as_ref(), "{\"a\":1}");
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn tool_call_at_eof_without_finish_reason_fails_without_finalizing() {
        let raw = stream::iter(vec![Ok(tool_delta_chunk(
            0,
            Some("call_z"),
            Some("solo"),
            Some("{}"),
        ))])
        .boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;
        assert!(completes(&events).is_empty());
        assert!(
            matches!(events.last(), Some(SamplingEvent::Failed { error, .. }) if error.is_retryable)
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, SamplingEvent::Completed { .. }))
        );
    }

    #[tokio::test]
    async fn interrupted_parallel_tool_calls_never_emit_completion() {
        let raw = stream::iter(vec![
            Ok(tool_delta_chunk(
                0,
                Some("call_a"),
                Some("first"),
                Some("{"),
            )),
            Ok(tool_delta_chunk(
                1,
                Some("call_b"),
                Some("second"),
                Some("{"),
            )),
            Err(SamplingError::EventStreamError("connection closed".into())),
        ])
        .boxed();
        let events = collect(stream_chat_completions(
            raw,
            None,
            rid(),
            Duration::from_secs(60),
        ))
        .await;

        assert!(completes(&events).is_empty());
        assert!(matches!(events.last(), Some(SamplingEvent::Failed { .. })));
    }

    #[test]
    fn merge_reasoning_detail_coalesces_chunked_openrouter_deltas() {
        let mut acc = Vec::new();
        merge_reasoning_detail(
            &mut acc,
            serde_json::json!({"type": "reasoning.text", "index": 0, "id": "r1", "text": "step 1 "}),
        );
        merge_reasoning_detail(
            &mut acc,
            serde_json::json!({"type": "reasoning.text", "index": 0, "id": "r1", "text": "step 2"}),
        );
        merge_reasoning_detail(
            &mut acc,
            serde_json::json!({"type": "reasoning.text", "index": 0, "id": "r1", "signature": "sig-abc"}),
        );
        merge_reasoning_detail(
            &mut acc,
            serde_json::json!({"type": "reasoning.encrypted", "index": 1, "data": "enc-blob"}),
        );

        assert_eq!(acc.len(), 2);
        assert_eq!(acc[0]["text"], "step 1 step 2");
        assert_eq!(acc[0]["signature"], "sig-abc");
        assert_eq!(acc[1]["data"], "enc-blob");
    }
}
