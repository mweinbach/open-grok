//! Unit tests for the Gemini Interactions API L2 stream transform.

use super::*;
use futures_util::stream;
use xai_grok_sampling_types::ModelProvider;
use xai_grok_sampling_types::gemini_interactions::{
    InteractionContent, InteractionError, InteractionSseEvent, InteractionStatus, InteractionUsage,
    PartialInteraction, Step, StepDeltaData,
};

fn rid() -> RequestId {
    RequestId::from("interactions-test")
}

#[tokio::test]
async fn streams_thought_signature_text_and_incremental_function_call() {
    let raw_events = vec![
        Ok(InteractionSseEvent::InteractionCreated {
            interaction: PartialInteraction {
                id: Some("v1_int_42".to_owned()),
                model: Some("gemini-4-hydrogen".to_owned()),
                status: Some(InteractionStatus::InProgress),
                usage: None,
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepStart {
            index: 0,
            step: Step::Thought {
                signature: None,
                summary: None,
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepDelta {
            index: 0,
            delta: StepDeltaData::ThoughtSummary {
                content: Some(InteractionContent::text("Need to inspect image")),
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepDelta {
            index: 0,
            delta: StepDeltaData::ThoughtSignature {
                signature: "sig_abc123".to_owned(),
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepStop {
            index: 0,
            usage: None,
            step_usage: None,
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepStart {
            index: 1,
            step: Step::ModelOutput { content: vec![] },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepDelta {
            index: 1,
            delta: StepDeltaData::Text {
                text: "Reading ".to_owned(),
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepDelta {
            index: 1,
            delta: StepDeltaData::Text {
                text: "file.".to_owned(),
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepStop {
            index: 1,
            usage: None,
            step_usage: None,
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepStart {
            index: 2,
            step: Step::FunctionCall {
                id: "call_7".to_owned(),
                name: "read".to_owned(),
                arguments: serde_json::json!({}),
                signature: None,
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepDelta {
            index: 2,
            delta: StepDeltaData::ArgumentsDelta {
                arguments: "{\"path\":".to_owned(),
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepDelta {
            index: 2,
            delta: StepDeltaData::ArgumentsDelta {
                arguments: "\"pic.png\"}".to_owned(),
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepStop {
            index: 2,
            usage: None,
            step_usage: None,
            event_id: None,
        }),
        Ok(InteractionSseEvent::InteractionCompleted {
            interaction: PartialInteraction {
                id: Some("v1_int_42".to_owned()),
                model: Some("gemini-4-hydrogen".to_owned()),
                status: Some(InteractionStatus::RequiresAction),
                usage: Some(InteractionUsage {
                    total_input_tokens: Some(120),
                    total_cached_tokens: Some(80),
                    total_output_tokens: Some(30),
                    total_thought_tokens: Some(45),
                    total_tokens: Some(195),
                    ..Default::default()
                }),
            },
            event_id: None,
        }),
    ];

    let raw = stream::iter(raw_events).boxed();
    let events: Vec<SamplingEvent> = stream_gemini_interactions_for_provider(
        raw,
        None,
        rid(),
        Duration::from_secs(5),
        Some(ModelProvider::Gemini),
    )
    .collect()
    .await;

    let completed = events
        .iter()
        .find_map(|e| match e {
            SamplingEvent::Completed { response, .. } => Some(response),
            _ => None,
        })
        .expect("expected Completed event");

    assert_eq!(completed.stop_reason, Some(StopReason::ToolCalls));
    assert_eq!(completed.message_id.as_deref(), Some("v1_int_42"));
    let usage = completed.usage.as_ref().expect("usage");
    assert_eq!(usage.prompt_tokens, 120);
    assert_eq!(usage.cached_prompt_tokens, 80);
    assert_eq!(usage.completion_tokens, 30);
    assert_eq!(usage.reasoning_tokens, 45);
    assert_eq!(usage.total_tokens, 195);

    assert_eq!(completed.items.len(), 2);
    match &completed.items[0] {
        ConversationItem::Reasoning(r) => {
            let expected_sig = xai_grok_sampling_types::encode_thought_signature(
                ModelProvider::Gemini,
                "sig_abc123",
            );
            assert_eq!(r.encrypted_content.as_deref(), Some(expected_sig.as_str()));
        }
        other => panic!("expected Reasoning, got {other:?}"),
    }
    match &completed.items[1] {
        ConversationItem::Assistant(a) => {
            assert_eq!(a.content.as_ref(), "Reading file.");
            assert_eq!(a.tool_calls.len(), 1);
            assert_eq!(a.tool_calls[0].id.as_ref(), "call_7");
            assert_eq!(a.tool_calls[0].name, "read");
            assert_eq!(a.tool_calls[0].arguments.as_ref(), r#"{"path":"pic.png"}"#);
        }
        other => panic!("expected Assistant, got {other:?}"),
    }
}

#[tokio::test]
async fn sse_error_event_emits_failed() {
    let raw = stream::iter(vec![Ok(InteractionSseEvent::Error {
        error: Some(InteractionError {
            code: Some("invalid_argument".to_owned()),
            message: Some("bad step".to_owned()),
        }),
        event_id: None,
    })])
    .boxed();

    let events: Vec<SamplingEvent> =
        stream_gemini_interactions(raw, None, rid(), Duration::from_secs(5))
            .collect()
            .await;

    assert!(events.iter().any(|e| matches!(
        e,
        SamplingEvent::Failed { error, .. } if error.message.contains("bad step")
    )));
}

#[tokio::test]
async fn function_call_step_signature_is_kept_on_the_tool_call() {
    let raw_events = vec![
        Ok(InteractionSseEvent::InteractionCreated {
            interaction: PartialInteraction {
                id: Some("v1_int_sig".to_owned()),
                ..Default::default()
            },
            event_id: None,
        }),
        // The model reasoned (summary only) but signed the call itself.
        Ok(InteractionSseEvent::StepStart {
            index: 0,
            step: Step::Thought {
                signature: None,
                summary: Some(vec![InteractionContent::text("plan")]),
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepStop {
            index: 0,
            usage: None,
            step_usage: None,
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepStart {
            index: 1,
            step: Step::FunctionCall {
                id: "call_1".to_owned(),
                name: "read".to_owned(),
                arguments: serde_json::json!({ "path": "a.rs" }),
                signature: Some("sig_on_call".to_owned()),
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::StepStart {
            index: 2,
            step: Step::FunctionCall {
                id: "call_2".to_owned(),
                name: "read".to_owned(),
                arguments: serde_json::json!({ "path": "b.rs" }),
                signature: None,
            },
            event_id: None,
        }),
        Ok(InteractionSseEvent::InteractionCompleted {
            interaction: PartialInteraction {
                status: Some(InteractionStatus::RequiresAction),
                ..Default::default()
            },
            event_id: None,
        }),
    ];

    let raw = stream::iter(raw_events).boxed();
    let events: Vec<SamplingEvent> = stream_gemini_interactions_for_provider(
        raw,
        None,
        rid(),
        Duration::from_secs(5),
        Some(ModelProvider::Gemini),
    )
    .collect()
    .await;
    let completed = events
        .iter()
        .find_map(|e| match e {
            SamplingEvent::Completed { response, .. } => Some(response),
            _ => None,
        })
        .expect("expected Completed event");
    let assistant = completed.assistant().expect("assistant item");
    let expected =
        xai_grok_sampling_types::encode_thought_signature(ModelProvider::Gemini, "sig_on_call");
    assert_eq!(
        assistant.tool_calls[0].thought_signature.as_deref(),
        Some(expected.as_str())
    );
    assert_eq!(assistant.tool_calls[1].thought_signature, None);

    // Without a known origin the signature is dropped, never replayed raw.
    let raw = stream::iter(vec![Ok(InteractionSseEvent::StepStart {
        index: 0,
        step: Step::FunctionCall {
            id: "call_1".to_owned(),
            name: "read".to_owned(),
            arguments: serde_json::json!({}),
            signature: Some("sig_on_call".to_owned()),
        },
        event_id: None,
    })])
    .boxed();
    let events: Vec<SamplingEvent> =
        stream_gemini_interactions(raw, None, rid(), Duration::from_secs(5))
            .collect()
            .await;
    let completed = events
        .iter()
        .find_map(|e| match e {
            SamplingEvent::Completed { response, .. } => Some(response),
            _ => None,
        })
        .expect("expected Completed event");
    assert_eq!(
        completed.assistant().expect("assistant").tool_calls[0].thought_signature,
        None
    );
}
