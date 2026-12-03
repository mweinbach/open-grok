//! Stateful Gemini Interactions chaining over a mock `/v1/interactions`.
//!
//! Each test uses its own API key so the process-wide chain registry never
//! lets one test's stored interactions leak into another's scope.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::post;
use serde_json::Value;
use tokio::net::TcpListener;
use xai_grok_sampler::{AuthScheme, SamplerConfig, SamplingClient};
use xai_grok_sampling_types::gemini_interactions::{
    InteractionContent, InteractionSseEvent, InteractionStatus, PartialInteraction, Step,
};
use xai_grok_sampling_types::{
    ApiBackend, ContentPart, ConversationItem, ConversationRequest, ModelProvider,
    ModelWireCapabilities, ToolResultItem, UserItem,
};

/// One scripted reply: an HTTP error status, or a completed interaction.
#[derive(Clone)]
enum Reply {
    Status(StatusCode),
    ToolCall {
        id: &'static str,
        call: &'static str,
    },
    Text {
        id: &'static str,
        text: &'static str,
    },
}

fn sse(events: Vec<InteractionSseEvent>) -> String {
    events
        .into_iter()
        .map(|event| format!("data: {}\n\n", serde_json::to_string(&event).unwrap()))
        .collect()
}

fn created(id: &str) -> InteractionSseEvent {
    InteractionSseEvent::InteractionCreated {
        interaction: PartialInteraction {
            id: Some(id.to_owned()),
            model: Some("gemini-test".to_owned()),
            status: Some(InteractionStatus::InProgress),
            usage: None,
        },
        event_id: None,
    }
}

fn completed(status: InteractionStatus) -> InteractionSseEvent {
    InteractionSseEvent::InteractionCompleted {
        interaction: PartialInteraction {
            status: Some(status),
            ..Default::default()
        },
        event_id: None,
    }
}

fn render(reply: &Reply) -> axum::response::Response {
    let body = match reply {
        Reply::Status(status) => {
            return (*status, r#"{"error":{"message":"interaction not found"}}"#).into_response();
        }
        Reply::ToolCall { id, call } => sse(vec![
            created(id),
            InteractionSseEvent::StepStart {
                index: 0,
                step: Step::FunctionCall {
                    id: (*call).to_owned(),
                    name: "read_file".to_owned(),
                    arguments: serde_json::json!({ "path": "a.rs" }),
                    signature: None,
                },
                event_id: None,
            },
            InteractionSseEvent::StepStop {
                index: 0,
                usage: None,
                step_usage: None,
                event_id: None,
            },
            completed(InteractionStatus::RequiresAction),
        ]),
        Reply::Text { id, text } => sse(vec![
            created(id),
            InteractionSseEvent::StepStart {
                index: 0,
                step: Step::ModelOutput {
                    content: vec![InteractionContent::text(*text)],
                },
                event_id: None,
            },
            InteractionSseEvent::StepStop {
                index: 0,
                usage: None,
                step_usage: None,
                event_id: None,
            },
            completed(InteractionStatus::Completed),
        ]),
    };
    ([("content-type", "text/event-stream")], body).into_response()
}

/// Serve `replies` in order and capture every request body.
async fn mock(replies: Vec<Reply>) -> (String, Arc<Mutex<Vec<Value>>>) {
    let bodies: Arc<Mutex<Vec<Value>>> = Arc::default();
    let sink = Arc::clone(&bodies);
    let replies = Arc::new(replies);
    let next = Arc::new(AtomicUsize::new(0));
    let app = Router::new().route(
        "/v1/interactions",
        post(move |body: axum::Json<Value>| {
            let sink = Arc::clone(&sink);
            let replies = Arc::clone(&replies);
            let next = Arc::clone(&next);
            async move {
                sink.lock().unwrap().push(body.0);
                let index = next.fetch_add(1, Ordering::SeqCst);
                render(&replies[index.min(replies.len() - 1)])
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/v1"), bodies)
}

fn client(base_url: &str, api_key: &str, stateful: bool) -> SamplingClient {
    let mut config = SamplerConfig {
        api_key: Some(api_key.to_owned()),
        base_url: base_url.to_owned(),
        model: "gemini-test".to_owned(),
        api_backend: ApiBackend::GeminiInteractions,
        provider: ModelProvider::Gemini,
        auth_scheme: AuthScheme::XGoogApiKey,
        max_retries: Some(0),
        ..SamplerConfig::default()
    };
    ModelWireCapabilities {
        gemini_stateful_interactions: stateful,
        ..Default::default()
    }
    .stamp_headers(&mut config.extra_headers);
    SamplingClient::new(config).expect("client builds")
}

fn user(text: &str) -> ConversationItem {
    ConversationItem::User(UserItem {
        content: vec![ContentPart::Text {
            text: Arc::from(text),
        }],
        ..Default::default()
    })
}

fn tool_result(call_id: &str) -> ConversationItem {
    ConversationItem::ToolResult(ToolResultItem {
        tool_call_id: call_id.to_owned(),
        content: Arc::from("fn main() {}"),
        images: Vec::new(),
        ordered_content: Vec::new(),
    })
}

fn request(items: &[ConversationItem]) -> ConversationRequest {
    ConversationRequest {
        items: items.to_vec(),
        ..Default::default()
    }
}

fn steps(body: &Value) -> Vec<String> {
    body["input"]
        .as_array()
        .expect("step input")
        .iter()
        .map(|step| step["type"].as_str().unwrap_or_default().to_owned())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stateful_route_chains_turns_and_sends_only_new_steps() {
    let (base_url, bodies) = mock(vec![
        Reply::ToolCall {
            id: "int-1",
            call: "call-1",
        },
        Reply::Text {
            id: "int-2",
            text: "Done.",
        },
    ])
    .await;
    let client = client(&base_url, "key-chain-happy", true);

    let mut history = vec![user("read a.rs")];
    let first = client
        .conversation_collect(request(&history))
        .await
        .expect("first turn");
    history.extend(first.items);
    history.push(tool_result("call-1"));
    client
        .conversation_collect(request(&history))
        .await
        .expect("second turn");

    let bodies = bodies.lock().unwrap();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["store"], true);
    assert!(bodies[0].get("previous_interaction_id").is_none());
    assert_eq!(steps(&bodies[0]), ["user_input"]);

    assert_eq!(bodies[1]["store"], true);
    assert_eq!(bodies[1]["previous_interaction_id"], "int-1");
    assert_eq!(steps(&bodies[1]), ["function_result"]);
    assert_eq!(bodies[1]["input"][0]["call_id"], "call-1");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rejected_interaction_falls_back_to_one_full_replay() {
    let (base_url, bodies) = mock(vec![
        Reply::ToolCall {
            id: "int-1",
            call: "call-1",
        },
        Reply::Status(StatusCode::NOT_FOUND),
        Reply::Text {
            id: "int-2",
            text: "Done.",
        },
    ])
    .await;
    let client = client(&base_url, "key-chain-expired", true);

    let mut history = vec![user("read a.rs")];
    let first = client
        .conversation_collect(request(&history))
        .await
        .expect("first turn");
    history.extend(first.items);
    history.push(tool_result("call-1"));
    let second = client
        .conversation_collect(request(&history))
        .await
        .expect("fallback replay succeeds");
    assert_eq!(
        second.assistant().map(|a| a.content.as_ref()),
        Some("Done.")
    );

    let bodies = bodies.lock().unwrap();
    assert_eq!(bodies.len(), 3);
    assert_eq!(bodies[1]["previous_interaction_id"], "int-1");
    assert!(bodies[2].get("previous_interaction_id").is_none());
    assert_eq!(bodies[2]["store"], true);
    assert_eq!(
        steps(&bodies[2]),
        ["user_input", "thought", "function_call", "function_result"]
    );
    // The mock call carried no signature, so the replay uses Google's
    // placeholder rather than sending an unsigned call.
    assert_eq!(
        bodies[2]["input"][1]["signature"],
        "skip_thought_signature_validator"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unstamped_route_stays_stateless() {
    let (base_url, bodies) = mock(vec![
        Reply::ToolCall {
            id: "int-1",
            call: "call-1",
        },
        Reply::Text {
            id: "int-2",
            text: "Done.",
        },
    ])
    .await;
    let client = client(&base_url, "key-chain-off", false);

    let mut history = vec![user("read a.rs")];
    let first = client
        .conversation_collect(request(&history))
        .await
        .expect("first turn");
    history.extend(first.items);
    history.push(tool_result("call-1"));
    client
        .conversation_collect(request(&history))
        .await
        .expect("second turn");

    let bodies = bodies.lock().unwrap();
    for body in bodies.iter() {
        assert_eq!(body["store"], false);
        assert!(body.get("previous_interaction_id").is_none());
    }
    assert_eq!(
        steps(&bodies[1]),
        ["user_input", "thought", "function_call", "function_result"]
    );
    // The mock call carried no signature, so the replay uses Google's
    // placeholder rather than sending an unsigned call.
    assert_eq!(
        bodies[1]["input"][1]["signature"],
        "skip_thought_signature_validator"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rewound_history_starts_a_fresh_interaction() {
    let (base_url, bodies) = mock(vec![
        Reply::ToolCall {
            id: "int-1",
            call: "call-1",
        },
        Reply::Text {
            id: "int-2",
            text: "Done.",
        },
    ])
    .await;
    let client = client(&base_url, "key-chain-rewind", true);

    client
        .conversation_collect(request(&[user("read a.rs")]))
        .await
        .expect("first turn");
    // The stored tool call was rewound away; the user asked something else.
    client
        .conversation_collect(request(&[user("read a.rs"), user("never mind")]))
        .await
        .expect("second turn");

    let bodies = bodies.lock().unwrap();
    assert!(bodies[1].get("previous_interaction_id").is_none());
    assert_eq!(steps(&bodies[1]), ["user_input", "user_input"]);
}
