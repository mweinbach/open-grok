use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::CellId;
use super::CodeModeNestedToolCall;
use super::CodeModeSessionDelegate;
use super::InProcessCodeModeSession;
use super::NestedToolProgressSink;
use super::NotificationFuture;
use super::RuntimeResponse;
use super::ToolInvocationFuture;
use super::WaitOutcome;
use super::WaitRequest;
use super::WaitToPendingOutcome;
use super::WaitToPendingRequest;
use super::yield_timeout;
use crate::CodeModeToolKind;
use crate::ExecuteRequest;
use crate::ExecuteToPendingOutcome;
use crate::FunctionCallOutputContentItem;
use crate::NestedToolProgress;
use crate::ToolDefinition;
use pretty_assertions::assert_eq;
use serde_json::Value as JsonValue;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use xai_grok_code_mode_protocol::ToolName;

#[test]
fn yield_timeout_adds_grace_only_at_ten_seconds() {
    assert_eq!(yield_timeout(9_999), Duration::from_millis(9_999));
    assert_eq!(yield_timeout(10_000), Duration::from_secs(11));
}

#[tokio::test(start_paused = true)]
async fn execute_waits_for_nested_tool_during_yield_grace() {
    let delegate = Arc::new(ReleasableToolDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());
    let started = service
        .execute(ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"await tools.echo({}); text("done");"#.to_string(),
            yield_time_ms: Some(10_000),
            ..execute_request("")
        })
        .await
        .unwrap();
    let response = tokio::spawn(started.initial_response());
    wait_until_tool_started(&delegate).await;
    tokio::time::advance(Duration::from_millis(10_500)).await;
    delegate.release_tool();
    wait_until_finished(&response).await;

    assert_eq!(
        response.await.unwrap().unwrap(),
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "done".to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test(start_paused = true)]
async fn wait_waits_for_nested_tool_during_yield_grace() {
    let delegate = Arc::new(ReleasableToolDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());
    let initial_response = service
        .execute_to_pending(ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"await tools.echo({}); text("done");"#.to_string(),
            ..execute_request("")
        })
        .await
        .unwrap();
    assert_eq!(
        initial_response,
        ExecuteToPendingOutcome::Pending {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
            pending_tool_call_ids: vec!["tool-1".to_string()],
        }
    );

    let response = service
        .begin_wait(WaitRequest {
            cell_id: cell_id("1"),
            yield_time_ms: 10_000,
        })
        .await;
    let response = tokio::spawn(response);
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_millis(10_500)).await;
    delegate.release_tool();
    wait_until_finished(&response).await;

    assert_eq!(
        response.await.unwrap().unwrap(),
        WaitOutcome::LiveCell(RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "done".to_string(),
            }],
            error_text: None,
        })
    );
}

async fn wait_until_finished<T>(task: &tokio::task::JoinHandle<T>) {
    for _ in 0..10_000 {
        if task.is_finished() {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("code-mode response did not finish while virtual time was held in the grace period");
}

async fn wait_until_tool_started(delegate: &ReleasableToolDelegate) {
    for _ in 0..10_000 {
        if delegate.tool_started.load(Ordering::Acquire) {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("nested code-mode tool did not start");
}

#[derive(Default)]
struct ReleasableToolDelegate {
    tool_release: Notify,
    tool_started: AtomicBool,
    progress_sink: Mutex<Option<NestedToolProgressSink>>,
}

impl ReleasableToolDelegate {
    fn release_tool(&self) {
        self.tool_release.notify_one();
    }

    fn push_unobserved_progress(&self) {
        if let Some(sink) = self.progress_sink.lock().unwrap().as_ref() {
            sink.push(NestedToolProgress::text("unobserved"));
        }
    }
}

impl CodeModeSessionDelegate for ReleasableToolDelegate {
    fn invoke_tool<'a>(
        &'a self,
        _invocation: CodeModeNestedToolCall,
        cancellation_token: CancellationToken,
        progress: NestedToolProgressSink,
    ) -> ToolInvocationFuture<'a> {
        self.tool_started.store(true, Ordering::Release);
        *self.progress_sink.lock().unwrap() = Some(progress);
        Box::pin(async move {
            tokio::select! {
                _ = self.tool_release.notified() => Ok(JsonValue::Null),
                _ = cancellation_token.cancelled() => Err("cancelled".to_string()),
            }
        })
    }

    fn notify<'a>(
        &'a self,
        _call_id: String,
        _cell_id: CellId,
        _text: String,
        _cancellation_token: CancellationToken,
    ) -> NotificationFuture<'a> {
        Box::pin(async { Ok(()) })
    }

    fn cell_closed(&self, _cell_id: &CellId) {}
}

#[derive(Default)]
struct ImmediateSearchDelegate {
    calls: AtomicUsize,
}

impl CodeModeSessionDelegate for ImmediateSearchDelegate {
    fn invoke_tool<'a>(
        &'a self,
        invocation: CodeModeNestedToolCall,
        _cancellation_token: CancellationToken,
        _progress: NestedToolProgressSink,
    ) -> ToolInvocationFuture<'a> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move {
            assert_eq!(invocation.tool_name, ToolName::plain("web__run"));
            assert_eq!(
                invocation.input,
                Some(serde_json::json!({"search_query": [{"q": "Rust"}]}))
            );
            Ok(JsonValue::String("search result".to_string()))
        })
    }

    fn notify<'a>(
        &'a self,
        _call_id: String,
        _cell_id: CellId,
        _text: String,
        _cancellation_token: CancellationToken,
    ) -> NotificationFuture<'a> {
        Box::pin(async { Ok(()) })
    }

    fn cell_closed(&self, _cell_id: &CellId) {}
}

fn execute_request(source: &str) -> ExecuteRequest {
    ExecuteRequest {
        tool_call_id: "call_1".to_string(),
        enabled_tools: Vec::new(),
        source: source.to_string(),
        yield_time_ms: Some(1),
        max_output_tokens: None,
    }
}

fn cell_id(value: &str) -> CellId {
    CellId::new(value.to_string())
}

fn echo_tool() -> ToolDefinition {
    ToolDefinition {
        name: "echo".to_string(),
        tool_name: ToolName::plain("echo"),
        description: String::new(),
        kind: CodeModeToolKind::Function,
        input_schema: None,
        output_schema: None,
    }
}

fn web_run_tool() -> ToolDefinition {
    ToolDefinition {
        name: "web__run".to_string(),
        tool_name: ToolName::plain("web__run"),
        description: String::new(),
        kind: CodeModeToolKind::Function,
        input_schema: None,
        output_schema: None,
    }
}

async fn execute(service: &InProcessCodeModeSession, request: ExecuteRequest) -> RuntimeResponse {
    service
        .execute(request)
        .await
        .unwrap()
        .initial_response()
        .await
        .unwrap()
}

#[tokio::test]
async fn synchronous_exit_returns_successfully() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"text("before"); exit(); text("after");"#.to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "before".to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn standalone_search_completes_inside_one_execute_cell() {
    let delegate = Arc::new(ImmediateSearchDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());

    let response = execute(
        &service,
        ExecuteRequest {
            enabled_tools: vec![web_run_tool()],
            source: r#"
const result = await tools.web__run({search_query: [{q: "Rust"}]});
text(result);
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "search result".to_string(),
            }],
            error_text: None,
        }
    );
    assert_eq!(delegate.calls.load(Ordering::Relaxed), 1);
}

/// Delegate that emits progress chunks and waits for a `notify()` ack from the
/// JS progress handler before emitting the next one, so FIFO delivery through
/// the real V8 command loop is verified deterministically.
#[derive(Default)]
struct ProgressHandshakeDelegate {
    acks: Notify,
}

impl ProgressHandshakeDelegate {
    async fn wait_for_ack(&self) {
        tokio::time::timeout(Duration::from_secs(10), self.acks.notified())
            .await
            .expect("progress handler ack timeout");
    }
}

impl CodeModeSessionDelegate for ProgressHandshakeDelegate {
    fn invoke_tool<'a>(
        &'a self,
        _invocation: CodeModeNestedToolCall,
        cancellation_token: CancellationToken,
        progress: NestedToolProgressSink,
    ) -> ToolInvocationFuture<'a> {
        Box::pin(async move {
            for chunk in ["a", "b", "c"] {
                if cancellation_token.is_cancelled() {
                    return Err("cancelled".to_string());
                }
                progress.push(NestedToolProgress::text(chunk));
                self.wait_for_ack().await;
            }
            Ok(JsonValue::String("done".to_string()))
        })
    }

    fn notify<'a>(
        &'a self,
        _call_id: String,
        _cell_id: CellId,
        text: String,
        _cancellation_token: CancellationToken,
    ) -> NotificationFuture<'a> {
        Box::pin(async move {
            assert_eq!(text, "ack");
            self.acks.notify_one();
            Ok(())
        })
    }

    fn cell_closed(&self, _cell_id: &CellId) {}
}

#[derive(Default)]
struct ImmediateProgressDelegate {
    retained_sinks: Mutex<Vec<NestedToolProgressSink>>,
}

impl CodeModeSessionDelegate for ImmediateProgressDelegate {
    fn invoke_tool<'a>(
        &'a self,
        invocation: CodeModeNestedToolCall,
        _cancellation_token: CancellationToken,
        progress: NestedToolProgressSink,
    ) -> ToolInvocationFuture<'a> {
        Box::pin(async move {
            let label = invocation
                .input
                .as_ref()
                .and_then(|input| input.get("label"))
                .and_then(JsonValue::as_str)
                .unwrap_or("tool");
            progress.push(NestedToolProgress::with_payload(
                format!("{label}-first"),
                serde_json::json!({"label": label}),
            ));
            progress.push(NestedToolProgress::text(format!("{label}-last")));
            self.retained_sinks.lock().unwrap().push(progress.clone());
            Ok(JsonValue::String(format!("{label}-done")))
        })
    }

    fn notify<'a>(
        &'a self,
        _call_id: String,
        _cell_id: CellId,
        _text: String,
        _cancellation_token: CancellationToken,
    ) -> NotificationFuture<'a> {
        Box::pin(async { Ok(()) })
    }

    fn cell_closed(&self, _cell_id: &CellId) {}
}

#[tokio::test]
async fn immediate_nested_tool_progress_precedes_result_and_closes_retained_sinks() {
    let delegate = Arc::new(ImmediateProgressDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());

    let response = execute(
        &service,
        ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
const chunks = [];
const pending = tools.echo({});
pending.onProgress((chunk) => chunks.push({
  text: chunk.text,
  hasPayload: Object.hasOwn(chunk, "payload"),
  payload: chunk.payload ?? null,
}));
text(JSON.stringify({chunks, resolved: await pending}));
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: r#"{"chunks":[{"text":"tool-first","hasPayload":true,"payload":{"label":"tool"}},{"text":"tool-last","hasPayload":false,"payload":null}],"resolved":"tool-done"}"#
                    .to_string(),
            }],
            error_text: None,
        }
    );
    assert!(
        delegate
            .retained_sinks
            .lock()
            .unwrap()
            .iter()
            .all(NestedToolProgressSink::is_closed)
    );
}

#[tokio::test]
async fn nested_tool_progress_survives_a_yield_and_wait_resume() {
    let delegate = Arc::new(ReleasableToolDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());

    let initial_response = service
        .execute_to_pending(ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
const pending = tools.echo({});
pending.onProgress((chunk) => text(chunk.text));
await pending;
text("done");
"#
            .to_string(),
            ..execute_request("")
        })
        .await
        .unwrap();
    assert_eq!(
        initial_response,
        ExecuteToPendingOutcome::Pending {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
            pending_tool_call_ids: vec!["tool-1".to_string()],
        }
    );

    wait_until_tool_started(&delegate).await;
    delegate.push_unobserved_progress();
    delegate.release_tool();

    let response = service
        .begin_wait(WaitRequest {
            cell_id: cell_id("1"),
            yield_time_ms: 10_000,
        })
        .await
        .await
        .unwrap();

    assert_eq!(
        response,
        WaitOutcome::LiveCell(RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![
                FunctionCallOutputContentItem::InputText {
                    text: "unobserved".to_string(),
                },
                FunctionCallOutputContentItem::InputText {
                    text: "done".to_string(),
                },
            ],
            error_text: None,
        })
    );
}

#[tokio::test]
async fn shutdown_cancels_progress_forwarders_in_paused_cells() {
    let delegate = Arc::new(ReleasableToolDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());

    let response = service
        .execute_to_pending(ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
const pending = tools.echo({});
pending.onProgress((chunk) => text(chunk.text));
await pending;
"#
            .to_string(),
            ..execute_request("")
        })
        .await
        .unwrap();
    assert!(matches!(response, ExecuteToPendingOutcome::Pending { .. }));
    wait_until_tool_started(&delegate).await;
    delegate.push_unobserved_progress();
    tokio::task::yield_now().await;

    tokio::time::timeout(Duration::from_secs(1), service.shutdown())
        .await
        .unwrap()
        .unwrap();

    assert!(
        delegate
            .progress_sink
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(NestedToolProgressSink::is_closed)
    );
}

#[tokio::test]
async fn replacing_a_progress_handler_discards_the_previous_registration() {
    let service =
        InProcessCodeModeSession::with_delegate(Arc::new(ImmediateProgressDelegate::default()));

    let response = execute(
        &service,
        ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
const chunks = [];
const pending = tools.echo({});
pending.onProgress((chunk) => chunks.push(`old:${chunk.text}`));
pending.onProgress((chunk) => chunks.push(`new:${chunk.text}`));
await pending;
text(JSON.stringify(chunks));
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: r#"["new:tool-first","new:tool-last"]"#.to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn concurrent_nested_tools_keep_progress_handlers_isolated() {
    let service =
        InProcessCodeModeSession::with_delegate(Arc::new(ImmediateProgressDelegate::default()));

    let response = execute(
        &service,
        ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
const left = [];
const right = [];
const first = tools.echo({label: "left"});
const second = tools.echo({label: "right"});
first.onProgress((chunk) => left.push(chunk.text));
second.onProgress((chunk) => right.push(chunk.text));
const results = await Promise.all([first, second]);
text(JSON.stringify({left, right, results}));
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: r#"{"left":["left-first","left-last"],"right":["right-first","right-last"],"results":["left-done","right-done"]}"#
                    .to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn nested_tool_progress_reaches_on_progress_handler_in_order() {
    let delegate = Arc::new(ProgressHandshakeDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());

    let response = execute(
        &service,
        ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
const chunks = [];
const pending = tools.echo({});
pending.onProgress((chunk) => {
  chunks.push(chunk.text);
  notify("ack");
});
text(JSON.stringify({chunks, resolved: await pending}));
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: r#"{"chunks":["a","b","c"],"resolved":"done"}"#.to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn nested_tool_progress_handler_exceptions_do_not_break_the_cell() {
    let delegate = Arc::new(ProgressHandshakeDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());

    let response = execute(
        &service,
        ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
const pending = tools.echo({});
pending.onProgress((chunk) => {
  notify("ack");
  throw new Error("handler boom");
});
text(String(await pending));
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "done".to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn nested_tool_progress_without_a_registered_handler_still_resolves() {
    let delegate = Arc::new(ReleasableToolDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());
    let started = service
        .execute(ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"text(String(await tools.echo({})));"#.to_string(),
            yield_time_ms: None,
            ..execute_request("")
        })
        .await
        .unwrap();
    wait_until_tool_started(&delegate).await;
    // Chunks pushed with no JS handler must be dropped, not error anywhere.
    delegate.push_unobserved_progress();
    delegate.release_tool();
    assert_eq!(
        started.initial_response().await.unwrap(),
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "null".to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn stored_values_are_shared_between_cells_but_not_sessions() {
    let first_session = InProcessCodeModeSession::new();
    let second_session = InProcessCodeModeSession::new();

    let write_response = execute(
        &first_session,
        ExecuteRequest {
            source: r#"store("key", "visible");"#.to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    let same_session = execute(
        &first_session,
        ExecuteRequest {
            source: r#"text(String(load("key")));"#.to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;
    let other_session = execute(
        &second_session,
        ExecuteRequest {
            source: r#"text(String(load("key")));"#.to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        write_response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
            error_text: None,
        }
    );
    assert_eq!(
        same_session,
        RuntimeResponse::Result {
            cell_id: cell_id("2"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "visible".to_string(),
            }],
            error_text: None,
        }
    );
    assert_eq!(
        other_session,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "undefined".to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn shutdown_interrupts_cpu_bound_cells() {
    let service = InProcessCodeModeSession::new();

    let cell = service
        .execute(ExecuteRequest {
            source: "while (true) {}".to_string(),
            ..execute_request("")
        })
        .await
        .unwrap();
    assert_eq!(
        cell.initial_response().await.unwrap(),
        RuntimeResponse::Yielded {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
        }
    );

    tokio::time::timeout(Duration::from_secs(1), service.shutdown())
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn start_cell_rejects_new_cell_after_shutdown_begins() {
    let service = InProcessCodeModeSession::new();
    service.shutdown().await.unwrap();

    let error = service
        .execute(execute_request("text('late');"))
        .await
        .err()
        .unwrap();

    assert_eq!(error, "code mode session is shutting down".to_string());
}

#[tokio::test]
async fn execute_to_pending_returns_completed_for_synchronous_results() {
    let service = InProcessCodeModeSession::new();

    let response = service
        .execute_to_pending(ExecuteRequest {
            source: r#"text("done");"#.to_string(),
            yield_time_ms: Some(60_000),
            ..execute_request("")
        })
        .await
        .unwrap();

    assert_eq!(
        response,
        ExecuteToPendingOutcome::Completed(RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "done".to_string(),
            }],
            error_text: None,
        })
    );
}

#[tokio::test]
async fn execute_to_pending_returns_once_the_runtime_is_quiescent() {
    let service = InProcessCodeModeSession::new();

    let response = tokio::time::timeout(
        Duration::from_secs(1),
        service.execute_to_pending(ExecuteRequest {
            source: r#"text("before"); await new Promise(() => {});"#.to_string(),
            yield_time_ms: Some(60_000),
            ..execute_request("")
        }),
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(
        response,
        ExecuteToPendingOutcome::Pending {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "before".to_string(),
            }],
            pending_tool_call_ids: Vec::new(),
        }
    );

    let termination = service.terminate(cell_id("1")).await.unwrap();

    assert_eq!(
        termination,
        WaitOutcome::LiveCell(RuntimeResponse::Terminated {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
        })
    );
}

#[tokio::test]
async fn execute_to_pending_identifies_tool_calls_in_paused_frontier() {
    let service = InProcessCodeModeSession::new();

    let response = service
        .execute_to_pending(ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
await Promise.all([
  tools.echo({ value: "first" }),
  tools.echo({ value: "second" }),
]);
"#
            .to_string(),
            yield_time_ms: Some(60_000),
            ..execute_request("")
        })
        .await
        .unwrap();

    assert_eq!(
        response,
        ExecuteToPendingOutcome::Pending {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
            pending_tool_call_ids: vec!["tool-1".to_string(), "tool-2".to_string()],
        }
    );

    let termination = service.terminate(cell_id("1")).await.unwrap();

    assert_eq!(
        termination,
        WaitOutcome::LiveCell(RuntimeResponse::Terminated {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
        })
    );
}

#[tokio::test]
async fn execute_to_pending_excludes_delayed_timeout_tool_calls_until_wait() {
    let service = InProcessCodeModeSession::new();

    let initial_response = service
        .execute_to_pending(ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
setTimeout(() => {
  tools.echo({ value: "delayed" });
}, 1000);
await Promise.all([
  tools.echo({ value: "second" }),
  tools.echo({ value: "third" }),
]);
"#
            .to_string(),
            yield_time_ms: Some(60_000),
            ..execute_request("")
        })
        .await
        .unwrap();

    assert_eq!(
        initial_response,
        ExecuteToPendingOutcome::Pending {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
            pending_tool_call_ids: vec!["tool-1".to_string(), "tool-2".to_string()],
        }
    );

    tokio::time::sleep(Duration::from_secs(2)).await;

    let resumed_response = tokio::time::timeout(
        Duration::from_secs(1),
        service.wait_to_pending(WaitToPendingRequest {
            cell_id: cell_id("1"),
        }),
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(
        resumed_response,
        WaitToPendingOutcome::LiveCell(ExecuteToPendingOutcome::Pending {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
            pending_tool_call_ids: vec!["tool-3".to_string()],
        })
    );

    let termination = service.terminate(cell_id("1")).await.unwrap();

    assert_eq!(
        termination,
        WaitOutcome::LiveCell(RuntimeResponse::Terminated {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
        })
    );
}

#[tokio::test]
async fn wait_to_pending_returns_after_resumed_runtime_becomes_quiescent_again() {
    let delegate = Arc::new(ReleasableToolDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());

    let initial_response = service
        .execute_to_pending(ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
await tools.echo({});
text("after");
await new Promise(() => {});
"#
            .to_string(),
            yield_time_ms: Some(60_000),
            ..execute_request("")
        })
        .await
        .unwrap();

    assert_eq!(
        initial_response,
        ExecuteToPendingOutcome::Pending {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
            pending_tool_call_ids: vec!["tool-1".to_string()],
        }
    );

    delegate.release_tool();

    let resumed_response = tokio::time::timeout(
        Duration::from_secs(1),
        service.wait_to_pending(WaitToPendingRequest {
            cell_id: cell_id("1"),
        }),
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(
        resumed_response,
        WaitToPendingOutcome::LiveCell(ExecuteToPendingOutcome::Pending {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "after".to_string(),
            }],
            pending_tool_call_ids: Vec::new(),
        })
    );

    let termination = service.terminate(cell_id("1")).await.unwrap();

    assert_eq!(
        termination,
        WaitOutcome::LiveCell(RuntimeResponse::Terminated {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
        })
    );
}

#[tokio::test]
async fn wait_to_pending_returns_completed_after_resumed_runtime_finishes() {
    let delegate = Arc::new(ReleasableToolDelegate::default());
    let service = InProcessCodeModeSession::with_delegate(delegate.clone());

    let initial_response = service
        .execute_to_pending(ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
await tools.echo({});
text("done");
"#
            .to_string(),
            yield_time_ms: Some(60_000),
            ..execute_request("")
        })
        .await
        .unwrap();

    assert_eq!(
        initial_response,
        ExecuteToPendingOutcome::Pending {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
            pending_tool_call_ids: vec!["tool-1".to_string()],
        }
    );

    delegate.release_tool();

    let resumed_response = tokio::time::timeout(
        Duration::from_secs(1),
        service.wait_to_pending(WaitToPendingRequest {
            cell_id: cell_id("1"),
        }),
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(
        resumed_response,
        WaitToPendingOutcome::LiveCell(ExecuteToPendingOutcome::Completed(
            RuntimeResponse::Result {
                cell_id: cell_id("1"),
                content_items: vec![FunctionCallOutputContentItem::InputText {
                    text: "done".to_string(),
                }],
                error_text: None,
            }
        ))
    );
}

#[tokio::test]
async fn console_is_not_exposed_on_global_this() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"text(String(Object.hasOwn(globalThis, "console")));"#.to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "false".to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn date_locale_string_formats_with_icu_data() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"
const value = new Date("2025-01-02T03:04:05Z")
  .toLocaleString("fr-FR", {
    weekday: "long",
    month: "long",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
    timeZone: "UTC",
  });
text(value);
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                // ICU4X compiled CLDR data formats fr-FR with a two-digit day alongside 2-digit time.
                text: "jeudi 02 janvier \u{e0} 03:04:05".to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn intl_date_time_format_formats_with_icu_data() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"
const formatter = new Intl.DateTimeFormat("fr-FR", {
  weekday: "long",
  month: "long",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
  timeZone: "UTC",
});
text(formatter.format(new Date("2025-01-02T03:04:05Z")));
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                // ICU4X compiled CLDR data formats fr-FR with a two-digit day alongside 2-digit time.
                text: "jeudi 02 janvier \u{e0} 03:04:05".to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn output_helpers_return_undefined() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"
const returnsUndefined = [
  text("first"),
  image("data:image/png;base64,AAA"),
  notify("ping"),
].map((value) => value === undefined);
text(JSON.stringify(returnsUndefined));
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![
                FunctionCallOutputContentItem::InputText {
                    text: "first".to_string(),
                },
                FunctionCallOutputContentItem::InputImage {
                    image_url: "data:image/png;base64,AAA".to_string(),
                    detail: Some(crate::DEFAULT_IMAGE_DETAIL),
                },
                FunctionCallOutputContentItem::InputText {
                    text: "[true,true,true]".to_string(),
                },
            ],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn image_helper_accepts_raw_mcp_image_block_with_original_detail() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
            &service,
            ExecuteRequest {
                source: r#"
image({
  type: "image",
  data: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==",
  mimeType: "image/png",
  _meta: { "codex/imageDetail": "original" },
});
"#
                .to_string(),
                yield_time_ms: None,
                ..execute_request("")
            },
        )
        .await;

    assert_eq!(
            response,
            RuntimeResponse::Result {
                cell_id: cell_id("1"),
                content_items: vec![FunctionCallOutputContentItem::InputImage {
                    image_url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==".to_string(),
                    detail: Some(crate::ImageDetail::Original),
                }],
                error_text: None,
            }
        );
}

#[tokio::test]
async fn generated_image_helper_appends_image_and_output_hint() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"
generatedImage({
  image_url: "data:image/png;base64,AAA",
  output_hint: "generated image save hint",
});
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![
                FunctionCallOutputContentItem::InputImage {
                    image_url: "data:image/png;base64,AAA".to_string(),
                    detail: Some(crate::DEFAULT_IMAGE_DETAIL),
                },
                FunctionCallOutputContentItem::InputText {
                    text: "generated image save hint".to_string(),
                },
            ],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn image_helper_second_arg_overrides_explicit_object_detail() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"
image(
  {
    image_url: "data:image/png;base64,AAA",
    detail: "high",
  },
  "original",
);
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputImage {
                image_url: "data:image/png;base64,AAA".to_string(),
                detail: Some(crate::ImageDetail::Original),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn image_helper_second_arg_overrides_raw_mcp_image_detail() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
            &service,
            ExecuteRequest {
                source: r#"
image(
  {
    type: "image",
    data: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==",
    mimeType: "image/png",
    _meta: { "codex/imageDetail": "original" },
  },
  "high",
);
"#
                .to_string(),
                yield_time_ms: None,
                ..execute_request("")
            },
        )
        .await;

    assert_eq!(
            response,
            RuntimeResponse::Result {
                cell_id: cell_id("1"),
                content_items: vec![FunctionCallOutputContentItem::InputImage {
                    image_url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==".to_string(),
                    detail: Some(crate::ImageDetail::High),
                }],
                error_text: None,
            }
        );
}

#[tokio::test]
async fn image_helper_accepts_low_detail() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"
image({
  image_url: "data:image/png;base64,AAA",
  detail: "low",
});
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputImage {
                image_url: "data:image/png;base64,AAA".to_string(),
                detail: Some(crate::ImageDetail::Low),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn image_helpers_reject_remote_urls() {
    for image_url in [
        "http://example.com/image.jpg",
        "https://example.com/image.jpg",
    ] {
        for source in [
            format!("image({image_url:?});"),
            format!("generatedImage({{ image_url: {image_url:?} }});"),
        ] {
            let service = InProcessCodeModeSession::new();

            let response = execute(
                &service,
                ExecuteRequest {
                    source,
                    yield_time_ms: None,
                    ..execute_request("")
                },
            )
            .await;

            assert_eq!(
                    response,
                    RuntimeResponse::Result {
                        cell_id: cell_id("1"),
                        content_items: Vec::new(),
                        error_text: Some(
                            "Tool call failed: remote image URLs are not supported in tool outputs. Pass a base64 data URI instead".to_string(),
                        ),
                    }
                );
        }
    }
}

#[tokio::test]
async fn image_helpers_reject_invalid_image_outputs() {
    // Parity with codex-rs: bare strings / non-data schemes must not become
    // tool-output image_url values on the Responses wire.
    let image_url =
        "Error executing tool exec: Expected at least one message to convert to CallToolResult";
    for source in [
        format!("image({image_url:?}, \"original\");"),
        format!("generatedImage({{ image_url: {image_url:?} }});"),
    ] {
        let service = InProcessCodeModeSession::new();

        let response = execute(
            &service,
            ExecuteRequest {
                source,
                yield_time_ms: None,
                ..execute_request("")
            },
        )
        .await;

        assert_eq!(
            response,
            RuntimeResponse::Result {
                cell_id: cell_id("1"),
                content_items: Vec::new(),
                error_text: Some(
                    "Tool call failed: invalid image output. Pass a base64 data URI instead"
                        .to_string(),
                ),
            }
        );
    }
}

#[tokio::test]
async fn image_helper_rejects_unsupported_detail() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"
image({
  image_url: "data:image/png;base64,AAA",
  detail: "medium",
});
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: Vec::new(),
            error_text: Some("image detail must be one of: auto, low, high, original".to_string()),
        }
    );
}

#[tokio::test]
async fn image_helper_rejects_raw_mcp_result_container() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
            &service,
            ExecuteRequest {
                source: r#"
image({
  content: [
    {
      type: "image",
      data: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==",
      mimeType: "image/png",
      _meta: { "codex/imageDetail": "original" },
    },
  ],
  isError: false,
});
"#
                .to_string(),
                yield_time_ms: None,
                ..execute_request("")
            },
        )
        .await;

    assert_eq!(
            response,
            RuntimeResponse::Result {
                cell_id: cell_id("1"),
                content_items: Vec::new(),
                error_text: Some(
                    "image expects a non-empty image URL string, an object with image_url and optional detail, or a raw MCP image block".to_string(),
                ),
            }
        );
}

#[tokio::test]
async fn wait_reports_missing_cell_separately_from_runtime_results() {
    let service = InProcessCodeModeSession::new();

    let response = service
        .wait(WaitRequest {
            cell_id: cell_id("missing"),
            yield_time_ms: 1,
        })
        .await
        .unwrap();

    assert_eq!(
        response,
        WaitOutcome::MissingCell(RuntimeResponse::Result {
            cell_id: cell_id("missing"),
            content_items: Vec::new(),
            error_text: Some("exec cell missing not found".to_string()),
        })
    );
}

#[tokio::test]
async fn psychoscript_confines_ambient_access_and_internal_bootstrap() {
    let service = InProcessCodeModeSession::new();

    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"
const snapshot = {
  bootstrapSecondCall: typeof __cm_bootstrap(),
  hasConsole: Object.hasOwn(globalThis, "console"),
  hasProcess: typeof process,
  hasFetch: typeof fetch,
  hasFs: typeof fs,
};
text(JSON.stringify(snapshot));
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        response,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: r#"{"bootstrapSecondCall":"undefined","hasConsole":false,"hasProcess":"undefined","hasFetch":"undefined","hasFs":"undefined"}"#.to_string(),
            }],
            error_text: None,
        }
    );
}

struct FailingToolDelegate;

impl CodeModeSessionDelegate for FailingToolDelegate {
    fn invoke_tool<'a>(
        &'a self,
        _invocation: CodeModeNestedToolCall,
        _cancellation_token: CancellationToken,
        _progress: NestedToolProgressSink,
    ) -> ToolInvocationFuture<'a> {
        Box::pin(async { Err("patch hunk mismatch".to_string()) })
    }

    fn notify<'a>(
        &'a self,
        _call_id: String,
        _cell_id: CellId,
        _text: String,
        _cancellation_token: CancellationToken,
    ) -> NotificationFuture<'a> {
        Box::pin(async { Ok(()) })
    }

    fn cell_closed(&self, _cell_id: &CellId) {}
}

#[tokio::test]
async fn failed_nested_tool_rejects_and_is_catchable_in_js() {
    let service = InProcessCodeModeSession::with_delegate(Arc::new(FailingToolDelegate));

    let caught = execute(
        &service,
        ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: r#"
try {
  await tools.echo({});
  text("unexpected");
} catch (err) {
  text(err && err.message ? err.message : String(err));
}
"#
            .to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        caught,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "patch hunk mismatch".to_string(),
            }],
            error_text: None,
        }
    );

    let uncaught = execute(
        &service,
        ExecuteRequest {
            enabled_tools: vec![echo_tool()],
            source: "await tools.echo({});".to_string(),
            yield_time_ms: None,
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        uncaught,
        RuntimeResponse::Result {
            cell_id: cell_id("2"),
            content_items: Vec::new(),
            error_text: Some("patch hunk mismatch".to_string()),
        }
    );
}

#[tokio::test]
async fn clear_timeout_cancels_scheduled_callback_and_timeout_errors_surface() {
    let service = InProcessCodeModeSession::new();

    let cleared = execute(
        &service,
        ExecuteRequest {
            source: r#"
const cancelledId = setTimeout(() => text("should-not-run"), 5);
clearTimeout(cancelledId);
await new Promise((resolve) => setTimeout(resolve, 30));
text("ok");
"#
            .to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;

    assert_eq!(
        cleared,
        RuntimeResponse::Result {
            cell_id: cell_id("1"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: "ok".to_string(),
            }],
            error_text: None,
        }
    );

    let failed = execute(
        &service,
        ExecuteRequest {
            source: r#"
setTimeout(() => {
  throw new Error("timer exploded");
}, 5);
await new Promise(() => {});
"#
            .to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;

    match failed {
        RuntimeResponse::Result {
            cell_id: id,
            content_items,
            error_text: Some(error_text),
        } => {
            assert_eq!(id, cell_id("2"));
            assert!(content_items.is_empty());
            assert!(
                error_text.contains("timer exploded"),
                "expected timer error message, got: {error_text}"
            );
        }
        other => panic!("expected timer callback failure, got {other:?}"),
    }
}

#[tokio::test]
async fn excessive_timeouts_hit_cap_without_panicking() {
    let service = InProcessCodeModeSession::new();
    let response = execute(
        &service,
        ExecuteRequest {
            source: r#"
for (let i = 0; i < 300; i++) {
  setTimeout(() => {}, 1e12);
}
"#
            .to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;

    match response {
        RuntimeResponse::Result {
            error_text: Some(error_text),
            ..
        } => {
            assert!(
                error_text.contains("too many active timeouts"),
                "expected active timeout cap error, got: {error_text}"
            );
        }
        other => panic!("expected timeout cap failure, got {other:?}"),
    }
    service.shutdown().await.unwrap();
}

#[tokio::test]
async fn store_rolls_back_on_uncaught_exception() {
    let service = InProcessCodeModeSession::new();

    let baseline = execute(
        &service,
        ExecuteRequest {
            source: r#"store("existing", "original");"#.to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;
    assert!(matches!(
        baseline,
        RuntimeResponse::Result {
            error_text: None,
            ..
        }
    ));

    let failed = execute(
        &service,
        ExecuteRequest {
            source: r#"
store("existing", "mutated");
store("ephemeral", "should-rollback");
throw new Error("boom");
"#
            .to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;
    assert!(matches!(
        failed,
        RuntimeResponse::Result {
            error_text: Some(ref msg),
            ..
        } if msg.contains("boom")
    ));

    let probe = execute(
        &service,
        ExecuteRequest {
            source: r#"text(JSON.stringify({ existing: load("existing"), ephemeral: load("ephemeral") === undefined }));"#.to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;
    assert_eq!(
        probe,
        RuntimeResponse::Result {
            cell_id: cell_id("3"),
            content_items: vec![FunctionCallOutputContentItem::InputText {
                text: r#"{"existing":"original","ephemeral":true}"#.to_string(),
            }],
            error_text: None,
        }
    );
}

#[tokio::test]
async fn store_image_and_notify_enforce_bounds() {
    let service = InProcessCodeModeSession::new();

    // 1. store() entry count cap
    let too_many_keys = execute(
        &service,
        ExecuteRequest {
            source: r#"
for (let i = 0; i < 300; i++) {
  store("k" + i, i);
}
"#
            .to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;
    assert!(matches!(
        too_many_keys,
        RuntimeResponse::Result {
            error_text: Some(ref msg),
            ..
        } if msg.contains("store entry limit exceeded")
    ));

    // 2. image() count cap
    let too_many_images = execute(
        &service,
        ExecuteRequest {
            source: r#"
for (let i = 0; i < 20; i++) {
  image("data:image/png;base64,AA==");
}
"#
            .to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;
    assert!(matches!(
        too_many_images,
        RuntimeResponse::Result {
            error_text: Some(ref msg),
            ..
        } if msg.contains("image count limit exceeded")
    ));

    // 3. notify() payload size cap
    let oversized_notify = execute(
        &service,
        ExecuteRequest {
            source: r#"notify("x".repeat(70000));"#.to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;
    assert!(matches!(
        oversized_notify,
        RuntimeResponse::Result {
            error_text: Some(ref msg),
            ..
        } if msg.contains("notify payload limit exceeded")
    ));

    // 4. notify() count cap
    let too_many_notifies = execute(
        &service,
        ExecuteRequest {
            source: r#"
for (let i = 0; i < 70; i++) {
  notify("msg-" + i);
}
"#
            .to_string(),
            yield_time_ms: Some(5_000),
            ..execute_request("")
        },
    )
    .await;
    assert!(matches!(
        too_many_notifies,
        RuntimeResponse::Result {
            error_text: Some(ref msg),
            ..
        } if msg.contains("notify count limit exceeded")
    ));

    service.shutdown().await.unwrap();
}
