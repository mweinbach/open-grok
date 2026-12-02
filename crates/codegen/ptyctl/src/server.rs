//! HTTP + WebSocket server exposing PTY session control.

use std::sync::Arc;

use axum::Router;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use futures_util::{SinkExt, StreamExt};
use tokio::sync::Mutex;

use crate::session::{PtySession, WaitCondition, WaitOutcome};
use crate::term::ScreenOpts;

/// Shared application state.
#[derive(Clone)]
struct AppState {
    session: Arc<Mutex<PtySession>>,
    auth_token: Option<Arc<String>>,
}

/// Returns true iff `host_port` refers strictly to localhost (`localhost`, `127.0.0.1`, or `[::1]`)
/// with an optional valid numeric `:port`.
fn is_localhost_authority(host_port: &str) -> bool {
    let host_port = host_port.trim();
    if host_port.is_empty() || host_port.contains(['/', '\\', '@', '?', '#', ' ']) {
        return false;
    }
    let (host, port) = if let Some(rest) = host_port.strip_prefix('[') {
        let Some((ipv6, after)) = rest.split_once(']') else {
            return false;
        };
        let port = match after {
            "" => None,
            s if s.starts_with(':') => Some(&s[1..]),
            _ => return false,
        };
        (ipv6, port)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        (h, Some(p))
    } else {
        (host_port, None)
    };

    if let Some(p) = port
        && p.parse::<u16>().is_err()
    {
        return false;
    }

    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

/// Returns true iff `origin` is strictly an `http://` or `https://` localhost origin
/// with no path/query/userinfo.
fn is_localhost_origin(origin: &str) -> bool {
    let rest = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"));
    let Some(authority) = rest else {
        return false;
    };
    is_localhost_authority(authority)
}

/// Reject cross-origin browser CSRF, DNS-rebinding `Host` headers, and
/// unauthenticated control/WebSocket calls (when an auth token is configured).
async fn enforce_localhost_and_auth(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let headers = req.headers();

    if let Some(host_val) = headers.get(header::HOST) {
        let Ok(host_str) = host_val.to_str() else {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({"error": "invalid Host header"})),
            )
                .into_response();
        };
        if !is_localhost_authority(host_str) {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({"error": "non-localhost Host rejected"})),
            )
                .into_response();
        }
    }

    if let Some(origin_val) = headers.get(header::ORIGIN) {
        let Ok(origin_str) = origin_val.to_str() else {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({"error": "invalid Origin header"})),
            )
                .into_response();
        };
        if !is_localhost_origin(origin_str) {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({"error": "cross-origin request rejected"})),
            )
                .into_response();
        }
    }

    if let Some(fetch_site_val) = headers.get("sec-fetch-site") {
        let allowed = fetch_site_val
            .to_str()
            .is_ok_and(|s| s.eq_ignore_ascii_case("same-origin") || s.eq_ignore_ascii_case("none"));
        if !allowed {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({"error": "cross-site fetch rejected"})),
            )
                .into_response();
        }
    }

    if let Some(expected_token) = state.auth_token.as_deref() {
        let path = req.uri().path();
        if path.starts_with("/control/") || path == "/ws" {
            let authorized = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer "))
                .is_some_and(|tok| tok == expected_token.as_str());
            if !authorized {
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({"error": "missing or invalid bearer token"})),
                )
                    .into_response();
            }
        }
    }

    next.run(req).await
}

/// Query parameters for screen endpoint.
#[derive(Debug, serde::Deserialize, Default)]
pub struct ScreenParams {
    /// Row range, 1-indexed (e.g. "1:5", "5:", ":10", "5").
    pub rows: Option<String>,
    /// Column range, 1-indexed.
    pub cols: Option<String>,
    /// Character to show at cursor position.
    pub cursor: Option<char>,
    /// Output format: "text" (default), "styled", "html".
    pub format: Option<String>,
    /// Include trailing empty lines.
    pub full: Option<bool>,
}

/// Request body for send endpoint.
#[derive(Debug, serde::Deserialize)]
pub struct SendRequest {
    pub keys: String,
}

/// Request body for resize endpoint.
#[derive(Debug, serde::Deserialize)]
pub struct ResizeRequest {
    pub cols: u16,
    pub rows: u16,
}

/// Query parameters for scrollback endpoint.
#[derive(Debug, serde::Deserialize, Default)]
pub struct ScrollbackParams {
    /// Number of scrollback lines to return (default: 100).
    pub lines: Option<usize>,
}

/// Default wait timeout in milliseconds.
const WAIT_DEFAULT_TIMEOUT_MS: u64 = 10_000;
/// Maximum wait timeout in milliseconds.
const WAIT_MAX_TIMEOUT_MS: u64 = 120_000;

/// Query parameters for wait endpoint — exactly one condition must be set.
#[derive(Debug, serde::Deserialize, Default)]
pub struct WaitParams {
    /// Wait until this text appears on screen.
    pub text: Option<String>,
    /// Wait until this regex matches the screen text.
    pub regex: Option<String>,
    /// Wait until this text is absent from the screen.
    pub gone: Option<String>,
    /// Wait until the grid has been unchanged for this many milliseconds.
    pub stable_ms: Option<u64>,
    /// Timeout in milliseconds (default 10000, capped at 120000).
    pub timeout_ms: Option<u64>,
}

/// Incoming WebSocket message from client.
#[derive(Debug, serde::Deserialize)]
#[serde(tag = "type")]
enum WsClientMessage {
    /// Send raw input text to the PTY.
    #[serde(rename = "input")]
    Input { data: String },
    /// Send vim-notation keys to the PTY.
    #[serde(rename = "keys")]
    Keys { keys: String },
    /// Resize the terminal.
    #[serde(rename = "resize")]
    Resize { cols: u16, rows: u16 },
}

/// Build the axum router with strict localhost Origin/Host protection (no permissive CORS).
pub fn build_router(session: PtySession) -> Router {
    build_router_with_token(session, None)
}

/// Build the axum router with optional bearer-token enforcement on `/control/*` and `/ws`.
pub fn build_router_with_token(session: PtySession, auth_token: Option<String>) -> Router {
    let state = AppState {
        session: Arc::new(Mutex::new(session)),
        auth_token: auth_token.map(Arc::new),
    };

    Router::new()
        .route("/query/screen", get(handle_screen))
        .route("/query/cursor", get(handle_cursor))
        .route("/query/status", get(handle_status))
        .route("/query/scrollback", get(handle_scrollback))
        // Top-level on purpose: wait is a synchronization primitive, neither a /query read nor a /control mutation.
        .route("/wait", get(handle_wait))
        .route("/control/send", post(handle_send))
        .route("/control/resize", post(handle_resize))
        .route("/control/stop", post(handle_stop))
        .route("/ws", get(handle_ws_upgrade))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            enforce_localhost_and_auth,
        ))
        .with_state(state)
}

/// Parse a range string like "1:5", "5:", ":10", "5" into a Range<usize>.
fn parse_range(s: &str) -> Option<std::ops::Range<usize>> {
    if let Some((a, b)) = s.split_once(':') {
        let start = if a.is_empty() {
            1
        } else {
            a.parse::<usize>().ok()?
        };
        let end = if b.is_empty() {
            usize::MAX
        } else {
            b.parse::<usize>().ok()?
        };
        Some(start..end)
    } else {
        let n = s.parse::<usize>().ok()?;
        Some(n..n.saturating_add(1))
    }
}

fn build_screen_opts(params: &ScreenParams) -> ScreenOpts {
    ScreenOpts {
        rows: params.rows.as_deref().and_then(parse_range),
        cols: params.cols.as_deref().and_then(parse_range),
        cursor_char: params.cursor,
        include_empty: params.full.unwrap_or(false),
    }
}

async fn handle_screen(
    State(state): State<AppState>,
    Query(params): Query<ScreenParams>,
) -> Response {
    let session = state.session.lock().await;
    let opts = build_screen_opts(&params);

    let format = params.format.as_deref().unwrap_or("text");
    match format {
        "styled" => {
            let styled = session.screen_styled(&opts).await;
            Json(styled).into_response()
        }
        "html" => {
            let html = session.screen_html(&opts).await;
            ([(axum::http::header::CONTENT_TYPE, "text/html")], html).into_response()
        }
        _ => {
            let output = session.screen(&opts).await;
            Json(output).into_response()
        }
    }
}

async fn handle_cursor(State(state): State<AppState>) -> Json<serde_json::Value> {
    let session = state.session.lock().await;
    let cursor = session.cursor().await;
    Json(serde_json::json!({
        "row": cursor.row,
        "col": cursor.col,
    }))
}

async fn handle_status(State(state): State<AppState>) -> Json<serde_json::Value> {
    let session = state.session.lock().await;
    let status = session.status().await;
    Json(serde_json::json!({
        "alive": status.alive,
        "pid": status.pid,
        "exit_code": status.exit_code,
        "size": [status.size.0, status.size.1],
        "modes": status.modes,
        "scrollback_lines": status.scrollback_lines,
    }))
}

async fn handle_send(
    State(state): State<AppState>,
    Json(req): Json<SendRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let session = state.session.lock().await;
    match session.send_keys(&req.keys).await {
        Ok(()) => Ok(Json(serde_json::json!({"ok": true}))),
        Err(e) => Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": e.to_string()})),
        )),
    }
}

async fn handle_resize(
    State(state): State<AppState>,
    Json(req): Json<ResizeRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    if req.cols == 0 || req.rows == 0 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "cols and rows must be non-zero"})),
        ));
    }
    let session = state.session.lock().await;
    match session.resize(req.cols, req.rows).await {
        Ok(()) => Ok(Json(serde_json::json!({"ok": true}))),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        )),
    }
}

/// Long-poll until a screen condition is met or the timeout elapses.
///
/// Timeout is a normal outcome (200 with `matched: false` + diagnostics),
/// not an error — `--gone`/`--stable_ms` waits time out routinely.
async fn handle_wait(
    State(state): State<AppState>,
    Query(params): Query<WaitParams>,
) -> Result<Json<WaitOutcome>, (StatusCode, Json<serde_json::Value>)> {
    let mut conditions = Vec::new();
    if let Some(text) = params.text {
        conditions.push(WaitCondition::Text(text));
    }
    if let Some(pattern) = params.regex {
        conditions.push(WaitCondition::Regex(pattern));
    }
    if let Some(text) = params.gone {
        conditions.push(WaitCondition::Gone(text));
    }
    if let Some(ms) = params.stable_ms {
        conditions.push(WaitCondition::StableMs(ms));
    }
    let (Some(condition), true) = (conditions.pop(), conditions.is_empty()) else {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": "exactly one of text, regex, gone, stable_ms is required"
            })),
        ));
    };
    let timeout_ms = params
        .timeout_ms
        .unwrap_or(WAIT_DEFAULT_TIMEOUT_MS)
        .min(WAIT_MAX_TIMEOUT_MS);

    // Clone the wait handles and drop the session guard, or send/screen would block for the whole wait.
    let handle = state.session.lock().await.wait_handle();
    match handle
        .wait_for(condition, std::time::Duration::from_millis(timeout_ms))
        .await
    {
        Ok(outcome) => Ok(Json(outcome)),
        // Alternate format keeps the regex parse detail from the error chain.
        Err(e) => Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": format!("{e:#}")})),
        )),
    }
}

async fn handle_stop(State(state): State<AppState>) -> Json<serde_json::Value> {
    let mut session = state.session.lock().await;
    let _ = session.stop().await;
    Json(serde_json::json!({"ok": true}))
}

// -- Scrollback --

async fn handle_scrollback(
    State(state): State<AppState>,
    Query(params): Query<ScrollbackParams>,
) -> Json<serde_json::Value> {
    let session = state.session.lock().await;
    let count = params.lines.unwrap_or(100);
    let lines = session.scrollback(count).await;
    Json(serde_json::json!({
        "count": lines.len(),
        "lines": lines,
    }))
}

// -- WebSocket streaming --

/// Upgrade an HTTP request to a WebSocket connection.
async fn handle_ws_upgrade(
    State(state): State<AppState>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws_connection(socket, state))
}

/// Handle a single WebSocket connection.
///
/// Protocol:
///
/// **Server -> Client:**
/// - Binary frames: raw PTY output bytes (high-throughput streaming)
/// - Text frames: JSON `{"type":"closed","exit_code":N}` on process exit
///
/// **Client -> Server:**
/// - Binary frames: raw bytes written to PTY stdin
/// - Text frames: JSON with `type` field:
///   - `{"type":"input","data":"text"}` — send text to PTY
///   - `{"type":"keys","keys":"<C-c>"}` — vim-notation keystrokes
///   - `{"type":"resize","cols":120,"rows":40}` — resize terminal
async fn handle_ws_connection(socket: WebSocket, state: AppState) {
    let (mut ws_tx, mut ws_rx) = socket.split();

    // Subscribe to the PTY output broadcast channel.
    let session = state.session.lock().await;
    let mut output_rx = session.subscribe();
    drop(session);

    // Task: forward PTY output -> WebSocket (binary frames).
    let state_output = state.clone();
    let mut send_task = tokio::spawn(async move {
        loop {
            match output_rx.recv().await {
                Ok(bytes) => {
                    if ws_tx.send(Message::Binary(bytes.into())).await.is_err() {
                        break;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                    // Client is too slow; send a warning and continue.
                    let msg = serde_json::json!({
                        "type": "warning",
                        "message": format!("dropped {n} output chunks (slow consumer)"),
                    });
                    let _ = ws_tx.send(Message::Text(msg.to_string().into())).await;
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    // PTY output channel closed — process likely exited.
                    let session = state_output.session.lock().await;
                    let status = session.status().await;
                    let msg = serde_json::json!({
                        "type": "closed",
                        "exit_code": status.exit_code,
                    });
                    let _ = ws_tx.send(Message::Text(msg.to_string().into())).await;
                    break;
                }
            }
        }
    });

    // Task: receive WebSocket messages -> PTY input / control.
    let state_input = state.clone();
    let mut recv_task = tokio::spawn(async move {
        while let Some(Ok(msg)) = ws_rx.next().await {
            match msg {
                Message::Binary(bytes) => {
                    // Raw binary input -> PTY.
                    let session = state_input.session.lock().await;
                    let _ = session.send_bytes(&bytes).await;
                }
                Message::Text(text) => {
                    // JSON-structured command.
                    if let Ok(cmd) = serde_json::from_str::<WsClientMessage>(&text) {
                        let session = state_input.session.lock().await;
                        match cmd {
                            WsClientMessage::Input { data } => {
                                let _ = session.send_bytes(data.as_bytes()).await;
                            }
                            WsClientMessage::Keys { keys: notation } => {
                                let _ = session.send_keys(&notation).await;
                            }
                            WsClientMessage::Resize { cols, rows } => {
                                if cols > 0 && rows > 0 {
                                    let _ = session.resize(cols, rows).await;
                                }
                            }
                        }
                    }
                }
                Message::Close(_) => break,
                _ => {}
            }
        }
    });

    // Wait for either task to finish, then abort the other.
    tokio::select! {
        _ = &mut send_task => recv_task.abort(),
        _ = &mut recv_task => send_task.abort(),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::time::{Duration, Instant};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use crate::session::tests::start_session;

    /// Send one raw HTTP/1.1 request and read the full response (Connection: close).
    async fn http(port: u16, request: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("connect failed");
        stream
            .write_all(request.as_bytes())
            .await
            .expect("write failed");
        let mut response = Vec::new();
        stream
            .read_to_end(&mut response)
            .await
            .expect("read failed");
        String::from_utf8_lossy(&response).into_owned()
    }

    fn get(path: &str) -> String {
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    }

    fn post_json(path: &str, body: &str) -> String {
        format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    /// A long-poll /wait must not hold the session mutex: the send and screen
    /// requests served mid-wait are exactly what make the wait complete.
    #[tokio::test(flavor = "multi_thread")]
    async fn wait_does_not_block_other_endpoints() {
        let session = start_session(vec!["/bin/sh".into()]).await;
        let router = super::build_router(session);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let start = Instant::now();
        // Long-poll for text that only appears if /control/send gets through mid-wait.
        let wait_task = tokio::spawn(async move {
            http(port, &get("/wait?text=WAIT_DONE_77&timeout_ms=30000")).await
        });

        // /query/screen must answer while the wait is in flight (deadline-polled).
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let resp = http(port, &get("/query/screen")).await;
            if resp.starts_with("HTTP/1.1 200") {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "screen not served during wait: {resp}"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let resp = http(
            port,
            &post_json("/control/send", r#"{"keys":"echo WAIT_DONE_77<CR>"}"#),
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 200"),
            "send not served during wait: {resp}"
        );

        let wait_resp = wait_task.await.unwrap();
        assert!(wait_resp.starts_with("HTTP/1.1 200"), "{wait_resp}");
        assert!(wait_resp.contains(r#""matched":true"#), "{wait_resp}");
        // A deadlocked handler could only return at its 30s timeout.
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "wait took {:?}",
            start.elapsed()
        );

        // Zero or multiple conditions are usage errors.
        let resp = http(port, &get("/wait")).await;
        assert!(resp.starts_with("HTTP/1.1 400"), "{resp}");
        let resp = http(port, &get("/wait?text=a&gone=b")).await;
        assert!(resp.starts_with("HTTP/1.1 400"), "{resp}");

        // Bounded shutdown so the shell doesn't outlive the test.
        let resp = http(port, &post_json("/control/send", r#"{"keys":"exit<CR>"}"#)).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let resp = http(port, &get("/query/status")).await;
            if resp.contains(r#""alive":false"#) {
                break;
            }
            assert!(Instant::now() < deadline, "shell did not exit: {resp}");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn rejects_cross_origin_csrf_and_handles_max_range_and_stop() {
        let session = start_session(vec!["/bin/sleep".into(), "30".into()]).await;
        let router = super::build_router(session);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        // Cross-origin POST /control/send must be rejected with 403 and no permissive CORS header.
        let body = r#"{"keys":"echo pwned<CR>"}"#;
        let evil_post = format!(
            "POST /control/send HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let resp = http(port, &evil_post).await;
        assert!(resp.starts_with("HTTP/1.1 403"), "{resp}");
        assert!(
            !resp
                .to_ascii_lowercase()
                .contains("access-control-allow-origin"),
            "must not emit permissive CORS header: {resp}"
        );

        // Suffix-spoofed Origin must also be rejected.
        let spoof_origin = format!(
            "GET /ws HTTP/1.1\r\nHost: localhost:{port}\r\nOrigin: http://localhost.evil.example\r\nConnection: close\r\n\r\n"
        );
        let resp = http(port, &spoof_origin).await;
        assert!(resp.starts_with("HTTP/1.1 403"), "{resp}");

        // Non-localhost Host (DNS rebinding) must be rejected.
        let rebind_req =
            "GET /query/status HTTP/1.1\r\nHost: evil.example:8080\r\nConnection: close\r\n\r\n";
        let resp = http(port, rebind_req).await;
        assert!(resp.starts_with("HTTP/1.1 403"), "{resp}");

        // Valid localhost Origin is permitted.
        let local_origin = format!(
            "GET /query/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        );
        let resp = http(port, &local_origin).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");

        // usize::MAX rows/cols must not overflow-panic.
        let max_range = format!("/query/screen?rows={}&cols={}", usize::MAX, usize::MAX);
        let resp = http(port, &get(&max_range)).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");

        // POST /control/stop must actually terminate the child process.
        let resp = http(port, &post_json("/control/stop", "{}")).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
        let status = http(port, &get("/query/status")).await;
        assert!(
            status.contains(r#""alive":false"#),
            "stop endpoint must terminate child: {status}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn token_protected_router_requires_bearer_on_control_and_ws() {
        let session = start_session(vec!["/bin/sleep".into(), "30".into()]).await;
        let router = super::build_router_with_token(session, Some("secret-tok".into()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let resp = http(port, &post_json("/control/send", r#"{"keys":"hi"}"#)).await;
        assert!(resp.starts_with("HTTP/1.1 401"), "{resp}");

        let ws_unauth = "GET /ws HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        let resp = http(port, ws_unauth).await;
        assert!(resp.starts_with("HTTP/1.1 401"), "{resp}");

        let stop_auth = "POST /control/stop HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-tok\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        let resp = http(port, stop_auth).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    }
}
