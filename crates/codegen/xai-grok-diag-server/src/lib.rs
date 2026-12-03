//! In-guest diagnostics HTTP server (`/ready`, `/statusz`, `/logs`) for the
//! standalone workspace-server.
//!
//! The surface is reachable by any process inside the user's own sandbox
//! (loopback-only TCP, or a 0600 Unix socket) and is never exposed through
//! the sandbox port mapping. `/logs` returns the raw daemon log: treat its
//! output as sensitive and keep the log stream free of secrets.
//! An owner can serve its own routes on the same listener with [`serve_with`].

use std::io::{self, Read as _, Seek as _, SeekFrom};
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs, process};

use anyhow::anyhow;
use axum::Router;
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
#[cfg(unix)]
use tokio::net::UnixListener;
use tokio::task::JoinHandle;

/// Default Unix socket path (next to the log/pid files).
#[cfg(unix)]
pub const DEFAULT_DIAG_SOCKET_PATH: &str = "/tmp/workspace-server.sock";

/// Default loopback TCP port for Windows guests.
pub const DEFAULT_DIAG_PORT: u16 = 6016;

/// Grep-able daemon-log marker for a diagnostics bind failure.
pub const DIAG_BIND_FAILED_MARKER: &str = "diagnostics server bind failed";

/// Process exit code for a fatal diagnostics bind failure in `--daemonize` mode.
pub const EXIT_DIAG_BIND_FAILED: i32 = 5;

/// Default `/logs` tail size when `tail_bytes` is not given.
pub const DEFAULT_LOG_TAIL_BYTES: u64 = 64 * 1024;

/// Hard cap on a `/logs` response; larger `tail_bytes` values are clamped.
pub const MAX_LOG_TAIL_BYTES: u64 = 256 * 1024;

/// Hub connection state as reported on `/ready`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DiagState {
    Starting,
    Connected,
    Disconnected,
    Failed,
}

/// `/ready` `error_class` when [`DiagState::Failed`] (`hub_auth` / `hub_connect` / `unknown`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorClass {
    HubAuth,
    HubConnect,
    Unknown,
}

/// Soft cap on `/ready` `error_detail` so guest-local messages stay short.
const MAX_ERROR_DETAIL_BYTES: usize = 256;

/// Response body for `/ready`. The field set is a frozen contract with the
/// sandbox readiness gate: never rename or remove fields; additions are
/// backward-compatible.
#[derive(Debug, Serialize)]
struct ReadyBody {
    /// Serialized as an explicit `null` (never omitted) for nonce-less
    /// launches.
    launch_id: Option<String>,
    state: DiagState,
    pid: u32,
    connected_at: Option<u64>,
    state_changed_at: u64,
    version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    error_class: Option<ErrorClass>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error_detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_close_code: Option<u16>,
}

/// Response body for `/statusz`: the `/ready` fields plus debug extras.
#[derive(Debug, Serialize)]
struct StatuszBody {
    #[serde(flatten)]
    ready: ReadyBody,
    os: &'static str,
    /// Advisory image capability tokens, sorted, as published by the owning
    /// server. Never an authorization input: the guest can forge the markers.
    /// Copied out of the shared snapshot because serde only serializes
    /// `Arc<[T]>` under its `rc` feature.
    image_capabilities: Vec<String>,
    /// `false` = the declaration was absent/unreadable/self-tokenless
    /// (UNKNOWN), which is not the same as "declares nothing".
    image_capabilities_declared: bool,
}

#[derive(Debug)]
struct Inner {
    state: DiagState,
    connected_at: Option<u64>,
    state_changed_at: u64,
    shutting_down: bool,
    error_class: Option<ErrorClass>,
    error_detail: Option<String>,
    last_close_code: Option<u16>,
    image_capabilities: Arc<[String]>,
    image_capabilities_declared: bool,
}

impl Inner {
    fn is_failed(&self) -> bool {
        matches!(self.state, DiagState::Failed)
    }
}

/// Cloneable handle publishing hub lifecycle transitions to the server.
#[derive(Debug, Clone)]
pub struct DiagHandle {
    launch_id: Option<String>,
    inner: Arc<Mutex<Inner>>,
}

impl DiagHandle {
    /// `launch_id` is the caller-minted per-spawn nonce, echoed verbatim on
    /// `/ready` (`null` for nonce-less local launches).
    pub fn new(launch_id: Option<String>) -> Self {
        Self {
            launch_id,
            inner: Arc::new(Mutex::new(Inner {
                state: DiagState::Starting,
                connected_at: None,
                state_changed_at: now_ms(),
                shutting_down: false,
                error_class: None,
                error_detail: None,
                last_close_code: None,
                image_capabilities: Arc::from([]),
                image_capabilities_declared: false,
            })),
        }
    }

    /// Initial hello completed, or a reconnect's serve replay settled.
    /// No-op after [`Self::set_shutting_down`] or [`Self::set_failed`], and
    /// while a terminal close code is latched: a stale reconnect settle must
    /// not clear `last_close_code` or republish connected. Terminal closes do
    /// not reconnect on this handle.
    pub fn set_connected(&self) {
        let mut inner = self.lock();
        if inner.shutting_down || inner.is_failed() || inner.last_close_code.is_some() {
            return;
        }
        inner.state = DiagState::Connected;
        let now = now_ms();
        inner.connected_at.get_or_insert(now);
        inner.state_changed_at = now;
        inner.last_close_code = None;
    }

    /// Server socket dropped. No-op after [`Self::set_failed`].
    /// Does not clear `last_close_code`: the SDK fires this after a terminal
    /// close, and the sandbox gate still needs the code.
    pub fn set_disconnected(&self) {
        let mut inner = self.lock();
        if inner.is_failed() {
            return;
        }
        inner.state = DiagState::Disconnected;
        inner.state_changed_at = now_ms();
    }

    /// Hub sent a terminal close (4100–4199). Latches disconnected and records
    /// the code on `/ready`. [`Self::set_disconnected`] must not clear it —
    /// the SDK also fires `on_disconnect` after this callback.
    pub fn set_terminal_close(&self, code: u16) {
        let mut inner = self.lock();
        if inner.is_failed() {
            return;
        }
        inner.state = DiagState::Disconnected;
        inner.last_close_code = Some(code);
        inner.state_changed_at = now_ms();
    }

    pub fn clear_terminal_close(&self) {
        let mut inner = self.lock();
        if inner.is_failed() || inner.shutting_down {
            return;
        }
        inner.last_close_code = None;
        inner.state_changed_at = now_ms();
    }

    pub fn revive_connected(&self, revivable: &[u16]) {
        let mut inner = self.lock();
        if inner.is_failed() || inner.shutting_down {
            return;
        }
        if let Some(code) = inner.last_close_code
            && !revivable.contains(&code)
        {
            return;
        }
        inner.last_close_code = None;
        inner.state = DiagState::Connected;
        inner.state_changed_at = now_ms();
    }

    /// Latch disconnected for process shutdown; later `set_connected` no-ops.
    /// No-op after [`Self::set_failed`]. Leaves `last_close_code` so a drain
    /// after hub CLEANUP still reports 4103 to the reconnect gate.
    pub fn set_shutting_down(&self) {
        let mut inner = self.lock();
        if inner.is_failed() {
            return;
        }
        inner.shutting_down = true;
        inner.state = DiagState::Disconnected;
        inner.state_changed_at = now_ms();
    }

    /// Terminal connect failure on `/ready`. Sticky; callers dwell before exit.
    /// Clears `last_close_code`: failed is its own class, not a hub close.
    pub fn set_failed(&self, error_class: ErrorClass, error_detail: impl Into<String>) {
        let mut inner = self.lock();
        inner.state = DiagState::Failed;
        inner.error_class = Some(error_class);
        inner.error_detail = Some(truncate_error_detail(error_detail.into()));
        inner.last_close_code = None;
        inner.state_changed_at = now_ms();
    }

    /// Publish the owner's advisory image capability snapshot on `/statusz`.
    /// `declared = false` is UNKNOWN, not "declares nothing". Publish before
    /// the socket binds so `/statusz` never serves the unpublished default;
    /// taking the snapshot before any guest can write the declaration
    /// directory is the caller's responsibility.
    pub fn set_image_capabilities(&self, tokens: impl Into<Arc<[String]>>, declared: bool) {
        let mut inner = self.lock();
        inner.image_capabilities = tokens.into();
        inner.image_capabilities_declared = declared;
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn ready_body(&self) -> ReadyBody {
        let inner = self.lock();
        self.ready_body_locked(&inner)
    }

    /// Body-building under a guard the caller already holds: the mutex is not
    /// reentrant, so every multi-field reader goes through this rather than
    /// composing methods that each take the lock.
    fn ready_body_locked(&self, inner: &Inner) -> ReadyBody {
        let failed = inner.is_failed();
        ReadyBody {
            launch_id: self.launch_id.clone(),
            state: inner.state,
            pid: process::id(),
            connected_at: inner.connected_at,
            state_changed_at: inner.state_changed_at,
            version: xai_grok_version::version(),
            error_class: failed.then_some(inner.error_class).flatten(),
            error_detail: if failed {
                inner.error_detail.clone()
            } else {
                None
            },
            last_close_code: matches!(inner.state, DiagState::Disconnected)
                .then_some(inner.last_close_code)
                .flatten(),
        }
    }

    fn statusz_body(&self) -> StatuszBody {
        let inner = self.lock();
        StatuszBody {
            ready: self.ready_body_locked(&inner),
            os: env::consts::OS,
            image_capabilities: inner.image_capabilities.to_vec(),
            image_capabilities_declared: inner.image_capabilities_declared,
        }
    }
}

fn truncate_error_detail(detail: String) -> String {
    if detail.len() <= MAX_ERROR_DETAIL_BYTES {
        return detail;
    }
    let mut end = MAX_ERROR_DETAIL_BYTES;
    while end > 0 && !detail.is_char_boundary(end) {
        end -= 1;
    }
    detail[..end].to_owned()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Where the diagnostics server listens: a Unix socket on Linux, loopback TCP
/// on Windows. Both variants compile everywhere so the TCP path is testable
/// on Linux.
#[derive(Debug, Clone)]
pub enum DiagListener {
    #[cfg(unix)]
    Unix(PathBuf),
    Tcp(u16),
}

/// Shared request state: the lifecycle handle plus the daemon log path
/// (`None` when logs go to a terminal instead of a file — `/logs` is 404).
#[derive(Debug, Clone)]
struct DiagContext {
    handle: DiagHandle,
    log_file: Option<Arc<PathBuf>>,
}

#[derive(Debug, Deserialize)]
struct LogsQuery {
    tail_bytes: Option<u64>,
}

async fn logs(State(ctx): State<DiagContext>, Query(query): Query<LogsQuery>) -> Response {
    let Some(path) = ctx.log_file else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let tail = query
        .tail_bytes
        .unwrap_or(DEFAULT_LOG_TAIL_BYTES)
        .min(MAX_LOG_TAIL_BYTES);
    match tokio::task::spawn_blocking(move || tail_file(&path, tail)).await {
        Ok(Ok(bytes)) => (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            redact_log_secrets(&String::from_utf8_lossy(&bytes)),
        )
            .into_response(),
        Ok(Err(e)) if e.kind() == io::ErrorKind::NotFound => StatusCode::NOT_FOUND.into_response(),
        // Generic body: an io::Error would echo the log-file path to clients.
        Ok(Err(e)) => {
            tracing::warn!(error = %e, "failed to read log tail");
            (StatusCode::INTERNAL_SERVER_ERROR, "failed to read log").into_response()
        }
        Err(e) => {
            tracing::warn!(error = %e, "log tail task failed");
            (StatusCode::INTERNAL_SERVER_ERROR, "failed to read log").into_response()
        }
    }
}

const REDACTED_SECRET: &str = "[REDACTED_SECRET]";

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
}

fn is_bearer_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')
}

fn is_word_boundary_before(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_')
}

fn redact_pem_blocks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(begin) = rest.find("-----BEGIN ") {
        let after_begin = &rest[begin..];
        let Some(header_end) = after_begin.find("PRIVATE KEY-----") else {
            out.push_str(&rest[..begin + 11]);
            rest = &rest[begin + 11..];
            continue;
        };
        let header_slice = &after_begin[..header_end];
        if !header_slice["-----BEGIN ".len()..]
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b == b' ')
        {
            out.push_str(&rest[..begin + 11]);
            rest = &rest[begin + 11..];
            continue;
        }
        let body_start = begin + header_end + "PRIVATE KEY-----".len();
        if let Some(end_rel) = rest[body_start..].find("-----END ")
            && let Some(end_tail) = rest[body_start + end_rel..].find("PRIVATE KEY-----")
        {
            out.push_str(&rest[..begin]);
            out.push_str(REDACTED_SECRET);
            rest = &rest[body_start + end_rel + end_tail + "PRIVATE KEY-----".len()..];
        } else {
            out.push_str(&rest[..begin + 11]);
            rest = &rest[begin + 11..];
        }
    }
    out.push_str(rest);
    out
}

/// Scrub secret-shaped tokens (API keys, Bearer tokens, JWTs, PEM blocks, and
/// key/token/secret/password assignments) before serving `/logs`.
fn redact_log_secrets(input: &str) -> String {
    let pem_scrubbed = redact_pem_blocks(input);
    let bytes = pem_scrubbed.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;

    while i < len {
        // Bearer <token> (case-insensitive)
        if is_word_boundary_before(bytes, i)
            && i + 7 <= len
            && bytes[i..i + 6].eq_ignore_ascii_case(b"bearer")
            && bytes[i + 6].is_ascii_whitespace()
        {
            let mut j = i + 6;
            while j < len
                && bytes[j].is_ascii_whitespace()
                && bytes[j] != b'\n'
                && bytes[j] != b'\r'
            {
                j += 1;
            }
            let tok_start = j;
            while j < len && is_bearer_token_char(bytes[j]) {
                j += 1;
            }
            if j - tok_start >= 16 {
                out.push_str("Bearer ");
                out.push_str(REDACTED_SECRET);
                i = j;
                continue;
            }
        }

        // Prefixed vendor keys/tokens: sk-, sk_, xai-, AKIA, ASIA, ghp_/gho_/ghu_/ghs_/ghr_,
        // github_pat_, glpat-, xox[abp]-, xapp-, AIza, eyJ (JWT)
        if is_word_boundary_before(bytes, i) {
            let tail = &bytes[i..];
            let matched_len = if tail.starts_with(b"sk-")
                || tail.starts_with(b"sk_")
                || tail.starts_with(b"xai-")
            {
                let prefix_len = if tail.starts_with(b"xai-") { 4 } else { 3 };
                let mut j = i + prefix_len;
                while j < len && is_token_char(bytes[j]) {
                    j += 1;
                }
                (j - (i + prefix_len) >= 20).then_some(j - i)
            } else if tail.starts_with(b"AKIA") || tail.starts_with(b"ASIA") {
                if i + 20 <= len
                    && bytes[i + 4..i + 20]
                        .iter()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                    && (i + 20 == len || !is_token_char(bytes[i + 20]))
                {
                    Some(20)
                } else {
                    None
                }
            } else if tail.starts_with(b"github_pat_") {
                let mut j = i + 11;
                while j < len && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                (j - (i + 11) >= 20).then_some(j - i)
            } else if tail.len() >= 4
                && tail[0] == b'g'
                && tail[1] == b'h'
                && matches!(tail[2], b'p' | b'o' | b'u' | b's' | b'r')
                && tail[3] == b'_'
            {
                let mut j = i + 4;
                while j < len && bytes[j].is_ascii_alphanumeric() {
                    j += 1;
                }
                (j - (i + 4) >= 20).then_some(j - i)
            } else if tail.starts_with(b"glpat-")
                || tail.starts_with(b"xapp-")
                || (tail.len() >= 5
                    && tail.starts_with(b"xox")
                    && matches!(tail[3], b'a' | b'b' | b'p')
                    && tail[4] == b'-')
            {
                let prefix_len = if tail.starts_with(b"glpat-") { 6 } else { 5 };
                let mut j = i + prefix_len;
                while j < len && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-') {
                    j += 1;
                }
                (j - (i + prefix_len) >= 10).then_some(j - i)
            } else if tail.starts_with(b"AIza") {
                let mut j = i + 4;
                while j < len && is_token_char(bytes[j]) {
                    j += 1;
                }
                (j - (i + 4) >= 35).then_some(j - i)
            } else if tail.starts_with(b"eyJ") {
                let mut j = i;
                while j < len && is_bearer_token_char(bytes[j]) {
                    j += 1;
                }
                let candidate = &pem_scrubbed[i..j];
                let mut parts = candidate.split('.');
                let is_jwt = matches!(
                    (parts.next(), parts.next(), parts.next(), parts.next()),
                    (Some(a), Some(b), Some(c), None) if a.len() >= 11 && b.len() >= 8 && c.len() >= 8
                );
                is_jwt.then_some(j - i)
            } else {
                None
            };

            if let Some(mlen) = matched_len {
                out.push_str(REDACTED_SECRET);
                i += mlen;
                continue;
            }

            // Key/secret assignments: api_key=..., token: "...", password=..., etc.
            let assign_keys: &[&[u8]] = &[
                b"client_secret",
                b"client-secret",
                b"refresh_token",
                b"refresh-token",
                b"access_token",
                b"access-token",
                b"id_token",
                b"id-token",
                b"api_key",
                b"api-key",
                b"apikey",
                b"password",
                b"secret",
                b"token",
            ];
            if let Some(key) = assign_keys.iter().find(|k| {
                let kl = k.len();
                i + kl < len
                    && bytes[i..i + kl].eq_ignore_ascii_case(k)
                    && !(bytes[i + kl].is_ascii_alphanumeric() || bytes[i + kl] == b'_')
            }) {
                let mut j = i + key.len();
                while j < len
                    && bytes[j].is_ascii_whitespace()
                    && bytes[j] != b'\n'
                    && bytes[j] != b'\r'
                {
                    j += 1;
                }
                if j < len && (bytes[j] == b'=' || bytes[j] == b':') {
                    j += 1;
                    while j < len
                        && bytes[j].is_ascii_whitespace()
                        && bytes[j] != b'\n'
                        && bytes[j] != b'\r'
                    {
                        j += 1;
                    }
                    if j < len && (bytes[j] == b'"' || bytes[j] == b'\'') {
                        j += 1;
                    }
                    let val_start = j;
                    while j < len
                        && !bytes[j].is_ascii_whitespace()
                        && !matches!(bytes[j], b'"' | b'\'' | b',' | b'&')
                    {
                        j += 1;
                    }
                    if j - val_start >= 8 {
                        out.push_str(&pem_scrubbed[i..val_start]);
                        out.push_str(REDACTED_SECRET);
                        i = j;
                        continue;
                    }
                }
            }
        }

        let ch = pem_scrubbed[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Read at most the last `max` bytes of `path`.
fn tail_file(path: &Path, max: u64) -> io::Result<Vec<u8>> {
    let mut file = fs::File::open(path)?;
    let len = file.metadata()?.len();
    file.seek(SeekFrom::Start(len.saturating_sub(max)))?;
    let mut buf = Vec::new();
    // `take` bounds the read even if the file grows underneath us.
    file.take(max).read_to_end(&mut buf)?;
    Ok(buf)
}

fn router(ctx: DiagContext, extra_routes: Router) -> Router {
    Router::new()
        .route(
            "/ready",
            get(|State(ctx): State<DiagContext>| async move {
                let body = ctx.handle.ready_body();
                // Non-2xx for "not ready" so naive HTTP probes agree with
                // consumers that parse `state`. The body is served either way.
                let status = if body.state == DiagState::Connected {
                    StatusCode::OK
                } else {
                    StatusCode::SERVICE_UNAVAILABLE
                };
                (status, axum::Json(body))
            }),
        )
        .route(
            "/statusz",
            get(|State(ctx): State<DiagContext>| async move { axum::Json(ctx.handle.statusz_body()) }),
        )
        .route("/logs", get(logs))
        .with_state(ctx)
        // A fallback, not `merge`: an overlapping extra route cannot shadow (or panic on) a frozen built-in route.
        .fallback_service(extra_routes)
}

/// What [`serve_with`] serves besides `/ready` and `/statusz`.
#[derive(Debug, Default)]
pub struct DiagServeOptions {
    /// The daemon log served by `/logs` (`None` means `/logs` is 404).
    pub log_file: Option<PathBuf>,
    /// Routes owned by the caller, served on the same listener.
    /// They only see requests whose path no built-in route matches, so the built-in contracts stay intact.
    pub extra_routes: Router,
}

/// Bind the listener and spawn the server task. Binding happens before this
/// returns, so a bind failure surfaces synchronously. `log_file` is the
/// daemon log served by `/logs` (`None` ⇒ `/logs` is 404).
pub async fn serve(
    listener: DiagListener,
    handle: DiagHandle,
    log_file: Option<PathBuf>,
) -> anyhow::Result<BoundDiag> {
    serve_with(
        listener,
        handle,
        DiagServeOptions {
            log_file,
            ..DiagServeOptions::default()
        },
    )
    .await
}

/// [`serve`] plus caller-owned routes on the same listener.
pub async fn serve_with(
    listener: DiagListener,
    handle: DiagHandle,
    options: DiagServeOptions,
) -> anyhow::Result<BoundDiag> {
    let DiagServeOptions {
        log_file,
        extra_routes,
    } = options;
    let ctx = DiagContext {
        handle,
        log_file: log_file.map(Arc::new),
    };
    let app = router(ctx, extra_routes);
    match listener {
        #[cfg(unix)]
        DiagListener::Unix(path) => {
            let listener = SameUidUnixListener::new(bind_owner_only_unix_socket(&path)?);
            let task = tokio::spawn(async move {
                if let Err(e) = axum::serve(listener, app).await {
                    tracing::warn!(error = %e, "diagnostics server exited");
                }
            });
            Ok(BoundDiag {
                addr: format!("unix:{}", path.display()),
                port: None,
                task,
            })
        }
        DiagListener::Tcp(port) => {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))
                .await
                .map_err(|e| anyhow!("bind 127.0.0.1:{port}: {e}"))?;
            let local = listener.local_addr()?;
            let task = tokio::spawn(async move {
                if let Err(e) = axum::serve(listener, app).await {
                    tracing::warn!(error = %e, "diagnostics server exited");
                }
            });
            Ok(BoundDiag {
                addr: format!("http://{local}"),
                port: Some(local.port()),
                task,
            })
        }
    }
}

/// Unix listener wrapper that enforces same-UID peer credentials
/// (`SO_PEERCRED` / `getpeereid`) before handing any accepted connection to
/// `axum::serve`, closing `INV-SEC-12` on the live diagnostics server.
#[cfg(unix)]
struct SameUidUnixListener {
    inner: UnixListener,
    expected_uid: u32,
}

#[cfg(unix)]
impl SameUidUnixListener {
    fn new(inner: UnixListener) -> Self {
        let expected_uid = unsafe { libc::geteuid() };
        Self {
            inner,
            expected_uid,
        }
    }

    #[cfg(test)]
    fn with_expected_uid(inner: UnixListener, expected_uid: u32) -> Self {
        Self {
            inner,
            expected_uid,
        }
    }
}

#[cfg(unix)]
impl axum::serve::Listener for SameUidUnixListener {
    type Io = tokio::net::UnixStream;
    type Addr = tokio::net::unix::SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.inner.accept().await {
                Ok((stream, addr)) => match stream.peer_cred() {
                    Ok(cred) if cred.uid() == self.expected_uid => return (stream, addr),
                    Ok(cred) => {
                        tracing::warn!(
                            peer_uid = cred.uid(),
                            expected_uid = self.expected_uid,
                            "rejecting diagnostics Unix socket peer with mismatched UID"
                        );
                        drop(stream);
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "rejecting diagnostics Unix socket peer: peer_cred failed"
                        );
                        drop(stream);
                    }
                },
                Err(e) => {
                    tracing::warn!(error = %e, "diagnostics Unix socket accept error");
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.inner.local_addr()
    }
}

/// Bind a Unix domain socket with owner-only (`0o600`) permissions, creating
/// any missing parent directory with `0o700`, avoiding a world-accessible bind
/// window when possible, and failing closed (removing the socket) if
/// permissions cannot be restricted.
#[cfg(unix)]
fn bind_owner_only_unix_socket(path: &Path) -> anyhow::Result<UnixListener> {
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && !parent.exists()
    {
        fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(parent)
            .map_err(|e| anyhow!("create socket parent {}: {e}", parent.display()))?;
    }

    // Prefer binding inside a fresh `0o700` staging directory, setting `0o600`
    // before the socket is ever visible at `path`, then atomically renaming it
    // into place so no peer can connect during a pre-chmod window.
    let staged_attempt = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|parent| {
            let tag = format!(
                ".diag-bind-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let stage_dir = parent.join(tag);
            let stage_sock = stage_dir.join("s");
            (stage_dir, stage_sock)
        })
        // Stay comfortably within sun_path limits (104 bytes macOS, 108 Linux).
        .filter(|(_, sock)| sock.as_os_str().len() <= 96);

    let listener = if let Some((stage_dir, stage_sock)) = staged_attempt {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&stage_dir)
            .map_err(|e| anyhow!("create staging dir {}: {e}", stage_dir.display()))?;
        let bound = (|| -> anyhow::Result<UnixListener> {
            let listener = UnixListener::bind(&stage_sock)
                .map_err(|e| anyhow!("bind {}: {e}", path.display()))?;
            fs::set_permissions(&stage_sock, fs::Permissions::from_mode(0o600)).map_err(|e| {
                let _ = fs::remove_file(&stage_sock);
                anyhow!(
                    "failed to restrict diagnostics socket permissions {}: {e}",
                    path.display()
                )
            })?;
            fs::rename(&stage_sock, path).map_err(|e| {
                let _ = fs::remove_file(&stage_sock);
                anyhow!("publish diagnostics socket {}: {e}", path.display())
            })?;
            Ok(listener)
        })();
        let _ = fs::remove_dir(&stage_dir);
        bound?
    } else {
        let _ = fs::remove_file(path);
        let listener =
            UnixListener::bind(path).map_err(|e| anyhow!("bind {}: {e}", path.display()))?;
        if let Err(e) = fs::set_permissions(path, fs::Permissions::from_mode(0o600)) {
            let _ = fs::remove_file(path);
            return Err(anyhow!(
                "failed to restrict diagnostics socket permissions {}: {e}",
                path.display()
            ));
        }
        listener
    };

    let meta = fs::symlink_metadata(path).map_err(|e| {
        let _ = fs::remove_file(path);
        anyhow!("stat diagnostics socket {}: {e}", path.display())
    })?;
    let uid = unsafe { libc::geteuid() };
    if !meta.file_type().is_socket() || meta.uid() != uid || meta.mode() & 0o077 != 0 {
        let _ = fs::remove_file(path);
        return Err(anyhow!(
            "diagnostics socket {} is not an owner-only socket",
            path.display()
        ));
    }
    Ok(listener)
}

/// Create or validate one private directory under an existing trusted parent.
/// Call this for each nested directory before using its contents. Callers must
/// protect the trusted parent against untrusted same-user processes as well.
#[cfg(unix)]
pub fn prepare_private_directory(path: &std::path::Path) -> anyhow::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};

    let mut builder = fs::DirBuilder::new();
    builder.mode(0o700);
    match builder.create(path) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    let directory = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)?;
    let opened = directory.metadata()?;
    let current = fs::symlink_metadata(path)?;
    let uid = unsafe { libc::geteuid() };
    if !opened.is_dir()
        || opened.uid() != uid
        || opened.mode() & 0o077 != 0
        || !current.is_dir()
        || current.dev() != opened.dev()
        || current.ino() != opened.ino()
    {
        return Err(anyhow!("private directory is not owner-only or changed"));
    }
    Ok(())
}

/// Serve privileged caller routes on an owner-only Unix socket in a private
/// directory. The caller must also exclude that directory from untrusted
/// sandboxes; Unix owner permissions alone do not isolate same-user commands.
///
/// A sidecar advisory lock prevents cooperating server instances from
/// replacing each other's listener. Existing non-sockets, foreign sockets,
/// and live listeners are never unlinked. A stale owner-owned socket is
/// removed only while holding the lock. The lock file remains on disk.
#[cfg(unix)]
pub async fn serve_private_routes(path: PathBuf, routes: Router) -> anyhow::Result<BoundDiag> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow!("private socket requires a parent directory"))?;
    prepare_private_directory(parent)?;
    let uid = unsafe { libc::geteuid() };

    let lock_path = parent.join(".control.sock.lock");
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&lock_path)?;
    let lock_fd = lock.metadata()?;
    let lock_path_meta = fs::symlink_metadata(&lock_path)?;
    if !lock_fd.is_file()
        || lock_fd.uid() != uid
        || lock_fd.nlink() != 1
        || lock_fd.dev() != lock_path_meta.dev()
        || lock_fd.ino() != lock_path_meta.ino()
    {
        return Err(anyhow!(
            "private socket lock is not an owner-owned regular file"
        ));
    }
    lock.set_permissions(fs::Permissions::from_mode(0o600))?;
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(anyhow!(
            "private socket lock unavailable: {}",
            io::Error::last_os_error()
        ));
    }
    let locked_path = fs::symlink_metadata(&lock_path)?;
    if lock_fd.dev() != locked_path.dev() || lock_fd.ino() != locked_path.ino() {
        return Err(anyhow!("private socket lock changed during acquisition"));
    }

    match fs::symlink_metadata(&path) {
        Ok(existing) => {
            if !existing.file_type().is_socket() || existing.uid() != uid {
                return Err(anyhow!(
                    "refusing to replace non-socket or foreign private socket"
                ));
            }
            match tokio::time::timeout(
                std::time::Duration::from_secs(1),
                tokio::net::UnixStream::connect(&path),
            )
            .await
            {
                Ok(Ok(_)) => return Err(anyhow!("private socket already has a live listener")),
                Ok(Err(error)) if error.kind() == io::ErrorKind::ConnectionRefused => {}
                Ok(Err(error)) => {
                    return Err(anyhow!("cannot verify private socket is stale: {error}"));
                }
                Err(_) => return Err(anyhow!("private socket stale check timed out")),
            }
            let current = fs::symlink_metadata(&path)?;
            if !current.file_type().is_socket()
                || current.uid() != uid
                || current.dev() != existing.dev()
                || current.ino() != existing.ino()
            {
                return Err(anyhow!("private socket changed during stale check"));
            }
            fs::remove_file(&path)?;
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let listener = UnixListener::bind(&path)
        .map_err(|error| anyhow!("bind private socket {}: {error}", path.display()))?;
    if let Err(error) = fs::set_permissions(&path, fs::Permissions::from_mode(0o600)) {
        let _ = fs::remove_file(&path);
        return Err(anyhow!(
            "cannot restrict private socket permissions: {error}"
        ));
    }
    let socket = fs::symlink_metadata(&path)?;
    if !socket.file_type().is_socket() || socket.uid() != uid || socket.mode() & 0o077 != 0 {
        return Err(anyhow!("private socket is not owner-only"));
    }
    let listener = SameUidUnixListener::new(listener);
    let task = tokio::spawn(async move {
        let _lock = lock;
        if let Err(error) = axum::serve(listener, routes).await {
            tracing::warn!(%error, "private route server exited");
        }
    });
    Ok(BoundDiag {
        addr: format!("unix:{}", path.display()),
        port: None,
        task,
    })
}

/// A successfully bound diagnostics server.
#[derive(Debug)]
pub struct BoundDiag {
    /// Human-readable bound address for the startup log line.
    pub addr: String,
    /// Bound TCP port (`None` for Unix sockets).
    pub port: Option<u16>,
    /// The serve task; held by the production launcher for the process lifetime.
    pub task: JoinHandle<()>,
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    async fn get_json(port: u16, path: &str) -> (u16, Value) {
        let response = reqwest::get(format!("http://127.0.0.1:{port}{path}"))
            .await
            .expect("request");
        let status = response.status().as_u16();
        let body = response.text().await.expect("body");
        (status, serde_json::from_str(&body).expect("json body"))
    }

    #[tokio::test]
    async fn ready_response_contract_is_frozen() {
        let handle = DiagHandle::new(Some("nonce-1".to_owned()));
        let bound = serve(DiagListener::Tcp(0), handle, None)
            .await
            .expect("bind");
        let (status, body) = get_json(bound.port.expect("tcp port"), "/ready").await;

        assert_eq!(status, 503, "not yet connected must not probe as ready");
        let obj = body.as_object().expect("object");
        for key in [
            "launch_id",
            "state",
            "pid",
            "connected_at",
            "state_changed_at",
            "version",
        ] {
            assert!(obj.contains_key(key), "missing frozen key {key}");
        }
        assert_eq!(body["launch_id"], "nonce-1");
        assert_eq!(body["state"], "starting");
        assert_eq!(body["connected_at"], Value::Null);
        assert!(
            obj.get("last_close_code").is_none(),
            "last_close_code must be omitted unless a terminal close was recorded"
        );
    }

    #[tokio::test]
    async fn statusz_carries_image_capabilities_published_by_the_owner() {
        let handle = DiagHandle::new(None);
        let bound = serve(DiagListener::Tcp(0), handle.clone(), None)
            .await
            .expect("bind");
        let port = bound.port.expect("tcp port");

        let (status, body) = get_json(port, "/statusz").await;
        assert_eq!(status, 200);
        assert_eq!(body["state"], "starting", "/ready fields stay flattened in");
        assert_eq!(
            body["image_capabilities"],
            serde_json::json!([]),
            "an unpublished snapshot is empty, not absent"
        );
        assert_eq!(body["image_capabilities_declared"], false);

        handle.set_image_capabilities(
            vec!["capabilities.v1".to_owned(), "playwright.v1".to_owned()],
            true,
        );
        let (status, body) = get_json(port, "/statusz").await;
        assert_eq!(status, 200);
        assert_eq!(
            body["image_capabilities"],
            serde_json::json!(["capabilities.v1", "playwright.v1"])
        );
        assert_eq!(body["image_capabilities_declared"], true);
    }

    #[tokio::test]
    async fn state_follows_hub_lifecycle_and_freezes_connected_at() {
        let handle = DiagHandle::new(None);
        let bound = serve(DiagListener::Tcp(0), handle.clone(), None)
            .await
            .expect("bind");
        let port = bound.port.expect("tcp port");

        handle.set_connected();
        let (status, connected) = get_json(port, "/ready").await;
        assert_eq!(status, 200);
        assert_eq!(connected["state"], "connected");
        assert!(connected["connected_at"].is_u64());
        assert_eq!(connected["launch_id"], Value::Null);

        handle.set_disconnected();
        let (status, disconnected) = get_json(port, "/ready").await;
        assert_eq!(status, 503);
        assert_eq!(disconnected["state"], "disconnected");
        assert!(
            disconnected.get("last_close_code").is_none(),
            "plain disconnect must omit last_close_code"
        );
        assert_eq!(
            disconnected["connected_at"], connected["connected_at"],
            "connected_at is frozen at first connect and echoed on disconnect"
        );

        handle.set_connected();
        let (status, reconnected) = get_json(port, "/ready").await;
        assert_eq!(status, 200);
        assert_eq!(reconnected["state"], "connected");
        assert_eq!(
            reconnected["connected_at"], connected["connected_at"],
            "reconnect must not re-mint connected_at"
        );
    }

    #[tokio::test]
    async fn shutting_down_latches_disconnected_across_reconnects() {
        let handle = DiagHandle::new(None);
        let bound = serve(DiagListener::Tcp(0), handle.clone(), None)
            .await
            .expect("bind");
        let port = bound.port.expect("tcp port");

        handle.set_connected();
        handle.set_shutting_down();
        // A reconnect settling during the shutdown drain must not republish
        // `connected`.
        handle.set_connected();

        let (status, body) = get_json(port, "/ready").await;
        assert_eq!(status, 503);
        assert_eq!(body["state"], "disconnected");
    }

    #[tokio::test]
    async fn ready_reports_last_close_code_only_when_set() {
        let handle = DiagHandle::new(None);
        let bound = serve(DiagListener::Tcp(0), handle.clone(), None)
            .await
            .expect("bind");
        let port = bound.port.expect("tcp port");

        handle.set_connected();
        handle.set_terminal_close(4103);
        handle.set_disconnected();
        let (status, body) = get_json(port, "/ready").await;
        assert_eq!(status, 503);
        assert_eq!(body["state"], "disconnected");
        assert_eq!(body["last_close_code"], 4103);
    }

    #[tokio::test]
    async fn stale_settle_after_terminal_close_keeps_ready_disconnected_with_4103() {
        let handle = DiagHandle::new(None);
        let bound = serve(DiagListener::Tcp(0), handle.clone(), None)
            .await
            .expect("bind");
        let port = bound.port.expect("tcp port");

        handle.set_connected();
        // on_terminal_close, then a settle that still held the pre-close epoch,
        // then on_disconnect — `/ready` must keep 4103.
        handle.set_terminal_close(4103);
        handle.set_connected();
        handle.set_disconnected();

        let (status, body) = get_json(port, "/ready").await;
        assert_eq!(status, 503);
        assert_eq!(body["state"], "disconnected");
        assert_eq!(body["last_close_code"], 4103);
    }

    #[test]
    fn ready_body_omits_last_close_code_until_terminal_close() {
        let handle = DiagHandle::new(None);
        assert!(handle.ready_body().last_close_code.is_none());
        handle.set_disconnected();
        assert!(handle.ready_body().last_close_code.is_none());
        handle.set_terminal_close(4103);
        assert_eq!(handle.ready_body().last_close_code, Some(4103));
        handle.set_disconnected();
        assert_eq!(
            handle.ready_body().last_close_code,
            Some(4103),
            "set_disconnected must not wipe a recorded terminal close"
        );
        handle.set_connected();
        assert_eq!(
            handle.ready_body().last_close_code,
            Some(4103),
            "stale set_connected must not clear a latched terminal close"
        );
        assert_eq!(handle.ready_body().state, DiagState::Disconnected);

        handle.clear_terminal_close();
        assert!(
            handle.ready_body().last_close_code.is_none(),
            "explicit clear must drop the latch"
        );
        assert_eq!(
            handle.ready_body().state,
            DiagState::Disconnected,
            "clear does not republish connected by itself"
        );
        handle.set_connected();
        assert_eq!(handle.ready_body().state, DiagState::Connected);
        assert!(
            handle.ready_body().last_close_code.is_none(),
            "connected after a deliberate clear must omit last_close_code"
        );
        handle.set_terminal_close(4103);
        handle.set_shutting_down();
        assert_eq!(
            handle.ready_body().last_close_code,
            Some(4103),
            "shutdown drain after CLEANUP still reports the close code"
        );

        handle.clear_terminal_close();
        assert_eq!(
            handle.ready_body().last_close_code,
            Some(4103),
            "clear must not drop the latch after shutdown"
        );
        handle.set_failed(ErrorClass::Unknown, "late fail");
        assert_eq!(handle.ready_body().state, DiagState::Failed);
        assert!(
            handle.ready_body().last_close_code.is_none(),
            "failed must not advertise last_close_code"
        );
        handle.clear_terminal_close();
        assert_eq!(
            handle.ready_body().state,
            DiagState::Failed,
            "clear must not unstick failed"
        );
    }

    #[tokio::test]
    async fn explicit_clear_then_set_connected_revives_ready_after_4103() {
        let handle = DiagHandle::new(None);
        let bound = serve(DiagListener::Tcp(0), handle.clone(), None)
            .await
            .expect("bind");
        let port = bound.port.expect("tcp port");

        handle.set_connected();
        handle.set_terminal_close(4103);
        handle.set_connected();
        let (status, body) = get_json(port, "/ready").await;
        assert_eq!(status, 503);
        assert_eq!(body["last_close_code"], 4103);

        handle.clear_terminal_close();
        handle.set_connected();
        let (status, body) = get_json(port, "/ready").await;
        assert_eq!(status, 200);
        assert_eq!(body["state"], "connected");
        assert!(
            body.get("last_close_code").is_none(),
            "revival must omit last_close_code: {body}"
        );
    }

    #[test]
    fn revive_connected_is_atomic_and_code_gated() {
        let handle = DiagHandle::new(None);
        handle.set_connected();
        handle.set_terminal_close(4103);
        handle.revive_connected(&[4103]);
        assert_eq!(handle.ready_body().state, DiagState::Connected);
        assert!(handle.ready_body().last_close_code.is_none());

        handle.set_terminal_close(4100);
        handle.revive_connected(&[4103]);
        assert_eq!(
            handle.ready_body().state,
            DiagState::Disconnected,
            "a non-revivable latch must survive a stale settle"
        );
        assert_eq!(handle.ready_body().last_close_code, Some(4100));

        handle.clear_terminal_close();
        handle.set_terminal_close(4103);
        assert_eq!(
            handle.ready_body().last_close_code,
            Some(4103),
            "a close after a revival must latch again"
        );

        handle.set_failed(ErrorClass::Unknown, "fail");
        handle.revive_connected(&[4103]);
        assert_eq!(
            handle.ready_body().state,
            DiagState::Failed,
            "revive must not unstick failed"
        );
    }

    #[tokio::test]
    async fn ready_reports_failed_with_error_fields() {
        let handle = DiagHandle::new(Some("nonce-fail".to_owned()));
        let bound = serve(DiagListener::Tcp(0), handle.clone(), None)
            .await
            .expect("bind");
        let port = bound.port.expect("tcp port");

        handle.set_failed(ErrorClass::HubAuth, "handshake auth failed: HTTP 401");
        let (status, body) = get_json(port, "/ready").await;

        assert_eq!(status, 503, "failed is not ready");
        assert_eq!(body["launch_id"], "nonce-fail");
        assert_eq!(body["state"], "failed");
        assert_eq!(body["error_class"], "hub_auth");
        assert_eq!(body["error_detail"], "handshake auth failed: HTTP 401");
        assert!(body["state_changed_at"].is_u64());
        assert!(body["pid"].is_u64());
        assert!(body["version"].is_string());
        let starting = DiagHandle::new(None);
        let bound2 = serve(DiagListener::Tcp(0), starting, None)
            .await
            .expect("bind");
        let (_, start_body) = get_json(bound2.port.expect("tcp port"), "/ready").await;
        assert_eq!(start_body["state"], "starting");
        assert!(
            start_body.get("error_class").is_none(),
            "error_class must be omitted unless failed"
        );
        assert!(
            start_body.get("error_detail").is_none(),
            "error_detail must be omitted unless failed"
        );
    }

    #[tokio::test]
    async fn ready_failed_hub_connect_and_unknown_classes() {
        let handle = DiagHandle::new(None);
        let bound = serve(DiagListener::Tcp(0), handle.clone(), None)
            .await
            .expect("bind");
        let port = bound.port.expect("tcp port");

        handle.set_failed(ErrorClass::HubConnect, "network error: connection refused");
        let (status, body) = get_json(port, "/ready").await;
        assert_eq!(status, 503);
        assert_eq!(body["state"], "failed");
        assert_eq!(body["error_class"], "hub_connect");
        assert_eq!(body["error_detail"], "network error: connection refused");

        handle.set_failed(ErrorClass::Unknown, "something else");
        let (status, body) = get_json(port, "/ready").await;
        assert_eq!(status, 503);
        assert_eq!(body["state"], "failed");
        assert_eq!(body["error_class"], "unknown");
        assert_eq!(body["error_detail"], "something else");
    }

    #[tokio::test]
    async fn failed_is_sticky_against_later_lifecycle_transitions() {
        let handle = DiagHandle::new(None);
        let bound = serve(DiagListener::Tcp(0), handle.clone(), None)
            .await
            .expect("bind");
        let port = bound.port.expect("tcp port");

        handle.set_failed(ErrorClass::HubAuth, "handshake auth failed: HTTP 401");
        handle.set_connected();
        handle.set_disconnected();
        handle.set_shutting_down();
        handle.set_terminal_close(4103);

        let (status, body) = get_json(port, "/ready").await;
        assert_eq!(status, 503);
        assert_eq!(body["state"], "failed");
        assert_eq!(body["error_class"], "hub_auth");
        assert_eq!(body["error_detail"], "handshake auth failed: HTTP 401");
        assert!(
            body.get("last_close_code").is_none(),
            "failed must not advertise last_close_code after set_terminal_close"
        );
    }

    #[test]
    fn error_detail_is_truncated_to_cap() {
        let handle = DiagHandle::new(None);
        let long = "x".repeat(MAX_ERROR_DETAIL_BYTES + 64);
        handle.set_failed(ErrorClass::Unknown, long);
        let body = handle.ready_body();
        let detail = body.error_detail.expect("detail");
        assert_eq!(detail.len(), MAX_ERROR_DETAIL_BYTES);
    }

    #[test]
    fn error_detail_truncation_respects_utf8_char_boundary() {
        let mut long = "a".repeat(MAX_ERROR_DETAIL_BYTES - 1);
        long.push('é');
        assert_eq!(long.len(), MAX_ERROR_DETAIL_BYTES + 1);

        let handle = DiagHandle::new(None);
        handle.set_failed(ErrorClass::Unknown, long);
        let detail = handle.ready_body().error_detail.expect("detail");
        assert!(
            detail.len() <= MAX_ERROR_DETAIL_BYTES,
            "truncated length {}",
            detail.len()
        );
        assert!(
            detail.is_char_boundary(detail.len()),
            "must not split a multi-byte char"
        );
        assert!(detail.ends_with('a') || detail.ends_with('é'));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_socket_serves_ready_and_rebinds_over_stale_socket() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sock = dir.path().join("ws.sock");

        drop(std::os::unix::net::UnixListener::bind(&sock).expect("stale bind"));

        let handle = DiagHandle::new(Some("nonce-uds".to_owned()));
        let _bound = serve(DiagListener::Unix(sock.clone()), handle.clone(), None)
            .await
            .expect("bind over stale socket");
        handle.set_connected();

        use std::os::unix::fs::PermissionsExt as _;
        let mode = fs::metadata(&sock)
            .expect("socket meta")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600, "socket must be owner-only");

        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let mut stream = tokio::net::UnixStream::connect(&sock)
            .await
            .expect("connect");
        stream
            .write_all(b"GET /ready HTTP/1.1\r\nHost: ws\r\nConnection: close\r\n\r\n")
            .await
            .expect("write request");
        let mut response = Vec::new();
        stream
            .read_to_end(&mut response)
            .await
            .expect("read response");
        let response = String::from_utf8_lossy(&response);
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        let body = response.split("\r\n\r\n").nth(1).expect("body");
        let json_start = body.find('{').expect("json start");
        let json_end = body.rfind('}').expect("json end");
        let parsed: Value = serde_json::from_str(&body[json_start..=json_end]).expect("json");
        assert_eq!(parsed["launch_id"], "nonce-uds");
        assert_eq!(parsed["state"], "connected");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn private_routes_bind_owner_only_and_do_not_replace_live_server() {
        use std::os::unix::fs::PermissionsExt as _;
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let dir = tempfile::tempdir().expect("tempdir");
        let private = dir.path().join("private");
        fs::create_dir(&private).expect("private dir");
        fs::set_permissions(&private, fs::Permissions::from_mode(0o755)).expect("mode");
        let sock = private.join("control.sock");
        let routes = || Router::new().route("/lifecycle/test", get(|| async { "ok" }));
        assert!(serve_private_routes(sock.clone(), routes()).await.is_err());
        fs::set_permissions(&private, fs::Permissions::from_mode(0o700)).expect("mode");
        let first = serve_private_routes(sock.clone(), routes())
            .await
            .expect("private bind");
        assert_eq!(
            0o700,
            fs::metadata(&private).expect("dir").permissions().mode() & 0o777
        );
        assert_eq!(
            0o600,
            fs::metadata(&sock).expect("socket").permissions().mode() & 0o777
        );
        assert!(serve_private_routes(sock.clone(), routes()).await.is_err());
        let mut stream = tokio::net::UnixStream::connect(&sock)
            .await
            .expect("connect");
        stream
            .write_all(b"GET /lifecycle/test HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n")
            .await
            .expect("request");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.expect("response");
        assert!(String::from_utf8_lossy(&response).starts_with("HTTP/1.1 200"));
        first.task.abort();
        let _ = first.task.await;
        let rebound = serve_private_routes(sock, routes())
            .await
            .expect("replace stale socket");
        rebound.task.abort();
        let _ = rebound.task.await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn private_routes_reject_files_and_symlinks_without_touching_them() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = tempfile::tempdir().expect("tempdir");
        let private = dir.path().join("private");
        fs::create_dir(&private).expect("private dir");
        fs::set_permissions(&private, fs::Permissions::from_mode(0o700)).expect("mode");
        let sock = private.join("control.sock");
        fs::write(&sock, "keep").expect("existing file");
        assert!(
            serve_private_routes(sock.clone(), Router::new())
                .await
                .is_err()
        );
        assert_eq!("keep", fs::read_to_string(&sock).expect("file intact"));
        fs::remove_file(&sock).expect("remove test file");
        let victim = dir.path().join("victim");
        fs::write(&victim, "keep").expect("victim");
        symlink(&victim, &sock).expect("socket symlink");
        assert!(
            serve_private_routes(sock.clone(), Router::new())
                .await
                .is_err()
        );
        assert_eq!("keep", fs::read_to_string(&victim).expect("victim intact"));
        fs::remove_file(&sock).expect("remove symlink");
        fs::remove_file(private.join(".control.sock.lock")).expect("remove lock");
        symlink(&victim, private.join(".control.sock.lock")).expect("lock symlink");
        assert!(serve_private_routes(sock, Router::new()).await.is_err());
        assert_eq!("keep", fs::read_to_string(&victim).expect("victim intact"));
        let alias = dir.path().join("alias");
        symlink(&private, &alias).expect("parent symlink");
        assert!(
            serve_private_routes(alias.join("control.sock"), Router::new())
                .await
                .is_err()
        );
        assert!(prepare_private_directory(&alias).is_err());
        let nested = private.join("handlers");
        symlink(&private, &nested).expect("nested state symlink");
        assert!(prepare_private_directory(&nested).is_err());
    }

    #[tokio::test]
    async fn extra_routes_are_served_without_shadowing_builtin_routes() {
        let extra_routes = Router::new()
            .route("/extra", get(|| async { "extra" }))
            .route("/ready", get(|| async { "shadowed" }));
        let bound = serve_with(
            DiagListener::Tcp(0),
            DiagHandle::new(Some("nonce-extra".to_owned())),
            DiagServeOptions {
                log_file: None,
                extra_routes,
            },
        )
        .await
        .expect("bind");
        let port = bound.port.expect("tcp port");

        let (status, _, body) = get_text(port, "/extra").await;
        assert_eq!(200, status);
        assert_eq!("extra", body);

        let (status, ready) = get_json(port, "/ready").await;
        assert_eq!(503, status, "the built-in /ready still answers");
        assert_eq!(ready["launch_id"], "nonce-extra");

        let (status, _, _) = get_text(port, "/missing").await;
        assert_eq!(404, status);
    }

    #[tokio::test]
    async fn tcp_bind_conflict_surfaces_as_error() {
        let first = serve(DiagListener::Tcp(0), DiagHandle::new(None), None)
            .await
            .expect("first bind");
        let port = first.port.expect("tcp port");
        let err = serve(DiagListener::Tcp(port), DiagHandle::new(None), None).await;
        assert!(err.is_err(), "second bind on the same port must fail");
    }

    async fn get_text(port: u16, path: &str) -> (u16, Option<String>, String) {
        let response = reqwest::get(format!("http://127.0.0.1:{port}{path}"))
            .await
            .expect("request");
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .map(|v| v.to_str().expect("content-type").to_owned());
        (status, content_type, response.text().await.expect("body"))
    }

    async fn serve_with_log(log_file: Option<PathBuf>) -> u16 {
        let bound = serve(DiagListener::Tcp(0), DiagHandle::new(None), log_file)
            .await
            .expect("bind");
        bound.port.expect("tcp port")
    }

    #[tokio::test]
    async fn logs_tails_requested_bytes_as_plain_text() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = dir.path().join("ws.log");
        fs::write(&log, "0123456789").expect("write log");
        let port = serve_with_log(Some(log)).await;

        let (status, content_type, body) = get_text(port, "/logs?tail_bytes=4").await;
        assert_eq!(status, 200);
        assert_eq!(content_type.as_deref(), Some("text/plain; charset=utf-8"));
        assert_eq!(body, "6789");

        // A tail larger than the file returns the whole file.
        let (status, _, body) = get_text(port, "/logs?tail_bytes=1000").await;
        assert_eq!(status, 200);
        assert_eq!(body, "0123456789");
    }

    #[tokio::test]
    async fn logs_default_and_hard_cap_bound_the_response() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = dir.path().join("ws.log");
        // Larger than the hard cap; ends with a marker to prove we got the tail.
        let mut content = vec![b'a'; (MAX_LOG_TAIL_BYTES + 4096) as usize];
        content.extend_from_slice(b"END-MARKER");
        fs::write(&log, &content).expect("write log");
        let port = serve_with_log(Some(log)).await;

        let (status, _, body) = get_text(port, "/logs").await;
        assert_eq!(status, 200);
        assert_eq!(body.len() as u64, DEFAULT_LOG_TAIL_BYTES);
        assert!(body.ends_with("END-MARKER"));

        let (status, _, body) = get_text(port, "/logs?tail_bytes=999999999").await;
        assert_eq!(status, 200);
        assert_eq!(body.len() as u64, MAX_LOG_TAIL_BYTES, "hard cap applies");
        assert!(body.ends_with("END-MARKER"));
    }

    #[tokio::test]
    async fn logs_tail_is_lossy_utf8() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = dir.path().join("ws.log");
        // 'é' is 0xC3 0xA9; a 1-byte tail cuts the sequence mid-char.
        fs::write(&log, "aé").expect("write log");
        let port = serve_with_log(Some(log)).await;

        let (status, _, body) = get_text(port, "/logs?tail_bytes=1").await;
        assert_eq!(status, 200);
        assert_eq!(body, "\u{FFFD}", "a torn UTF-8 boundary must be lossy");
    }

    #[tokio::test]
    async fn logs_without_log_file_is_404() {
        let port = serve_with_log(None).await;
        let (status, _, _) = get_text(port, "/logs").await;
        assert_eq!(status, 404);
    }

    #[tokio::test]
    async fn logs_missing_log_file_is_404() {
        let dir = tempfile::tempdir().expect("tempdir");
        let port = serve_with_log(Some(dir.path().join("never-created.log"))).await;
        let (status, _, _) = get_text(port, "/logs").await;
        assert_eq!(status, 404);
    }

    #[tokio::test]
    async fn logs_redacts_secrets_from_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = dir.path().join("ws.log");
        let xai_key = "xai-1234567890abcdefghij123456";
        let sk_key = "sk-proj1234567890abcdefghij1234";
        let bearer = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.signature123456";
        fs::write(
            &log,
            format!("key={xai_key}\nopenai={sk_key}\nAuthorization: Bearer {bearer}\napi_key=supersecretvalue123\n"),
        )
        .expect("write log");
        let port = serve_with_log(Some(log)).await;

        let (status, _, body) = get_text(port, "/logs?tail_bytes=4096").await;
        assert_eq!(status, 200);
        assert!(!body.contains(xai_key), "xai key leaked: {body}");
        assert!(!body.contains(sk_key), "sk key leaked: {body}");
        assert!(!body.contains(bearer), "bearer token leaked: {body}");
        assert!(
            !body.contains("supersecretvalue123"),
            "api_key assignment leaked: {body}"
        );
        assert!(body.contains(REDACTED_SECRET), "expected redaction marker");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_socket_creates_0700_parent_dir_and_0600_socket() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let nested_parent = dir.path().join("diag-nested");
        let sock = nested_parent.join("ws.sock");

        let handle = DiagHandle::new(Some("nonce-nested".to_owned()));
        let _bound = serve(DiagListener::Unix(sock.clone()), handle, None)
            .await
            .expect("bind in nested dir");
        assert_eq!(
            fs::metadata(&nested_parent)
                .expect("parent meta")
                .permissions()
                .mode()
                & 0o777,
            0o700,
            "missing parent dir must be created 0o700"
        );
        assert_eq!(
            fs::metadata(&sock)
                .expect("socket meta")
                .permissions()
                .mode()
                & 0o777,
            0o600,
            "socket must be 0o600"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_socket_rejects_peer_with_mismatched_uid() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let dir = tempfile::tempdir().expect("tempdir");
        let sock = dir.path().join("uid-check.sock");
        let raw_listener = bind_owner_only_unix_socket(&sock).expect("bind");
        let my_uid = unsafe { libc::geteuid() };
        let listener = SameUidUnixListener::with_expected_uid(raw_listener, my_uid.wrapping_add(1));
        let app = Router::new().route("/ready", get(|| async { "ok" }));
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut stream = tokio::net::UnixStream::connect(&sock)
            .await
            .expect("connect");
        let _ = stream
            .write_all(b"GET /ready HTTP/1.1\r\nHost: ws\r\nConnection: close\r\n\r\n")
            .await;
        let mut response = Vec::new();
        let _ = stream.read_to_end(&mut response).await;
        assert!(
            response.is_empty(),
            "mismatched-UID peer must be dropped without HTTP response, got: {}",
            String::from_utf8_lossy(&response)
        );
        task.abort();
    }
}
