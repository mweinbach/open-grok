//! WebSocket server for remote agent connections.
//!
//! This module provides a WebSocket server that allows remote TUI clients to
//! connect to a grok agent running on a different machine.
//!
//! The agent persists across WebSocket reconnections: a single MvpAgent instance
//! is created on first connection and reused for all subsequent connections. This
//! ensures that session actors (and any in-flight prompts) survive client
//! disconnects — when a client reconnects and loads an existing session, ongoing
//! work continues to stream to the new connection.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io;
use std::net::SocketAddr;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use axum::{
    Router,
    extract::{
        ConnectInfo, Query, State,
        ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade, close_code},
    },
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
};
use futures::{SinkExt, StreamExt};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader, simplex};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::time::{Duration, Instant};
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use agent_client_protocol as acp;
use xai_acp_lib::{
    AcpAgentGatewayReceiver as GatewayReceiver, AcpAgentGatewaySender as GatewaySender,
    AcpClientMessage, LineBufferedRead, MAX_LINE_SIZE,
};

use crate::agent::config::{Config as AgentConfig, ModelEntry};
use crate::agent::models::{ModelFetchAuth, prefetch_models_blocking};
use crate::agent::mvp_agent::MvpAgent;

use indexmap::IndexMap;

/// Maximum parked reverse-RPC requests held during a brief client reconnect window.
const MAX_PARKED_RPCS: usize = 64;
/// How long reverse-RPC requests survive waiting for a client reconnect before failing cleanly.
const RECONNECT_PARK_GRACE: Duration = Duration::from_secs(30);

struct ActiveClient {
    id: u64,
    tx: mpsc::UnboundedSender<AcpClientMessage>,
    disconnect: CancellationToken,
}

struct ParkedRpc {
    msg: AcpClientMessage,
    expires_at: Instant,
}

/// Single-client relay router with reconnect parking for reverse-RPCs.
struct RelayRouter {
    active: Option<ActiveClient>,
    parked_rpcs: VecDeque<ParkedRpc>,
    next_client_id: u64,
}

impl RelayRouter {
    fn new() -> Self {
        Self {
            active: None,
            parked_rpcs: VecDeque::new(),
            next_client_id: 1,
        }
    }

    /// Install a new active client, cleanly disconnecting any prior active client
    /// first so outbound traffic is never silently hijacked across live clients.
    /// Returns the monotonic connection id assigned to the new client.
    fn install_client(
        &mut self,
        tx: mpsc::UnboundedSender<AcpClientMessage>,
        disconnect: CancellationToken,
    ) -> u64 {
        if let Some(prev) = self.active.take() {
            warn!(
                prev_client_id = prev.id,
                "Superseding active WebSocket client with newly connected client"
            );
            prev.disconnect.cancel();
            drop(prev.tx);
        }
        let id = self.next_client_id;
        self.next_client_id = self.next_client_id.saturating_add(1);
        self.active = Some(ActiveClient { id, tx, disconnect });
        self.flush_parked(Instant::now());
        id
    }

    /// Clear the active client slot only if it still matches `client_id`.
    fn clear_client(&mut self, client_id: u64) {
        if self.active.as_ref().is_some_and(|c| c.id == client_id) {
            self.active = None;
        }
    }

    fn route_message(&mut self, msg: AcpClientMessage, now: Instant, park_grace: Duration) {
        let undelivered = if let Some(active) = &self.active {
            match active.tx.send(msg) {
                Ok(()) => return,
                Err(mpsc::error::SendError(returned)) => {
                    active.disconnect.cancel();
                    self.active = None;
                    returned
                }
            }
        } else {
            msg
        };

        if is_reverse_rpc(&undelivered) {
            self.prune_expired(now);
            if self.parked_rpcs.len() >= MAX_PARKED_RPCS {
                let _ = self.parked_rpcs.pop_front();
                warn!("Parked reverse-RPC buffer full; dropping oldest pending request");
            }
            self.parked_rpcs.push_back(ParkedRpc {
                msg: undelivered,
                expires_at: now + park_grace,
            });
        }
    }

    fn flush_parked(&mut self, now: Instant) {
        self.prune_expired(now);
        while let Some(parked) = self.parked_rpcs.pop_front() {
            let Some(active) = &self.active else {
                self.parked_rpcs.push_front(parked);
                break;
            };
            if let Err(mpsc::error::SendError(returned)) = active.tx.send(parked.msg) {
                active.disconnect.cancel();
                self.active = None;
                self.parked_rpcs.push_front(ParkedRpc {
                    msg: returned,
                    expires_at: parked.expires_at,
                });
                break;
            }
        }
    }

    /// Drop any expired parked reverse-RPCs (so their oneshots fail cleanly) and
    /// return the earliest remaining expiry deadline, if any.
    fn prune_expired(&mut self, now: Instant) -> Option<Instant> {
        while let Some(front) = self.parked_rpcs.front() {
            if front.expires_at <= now {
                let _ = self.parked_rpcs.pop_front();
            } else {
                break;
            }
        }
        self.parked_rpcs.front().map(|p| p.expires_at)
    }

    fn next_expiry(&self) -> Option<Instant> {
        self.parked_rpcs.front().map(|p| p.expires_at)
    }
}

fn is_reverse_rpc(msg: &AcpClientMessage) -> bool {
    !matches!(
        msg,
        AcpClientMessage::SessionNotification(_) | AcpClientMessage::ExtNotification(_)
    )
}

type SharedRelayRouter = Rc<RefCell<RelayRouter>>;

/// Validate and normalize an inbound WebSocket text/UTF-8 frame before writing
/// into the internal NDJSON pipe. Rejects oversized frames and embedded newlines
/// (preventing NDJSON frame-splitting injection).
fn sanitize_ws_inbound_frame(
    raw: &str,
    max_line_size: usize,
) -> Result<Option<String>, &'static str> {
    let trimmed = raw.trim_end_matches(['\r', '\n']);
    if trimmed == "ping" || trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() > max_line_size {
        return Err("WebSocket frame exceeds maximum ACP line size");
    }
    if trimmed.contains(['\n', '\r']) {
        return Err("WebSocket frame contains embedded newline");
    }
    Ok(Some(trimmed.to_string()))
}

/// Read a single `\n`-delimited line from a Tokio `AsyncBufRead`, capped at
/// `max_line_size` bytes before extending the buffer.
async fn read_line_capped_tokio<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_line_size: usize,
) -> io::Result<usize> {
    buf.clear();
    loop {
        let (consumed, done) = {
            let available = reader.fill_buf().await?;
            if available.is_empty() {
                return Ok(buf.len());
            }
            match available.iter().position(|&b| b == b'\n') {
                Some(pos) => {
                    let take = pos + 1;
                    if buf.len().saturating_add(take) > max_line_size {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "ACP message exceeds {max_line_size} byte limit ({} bytes read)",
                                buf.len().saturating_add(take)
                            ),
                        ));
                    }
                    buf.extend_from_slice(&available[..take]);
                    (take, true)
                }
                None => {
                    if buf.len().saturating_add(available.len()) > max_line_size {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "ACP message exceeds {max_line_size} byte limit ({} bytes read)",
                                buf.len().saturating_add(available.len())
                            ),
                        ));
                    }
                    buf.extend_from_slice(available);
                    (available.len(), false)
                }
            }
        };
        reader.consume(consumed);
        if done {
            return Ok(buf.len());
        }
    }
}

async fn run_relay_router(
    mut gw_rx: mpsc::UnboundedReceiver<AcpClientMessage>,
    router: SharedRelayRouter,
    park_grace: Duration,
) {
    loop {
        let next_expiry = router.borrow().next_expiry();
        tokio::select! {
            maybe_msg = gw_rx.recv() => {
                let Some(msg) = maybe_msg else {
                    break;
                };
                router.borrow_mut().route_message(msg, Instant::now(), park_grace);
            }
            _ = async {
                match next_expiry {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                router.borrow_mut().prune_expired(Instant::now());
            }
        }
    }
}

const MAX_BUFFER_SIZE: usize = 8 * 1024 * 1024;
const KEEPALIVE_INTERVAL_SECS: u64 = 15;

/// Configuration for the agent WebSocket server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Address to bind the server to
    pub bind_addr: SocketAddr,
    /// Secret token for client authentication (required)
    pub secret: String,
}

/// Shared state for the WebSocket server.
struct ServerState {
    agent_config: AgentConfig,
    secret: String,
    /// Persistent agent slot. Lazily initialised on first connection; protected
    /// by a tokio Mutex so the axum handler (which is `Send`) can acquire it.
    agent_slot: tokio::sync::Mutex<AgentSlot>,
    /// Monotonic id for each boot attempt. Reclaim/fail/drop must match it
    /// or a stale waiter can clobber a newer `Booting` and spawn a second agent.
    boot_gen: AtomicU64,
}

/// Lifecycle of the persistent agent OS thread.
enum AgentSlot {
    Down,
    /// In-flight spawn. `watch` wakes waiters when the slot leaves this state.
    Booting {
        boot_id: u64,
        rx: tokio::sync::watch::Receiver<()>,
    },
    Up(mpsc::UnboundedSender<NewConnectionChannels>),
}

fn is_boot_gen(slot: &AgentSlot, boot_id: u64) -> bool {
    matches!(slot, AgentSlot::Booting { boot_id: id, .. } if *id == boot_id)
}

/// Channels bridging a single WebSocket connection to the agent thread.
struct NewConnectionChannels {
    from_ws_rx: mpsc::UnboundedReceiver<String>,
    to_ws_tx: mpsc::UnboundedSender<String>,
    disconnect: CancellationToken,
}

/// Query parameters for WebSocket connection.
#[derive(Debug, serde::Deserialize, Default)]
pub(crate) struct WsQueryParams {
    #[serde(rename = "server-key")]
    pub server_key: Option<String>,
}

/// Validate the bearer token from request headers or query parameters.
fn validate_auth(headers: &HeaderMap, query: &WsQueryParams, expected_secret: &str) -> bool {
    // Try Authorization header
    if let Some(token) = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
    {
        return token == expected_secret;
    }

    // Fall back to query parameter for browser connections
    if let Some(ref key) = query.server_key {
        return key == expected_secret;
    }

    false
}

/// WebSocket upgrade handler with authentication.
async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<ServerState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(query): Query<WsQueryParams>,
) -> Response {
    // Validate secret token from header or query param
    if !validate_auth(&headers, &query, &state.secret) {
        warn!("Unauthorized connection attempt from {}", addr);
        return (
            StatusCode::UNAUTHORIZED,
            "Invalid or missing authorization token",
        )
            .into_response();
    }

    info!("Authenticated WebSocket connection from {}", addr);
    ws.on_upgrade(move |socket| handle_connection(socket, state, addr))
}

/// Start the persistent agent if needed and return its connection sender.
///
/// Ready covers runtime build only. Waiters do not hold the slot lock.
async fn ensure_persistent_agent(
    state: &ServerState,
) -> Option<mpsc::UnboundedSender<NewConnectionChannels>> {
    loop {
        let mut slot = state.agent_slot.lock().await;
        match &*slot {
            AgentSlot::Up(tx) if !tx.is_closed() => return Some(tx.clone()),
            AgentSlot::Up(_) => {
                warn!("Persistent agent thread died — will respawn");
                *slot = AgentSlot::Down;
            }
            AgentSlot::Booting { boot_id, rx } => {
                let boot_id = *boot_id;
                let rx = rx.clone();
                drop(slot);
                reclaim_abandoned_boot(&state.agent_slot, rx, boot_id).await;
            }
            AgentSlot::Down => {
                let (conn_tx, conn_rx) = mpsc::unbounded_channel();
                let (ready_tx, ready_rx) =
                    tokio::sync::oneshot::channel::<Result<(), std::io::ErrorKind>>();
                let (boot_tx, boot_rx) = tokio::sync::watch::channel(());
                let boot_id = state.boot_gen.fetch_add(1, Ordering::Relaxed) + 1;
                *slot = AgentSlot::Booting {
                    boot_id,
                    rx: boot_rx,
                };
                let agent_config = state.agent_config.clone();
                drop(slot);
                // Drop of this future (client gone mid-ready) must leave the
                // slot, or later callers spin forever on a dead watch.
                let mut boot = BootSlotGuard::new(&state.agent_slot, boot_tx, boot_id);
                if let Err(e) = thread::Builder::new()
                    .name("agent-persistent".into())
                    .spawn(move || persistent_agent_thread(agent_config, conn_rx, ready_tx))
                {
                    warn!(error = %e, "Failed to spawn persistent agent thread");
                    return fail_boot(&state.agent_slot, boot_id).await;
                }
                match ready_rx.await {
                    Ok(Ok(())) => {
                        let mut slot = state.agent_slot.lock().await;
                        if is_boot_gen(&slot, boot_id) {
                            *slot = AgentSlot::Up(conn_tx.clone());
                            drop(slot);
                            boot.notify_waiters();
                            info!("Persistent agent thread spawned");
                            return Some(conn_tx);
                        }
                        // Another attempt owns the slot; drop conn_tx so this
                        // thread's receiver closes instead of going live.
                        drop(slot);
                        boot.notify_waiters();
                    }
                    Ok(Err(kind)) => {
                        warn!(?kind, "Persistent agent runtime failed");
                        return fail_boot(&state.agent_slot, boot_id).await;
                    }
                    Err(_) => {
                        warn!("Persistent agent thread died during startup");
                        return fail_boot(&state.agent_slot, boot_id).await;
                    }
                }
            }
        }
    }
}

/// Resets a `Booting` slot whose watch sender vanished (cancel / panic).
///
/// `changed()` then returns immediately; without reclaim, waiters loop on
/// `Booting` forever and the agent can never start again.
async fn reclaim_abandoned_boot(
    slot: &tokio::sync::Mutex<AgentSlot>,
    mut rx: tokio::sync::watch::Receiver<()>,
    boot_id: u64,
) {
    if rx.changed().await.is_err() {
        let mut slot = slot.lock().await;
        if is_boot_gen(&slot, boot_id) {
            *slot = AgentSlot::Down;
        }
    }
}

/// Best-effort revert of `Booting` if `ensure_persistent_agent` is dropped
/// before it stores `Up` or `Down`. `try_lock` is enough: a waiter that
/// holds the mutex will see the dropped sender and reclaim.
#[must_use]
struct BootSlotGuard<'a> {
    slot: &'a tokio::sync::Mutex<AgentSlot>,
    boot_tx: Option<tokio::sync::watch::Sender<()>>,
    boot_id: u64,
}

impl<'a> BootSlotGuard<'a> {
    fn new(
        slot: &'a tokio::sync::Mutex<AgentSlot>,
        boot_tx: tokio::sync::watch::Sender<()>,
        boot_id: u64,
    ) -> Self {
        Self {
            slot,
            boot_tx: Some(boot_tx),
            boot_id,
        }
    }

    fn notify_waiters(&mut self) {
        if let Some(tx) = self.boot_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for BootSlotGuard<'_> {
    fn drop(&mut self) {
        let Some(tx) = self.boot_tx.take() else {
            return;
        };
        if let Ok(mut slot) = self.slot.try_lock()
            && is_boot_gen(&slot, self.boot_id)
        {
            *slot = AgentSlot::Down;
        }
        drop(tx);
    }
}

async fn fail_boot(
    slot: &tokio::sync::Mutex<AgentSlot>,
    boot_id: u64,
) -> Option<mpsc::UnboundedSender<NewConnectionChannels>> {
    let mut slot = slot.lock().await;
    if is_boot_gen(&slot, boot_id) {
        *slot = AgentSlot::Down;
    }
    None
}

fn persistent_agent_thread(
    agent_config: AgentConfig,
    conn_rx: mpsc::UnboundedReceiver<NewConnectionChannels>,
    ready_tx: tokio::sync::oneshot::Sender<Result<(), std::io::ErrorKind>>,
) -> std::io::Result<()> {
    let mut builder = tokio::runtime::Builder::new_current_thread();
    let rt = match xai_tty_utils::runtime::build_with_blocking_pool(builder.enable_all()) {
        Ok(rt) => {
            if ready_tx.send(Ok(())).is_err() {
                // Booter cancelled; drop `rt` so its keep-alive pool does
                // not overlap a respawn's 16-wide pre-warm (EAGAIN).
                return Ok(());
            }
            rt
        }
        Err(e) => {
            warn!(error = %e, "Failed to create runtime for agent");
            let _ = ready_tx.send(Err(e.kind()));
            return Err(e);
        }
    };

    // Same abandon after a successful ack: cancel drops `conn_tx`.
    if conn_rx.is_closed() {
        return Ok(());
    }

    // Prefetch is HTTP; it must not delay the first WS.
    let auth = agent_config.create_auth_manager().current();
    let fetch_auth = ModelFetchAuth::resolve(&agent_config.endpoints, auth.is_some());
    let prefetched_models = if auth.is_some()
        || agent_config.endpoints.has_custom_endpoint()
        || fetch_auth != ModelFetchAuth::Session
    {
        prefetch_models_blocking(&agent_config.endpoints, auth.as_ref(), fetch_auth)
    } else {
        None
    };
    info!("Prefetched models: {:?}", prefetched_models);

    if conn_rx.is_closed() {
        return Ok(());
    }

    // Declared before the `LocalSet` so it is dropped after the `LocalRef` tasks on it, on unwind too; see `LocalRef`.
    let mut keepalive: Option<Rc<MvpAgent>> = None;
    let local_set = tokio::task::LocalSet::new();
    local_set.block_on(&rt, async {
        run_persistent_agent(agent_config, conn_rx, prefetched_models, &mut keepalive).await
    });
    drop(local_set);
    drop(keepalive);

    warn!("Persistent agent thread exiting");
    Ok(())
}

/// Handle an authenticated WebSocket connection.
///
/// On first connection, spawns a persistent agent thread that owns the MvpAgent.
/// On subsequent connections (reconnects), sends new WS channels to the existing
/// agent thread so that session actors can continue streaming to the new client.
async fn handle_connection(ws: WebSocket, state: Arc<ServerState>, peer_addr: SocketAddr) {
    info!("New WebSocket connection from {}", peer_addr);

    let (mut ws_write, mut ws_read) = ws.split();

    // Channels for bridging WS <-> Agent thread
    let (to_agent_tx, to_agent_rx) = mpsc::unbounded_channel::<String>();
    let (from_agent_tx, mut from_agent_rx) = mpsc::unbounded_channel::<String>();
    let disconnect = CancellationToken::new();

    let attached = match ensure_persistent_agent(&state).await {
        Some(tx) => {
            let sent = tx
                .send(NewConnectionChannels {
                    from_ws_rx: to_agent_rx,
                    to_ws_tx: from_agent_tx,
                    disconnect: disconnect.clone(),
                })
                .is_ok();
            if !sent {
                warn!("Failed to send connection channels to agent thread");
                let mut slot = state.agent_slot.lock().await;
                if let AgentSlot::Up(live) = &*slot
                    && live.is_closed()
                {
                    *slot = AgentSlot::Down;
                }
            }
            sent
        }
        None => {
            warn!("Persistent agent is not available");
            false
        }
    };
    if !attached {
        // Do not start the ping loop: the client would see a live socket
        // that never reaches the agent.
        let _ = ws_write
            .send(Message::Close(Some(CloseFrame {
                code: close_code::AGAIN,
                reason: "persistent agent unavailable".into(),
            })))
            .await;
        return;
    }

    // Task: Read from WS, send to agent thread
    let read_cancel = disconnect.clone();
    let mut read_task = tokio::spawn(async move {
        loop {
            let maybe_msg = tokio::select! {
                biased;
                _ = read_cancel.cancelled() => break,
                msg = ws_read.next() => msg,
            };
            let Some(msg) = maybe_msg else { break };
            match msg {
                Ok(Message::Text(text)) => {
                    match sanitize_ws_inbound_frame(text.as_ref(), MAX_LINE_SIZE) {
                        Ok(Some(line)) => {
                            if to_agent_tx.send(line).is_err() {
                                break;
                            }
                        }
                        Ok(None) => {}
                        Err(reason) => {
                            warn!(peer = %peer_addr, reason, "Closing WS connection on invalid inbound text frame");
                            break;
                        }
                    }
                }
                Ok(Message::Binary(bin)) => {
                    if let Ok(s) = std::str::from_utf8(&bin) {
                        match sanitize_ws_inbound_frame(s, MAX_LINE_SIZE) {
                            Ok(Some(line)) => {
                                if to_agent_tx.send(line).is_err() {
                                    break;
                                }
                            }
                            Ok(None) => {}
                            Err(reason) => {
                                warn!(peer = %peer_addr, reason, "Closing WS connection on invalid inbound binary frame");
                                break;
                            }
                        }
                    }
                }
                Ok(Message::Close(frame)) => {
                    if let Some(f) = frame {
                        info!(
                            "WebSocket close from {}: {} {}",
                            peer_addr, f.code, f.reason
                        );
                    }
                    break;
                }
                Ok(Message::Ping(_)) | Ok(Message::Pong(_)) => {}
                Err(e) => {
                    warn!("WebSocket read error from {}: {:?}", peer_addr, e);
                    break;
                }
            }
        }
    });

    // Task: Read from agent thread, send to WS (with keepalive)
    let write_cancel = disconnect.clone();
    let mut write_task = tokio::spawn(async move {
        let mut keepalive = tokio::time::interval(Duration::from_secs(KEEPALIVE_INTERVAL_SECS));

        loop {
            tokio::select! {
                biased;
                _ = write_cancel.cancelled() => {
                    let _ = ws_write
                        .send(Message::Close(Some(CloseFrame {
                            code: close_code::NORMAL,
                            reason: "connection closed".into(),
                        })))
                        .await;
                    break;
                }
                Some(msg) = from_agent_rx.recv() => {
                    if ws_write.send(Message::Text(msg.into())).await.is_err() {
                        break;
                    }
                }
                _ = keepalive.tick() => {
                    if ws_write.send(Message::Ping(vec![].into())).await.is_err() {
                        break;
                    }
                }
                else => break,
            }
        }
    });

    // Wait for either task to complete, then explicitly cancel & abort the sibling
    // so channels drop promptly and no zombie AgentSideConnection stays alive.
    tokio::select! {
        _ = &mut read_task => {
            disconnect.cancel();
            write_task.abort();
            let _ = write_task.await;
        }
        _ = &mut write_task => {
            disconnect.cancel();
            read_task.abort();
            let _ = read_task.await;
        }
    }

    info!("WebSocket connection ended for {}", peer_addr);
}

/// Run the persistent agent on a dedicated thread with LocalSet.
///
/// The MvpAgent is created **once** and reused across WebSocket reconnections.
/// A persistent gateway channel ensures that session actors (which hold cloned
/// `GatewaySender` handles) can always send notifications. A relay task forwards
/// messages from the persistent channel to the *current* ACP connection's channel,
/// so notifications reach whichever client is currently connected.
async fn run_persistent_agent(
    agent_config: AgentConfig,
    mut connection_rx: mpsc::UnboundedReceiver<NewConnectionChannels>,
    prefetched_models: Option<IndexMap<String, ModelEntry>>,
    keepalive: &mut Option<Rc<MvpAgent>>,
) {
    // Persistent gateway channel — the MvpAgent and all session actors hold
    // clones of `gw_tx`. This channel survives across reconnections.
    let (gw_tx, mut gw_rx) = tokio::sync::mpsc::unbounded_channel::<AcpClientMessage>();
    let gateway = GatewaySender::new(gw_tx);

    // Create MvpAgent ONCE -- it persists for the lifetime of the server.
    let auth_manager = Arc::new(agent_config.create_auth_manager());
    // Proactive token refresh; runs until process exit.
    auth_manager.start_proactive_refresh(tokio_util::sync::CancellationToken::new());
    // Restore managed policy right before bootstrap reads it — the agent is created lazily here,
    // so an earlier restore could go stale before the gate.
    crate::managed_config::ensure_managed_policy_present(&auth_manager).await;
    crate::agent::app::apply_otel_config(&auth_manager, &agent_config.grok_com_config);
    let agent = Rc::new(
        MvpAgent::new(gateway, &agent_config, auth_manager, prefetched_models)
            .unwrap_or_else(crate::agent::init::exit_on_config_error),
    );
    // Published before any `LocalRef` task can be spawned, so a panic below cannot free the agent first.
    *keepalive = Some(Rc::clone(&agent));
    agent.models_manager.spawn_background_refresh();

    let router: SharedRelayRouter = Rc::new(RefCell::new(RelayRouter::new()));

    // Relay task: reads from the persistent gateway channel and forwards to
    // whichever ACP connection is currently active, parking reverse-RPCs across
    // brief reconnect windows.
    let router_for_task = router.clone();
    tokio::task::spawn_local(run_relay_router(
        gw_rx,
        router_for_task,
        RECONNECT_PARK_GRACE,
    ));

    // Accept new connections in a loop
    while let Some(channels) = connection_rx.recv().await {
        info!("Agent thread: setting up new ACP connection (reconnect)");
        setup_acp_connection(agent.clone(), channels, router.clone());
    }

    info!("Agent thread: connection channel closed, exiting");
}

/// Set up a new ACP connection for a WebSocket connection, reusing the existing
/// MvpAgent. Supersedes any prior active client cleanly before routing outbound
/// traffic and flushing parked reverse-RPCs to the new client.
fn setup_acp_connection(
    agent: Rc<MvpAgent>,
    channels: NewConnectionChannels,
    router: SharedRelayRouter,
) {
    let NewConnectionChannels {
        mut from_ws_rx,
        to_ws_tx,
        disconnect,
    } = channels;

    // Create new simplex IO streams for this ACP connection
    let (agent_read_rx, mut agent_read_tx) = simplex(MAX_BUFFER_SIZE);
    let (agent_write_rx, agent_write_tx) = simplex(MAX_BUFFER_SIZE);

    let incoming = agent_read_rx.compat();
    let outgoing = agent_write_tx.compat_write();

    // Create a per-connection gateway channel for the GatewayReceiver.
    // The relay task will forward persistent-channel messages here.
    let (conn_gw_tx, conn_gw_rx) = tokio::sync::mpsc::unbounded_channel::<AcpClientMessage>();

    // Install this client (cleanly disconnecting any prior live client first)
    // and flush any parked reverse-RPCs waiting for reconnect.
    let client_id = router
        .borrow_mut()
        .install_client(conn_gw_tx, disconnect.clone());

    // Create new ACP connection reusing the same MvpAgent (via Rc clone).
    // `Agent` is implemented for `Rc<T: Agent>` so this works.
    let incoming = LineBufferedRead::spawn_local(incoming);
    let (conn, handle_io) = acp::AgentSideConnection::new(agent, outgoing, incoming, |fut| {
        tokio::task::spawn_local(fut);
    });
    tokio::task::spawn_local(
        GatewayReceiver::new(conn_gw_rx, conn)
            .with_on_meta(xai_file_utils::trace_context::span_from_meta_traceparent)
            .run(),
    );

    // Task: Forward WS messages → agent (incoming ACP bytes)
    let read_disconnect = disconnect.clone();
    tokio::task::spawn_local(async move {
        loop {
            let maybe_msg = tokio::select! {
                biased;
                _ = read_disconnect.cancelled() => break,
                msg = from_ws_rx.recv() => msg,
            };
            let Some(msg) = maybe_msg else { break };
            // Defense-in-depth against NDJSON framing injection or oversized messages.
            if msg.len() > MAX_LINE_SIZE || msg.contains(['\n', '\r']) {
                warn!(
                    len = msg.len(),
                    "Rejecting invalid WS frame in ACP forwarder"
                );
                read_disconnect.cancel();
                break;
            }
            // Log messages that lack both `id` and `method` — the ACP layer
            // only prints "received message with neither id nor method" without
            // the payload, making debugging impossible.
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&msg)
                && v.get("id").is_none()
                && v.get("method").is_none()
            {
                warn!(
                    len = msg.len(),
                    "incoming WS message has neither id nor method"
                );
            }
            if agent_read_tx.write_all(msg.as_bytes()).await.is_err() {
                break;
            }
            if agent_read_tx.write_all(b"\n").await.is_err() {
                break;
            }
        }
        // WS disconnected — the simplex writer is dropped, causing `handle_io`
        // to complete. The GatewayReceiver for this connection will also stop.
        // But the MvpAgent and session actors stay alive, ready for the next
        // connection.
    });

    // Task: Forward agent messages → WS (outgoing ACP bytes), capped at MAX_LINE_SIZE.
    let write_disconnect = disconnect.clone();
    tokio::task::spawn_local(async move {
        let mut reader = BufReader::new(agent_write_rx);
        let mut line = Vec::new();

        loop {
            let read_res = tokio::select! {
                biased;
                _ = write_disconnect.cancelled() => break,
                res = read_line_capped_tokio(&mut reader, &mut line, MAX_LINE_SIZE) => res,
            };
            match read_res {
                Ok(0) => break,
                Ok(_) => {
                    let Ok(text) = std::str::from_utf8(&line) else {
                        warn!("Non-UTF-8 outbound ACP line; closing WS bridge");
                        write_disconnect.cancel();
                        break;
                    };
                    let msg = text.trim_end_matches(['\r', '\n']);
                    if !msg.is_empty() && to_ws_tx.send(msg.to_string()).is_err() {
                        break;
                    }
                }
                Err(err) => {
                    warn!(%err, "Outbound ACP line read error; closing WS bridge");
                    write_disconnect.cancel();
                    break;
                }
            }
        }
    });

    // Run the ACP IO handler — fire-and-forget since we don't block the
    // connection loop. It completes when the WS disconnects.
    let router_on_end = router;
    tokio::task::spawn_local(async move {
        let _ = handle_io.await;
        disconnect.cancel();
        router_on_end.borrow_mut().clear_client(client_id);
        info!("ACP connection IO handler completed");
    });
}

/// Run the agent WebSocket server.
///
/// This starts a WebSocket server that accepts authenticated connections from
/// remote TUI clients. A single agent instance is shared across all connections
/// (persisted across reconnections) so that in-flight session work survives
/// client disconnects.
///
/// # Arguments
/// * `config` - Server configuration (bind address and secret)
/// * `agent_config` - Agent configuration to use for each connection
///
/// # Example
/// ```ignore
/// let server_config = ServerConfig {
///     bind_addr: "0.0.0.0:9000".parse().unwrap(),
///     secret: "my-secret-token".to_string(),
/// };
/// run_agent_server(server_config, agent_config).await?;
/// ```
pub async fn run_agent_server(
    config: ServerConfig,
    agent_config: AgentConfig,
) -> anyhow::Result<()> {
    let state = Arc::new(ServerState {
        agent_config,
        secret: config.secret,
        agent_slot: tokio::sync::Mutex::new(AgentSlot::Down),
        boot_gen: AtomicU64::new(0),
    });

    let app = Router::new()
        .route("/ws", get(ws_handler))
        .with_state(state);

    let listener = TcpListener::bind(config.bind_addr).await?;
    info!("Agent server listening on ws://{}/ws", config.bind_addr);
    info!(
        "Clients should connect with: --remote ws://{}:{}/ws --secret <token>",
        config.bind_addr.ip(),
        config.bind_addr.port()
    );

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;

    Ok(())
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod server_tests;

#[cfg(test)]
mod ws_framing_and_relay_tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::time::Duration;

    use agent_client_protocol as acp;
    use tokio::io::BufReader;
    use tokio::sync::{mpsc, oneshot};
    use tokio::time::timeout;
    use tokio_util::sync::CancellationToken;
    use xai_acp_lib::{AcpArgs, AcpClientMessage};

    use super::{RelayRouter, read_line_capped_tokio, run_relay_router, sanitize_ws_inbound_frame};

    #[test]
    fn sanitize_ws_inbound_frame_rejects_embedded_newlines_and_oversized_frames() {
        assert_eq!(sanitize_ws_inbound_frame("ping\n", 1024), Ok(None));
        assert_eq!(sanitize_ws_inbound_frame("\r\n", 1024), Ok(None));
        assert_eq!(
            sanitize_ws_inbound_frame("{\"jsonrpc\":\"2.0\",\"id\":1}\r\n", 1024),
            Ok(Some("{\"jsonrpc\":\"2.0\",\"id\":1}".to_string()))
        );
        // NDJSON frame-splitting injection must be rejected.
        assert!(
            sanitize_ws_inbound_frame(
                "{\"jsonrpc\":\"2.0\",\"id\":1}\n{\"jsonrpc\":\"2.0\",\"id\":2}",
                1024
            )
            .is_err()
        );
        assert!(
            sanitize_ws_inbound_frame(
                "{\"jsonrpc\":\"2.0\",\"id\":1}\r{\"jsonrpc\":\"2.0\",\"id\":2}",
                1024
            )
            .is_err()
        );
        // Oversized frame must be rejected.
        assert!(sanitize_ws_inbound_frame(&"a".repeat(32), 16).is_err());
    }

    #[tokio::test]
    async fn read_line_capped_tokio_rejects_oversized_line() {
        let mut reader = BufReader::with_capacity(8, std::io::Cursor::new(b"short\n".as_slice()));
        let mut buf = Vec::new();
        let n = read_line_capped_tokio(&mut reader, &mut buf, 16)
            .await
            .unwrap();
        assert_eq!(n, 6);
        assert_eq!(buf, b"short\n");

        let oversized = vec![b'x'; 32];
        let mut reader = BufReader::with_capacity(8, std::io::Cursor::new(oversized.as_slice()));
        let err = read_line_capped_tokio(&mut reader, &mut buf, 16)
            .await
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn relay_router_supersedes_prior_client_and_parks_reverse_rpcs_across_reconnect() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let router = Rc::new(RefCell::new(RelayRouter::new()));
                let (gw_tx, gw_rx) = mpsc::unbounded_channel();
                tokio::task::spawn_local(run_relay_router(
                    gw_rx,
                    router.clone(),
                    Duration::from_millis(200),
                ));

                // 1. Install Client 1, then Client 2: Client 1 must be cleanly cancelled.
                let (c1_tx, mut c1_rx) = mpsc::unbounded_channel();
                let c1_cancel = CancellationToken::new();
                let c1_id = router.borrow_mut().install_client(c1_tx, c1_cancel.clone());

                let (c2_tx, _c2_rx) = mpsc::unbounded_channel();
                let c2_cancel = CancellationToken::new();
                let c2_id = router.borrow_mut().install_client(c2_tx, c2_cancel.clone());

                assert!(
                    c1_cancel.is_cancelled(),
                    "superseding client must cancel prior client's disconnect token"
                );
                assert!(
                    c1_rx.recv().await.is_none(),
                    "prior client's outbound channel must be closed"
                );
                // Stale disconnect for c1 must NOT clear c2.
                router.borrow_mut().clear_client(c1_id);
                assert!(!c2_cancel.is_cancelled());

                // 2. Disconnect c2, send a reverse-RPC (ExtMethod) during reconnect gap.
                router.borrow_mut().clear_client(c2_id);
                let (resp_tx, mut resp_rx) = oneshot::channel();
                let req = acp::ExtRequest::new(
                    "x.ai/exit_plan_mode",
                    serde_json::value::RawValue::from_string("{}".to_string())
                        .unwrap()
                        .into(),
                );
                gw_tx
                    .send(AcpClientMessage::ExtMethod(AcpArgs {
                        request: req,
                        response_tx: resp_tx,
                    }))
                    .unwrap();

                tokio::task::yield_now().await;
                assert!(
                    resp_rx.try_recv().is_err(),
                    "reverse-RPC oneshot must stay parked during brief reconnect window"
                );

                // 3. Client 3 reconnects within grace -> parked reverse-RPC is delivered!
                let (c3_tx, mut c3_rx) = mpsc::unbounded_channel();
                let c3_cancel = CancellationToken::new();
                let c3_id = router.borrow_mut().install_client(c3_tx, c3_cancel);

                let delivered = timeout(Duration::from_secs(1), c3_rx.recv())
                    .await
                    .expect("parked reverse-RPC should flush on reconnect")
                    .expect("client 3 should receive parked reverse-RPC");
                match delivered {
                    AcpClientMessage::ExtMethod(args) => {
                        assert_eq!(&*args.request.method, "x.ai/exit_plan_mode");
                        let _ = args.response_tx.send(Ok(acp::ExtResponse::new(
                            serde_json::value::RawValue::from_string(
                                r#"{"outcome":"approved"}"#.into(),
                            )
                            .unwrap()
                            .into(),
                        )));
                    }
                    other => panic!("expected ExtMethod, got {other:?}"),
                }
                assert!(resp_rx.await.expect("response received").is_ok());

                // 4. Disconnect c3 and verify parked reverse-RPC fails cleanly after grace expires.
                router.borrow_mut().clear_client(c3_id);
                let (resp_tx2, resp_rx2) = oneshot::channel();
                let req2 = acp::ExtRequest::new(
                    "x.ai/ask_user_question",
                    serde_json::value::RawValue::from_string("{}".to_string())
                        .unwrap()
                        .into(),
                );
                gw_tx
                    .send(AcpClientMessage::ExtMethod(AcpArgs {
                        request: req2,
                        response_tx: resp_tx2,
                    }))
                    .unwrap();
                assert!(
                    timeout(Duration::from_secs(1), resp_rx2)
                        .await
                        .expect("expired parked RPC must resolve rather than hang")
                        .is_err()
                );
            })
            .await;
    }
}
