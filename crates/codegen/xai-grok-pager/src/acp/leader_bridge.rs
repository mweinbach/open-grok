//! Bridge a leader IPC connection into an `AcpClientChannel`.
//!
//! Adapts the leader's raw JSON string channels into the typed ACP channel
//! interface, reusing `ClientSideConnection` from `agent_client_protocol`
//! for JSON-RPC ser/deser.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io;
use std::rc::Rc;
use std::sync::Arc;
use std::thread;

use anyhow::Result;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader, simplex};
use tokio::sync::{Mutex as TokioMutex, mpsc};
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};
use tokio_util::sync::CancellationToken;

use agent_client_protocol as acp;
use xai_acp_lib::{
    AcpClientChannel, AcpGatewayReceiver, AcpGatewaySender, LineBufferedRead, MAX_LINE_SIZE,
    acp_channels,
};
pub use xai_grok_shell::leader::ConnectionStatus;
use xai_grok_shell::leader::{LeaderConnection, LeaderReconnector, ReconnectPolicy};

const MAX_BUF: usize = 8 * 1024 * 1024;
const JSONRPC_INTERNAL_ERROR: i64 = -32603;

type InFlightRequests = Rc<RefCell<HashMap<String, serde_json::Value>>>;

enum IncomingItem {
    Line(String),
    Flush(tokio::sync::oneshot::Sender<()>),
}

fn synthetic_disconnect_error_json(id: &serde_json::Value) -> String {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": JSONRPC_INTERNAL_ERROR,
            "message": "Leader connection lost; request aborted during reconnect"
        }
    })
    .to_string()
}

fn extract_request_id(line: &str) -> Option<(String, serde_json::Value)> {
    let json: serde_json::Value = serde_json::from_str(line).ok()?;
    json.get("method")?;
    let id = json.get("id").filter(|v| !v.is_null())?;
    let key = serde_json::to_string(id).ok()?;
    Some((key, id.clone()))
}

fn extract_response_id_key(line: &str) -> Option<String> {
    let json: serde_json::Value = serde_json::from_str(line).ok()?;
    if json.get("method").is_some() {
        return None;
    }
    let id = json.get("id").filter(|v| !v.is_null())?;
    serde_json::to_string(id).ok()
}

fn drain_in_flight_with_errors(
    in_flight: &InFlightRequests,
    to_client_tx: &mpsc::UnboundedSender<IncomingItem>,
) {
    let pending: Vec<serde_json::Value> = {
        let mut map = in_flight.borrow_mut();
        map.drain().map(|(_, id)| id).collect()
    };
    for id in pending {
        let _ = to_client_tx.send(IncomingItem::Line(synthetic_disconnect_error_json(&id)));
    }
}

async fn flush_incoming_pump(to_client_tx: &mpsc::UnboundedSender<IncomingItem>) {
    let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
    if to_client_tx.send(IncomingItem::Flush(ack_tx)).is_ok() {
        let _ = tokio::time::timeout(std::time::Duration::from_millis(250), ack_rx).await;
        // Give `LineBufferedRead` and `ClientSideConnection` on the LocalSet a
        // turn to consume any just-written final response before cancellation.
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
    }
}

fn sanitize_ndjson_line(raw: &str, max_line_size: usize) -> Result<Option<&str>, &'static str> {
    let trimmed = raw.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() > max_line_size {
        return Err("ACP line exceeds maximum size");
    }
    if trimmed.contains(['\n', '\r']) {
        return Err("ACP line contains embedded newline");
    }
    Ok(Some(trimmed))
}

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
                                "ACP line exceeds {max_line_size} byte limit ({} bytes read)",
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
                                "ACP line exceeds {max_line_size} byte limit ({} bytes read)",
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

pub struct LeaderBridge {
    pub channel: AcpClientChannel,
    pub cancel: CancellationToken,
    pub thread_handle: thread::JoinHandle<Result<()>>,
}

/// How [`forward_outbound_line`] resolved one outbound line.
#[derive(Debug, PartialEq, Eq)]
enum ForwardOutcome {
    Sent,
    /// The connection the line was composed for died and a new one replaced
    /// it; the line was dropped.
    DroppedStale,
    Cancelled,
}

/// Send one outbound line to the (swappable) leader tx.
///
/// A failed send means the connection is dead; the line is held — blocking
/// the lines queued behind it — until the reader task installs a fresh tx,
/// then dropped. Replaying it would be worse: a stale `session/load`
/// re-delivered on the new connection triggers a second full replay into the
/// same reload window (duplicated transcript); the reconnect re-init
/// re-establishes state explicitly instead.
///
/// Scoping is by FIRST OBSERVED send failure, a best-effort heuristic: a
/// pre-disconnect line whose first send happens after the swap never fails
/// and goes out on the new connection, and lines queued behind a held one
/// are forwarded post-swap regardless of when they were composed.
async fn forward_outbound_line(
    leader_tx: &TokioMutex<mpsc::UnboundedSender<String>>,
    cancel: &CancellationToken,
    mut pending: String,
) -> ForwardOutcome {
    let mut failed_on: Option<mpsc::UnboundedSender<String>> = None;
    loop {
        {
            let tx = leader_tx.lock().await;
            if let Some(ref dead) = failed_on
                && !tx.same_channel(dead)
            {
                return ForwardOutcome::DroppedStale;
            }
            pending = match tx.send(pending) {
                Ok(()) => return ForwardOutcome::Sent,
                Err(mpsc::error::SendError(returned)) => returned,
            };
            if failed_on.is_none() {
                failed_on = Some(tx.clone());
            }
        }
        tracing::debug!("Writer send failed; holding line until the reconnect swap");
        tokio::select! {
            biased;
            _ = cancel.cancelled() => return ForwardOutcome::Cancelled,
            _ = tokio::time::sleep(std::time::Duration::from_millis(100)) => {}
        }
    }
}

/// Bridge a `LeaderConnection` into an `AcpClientChannel`.
///
/// When `reconnector` is `Some`, the bridge automatically attempts to reconnect
/// on leader disconnect using the given `policy`. On reconnection failure (or if
/// `reconnector` is `None`), the cancel token fires so the caller can exit.
pub fn bridge_leader_connection(
    conn: LeaderConnection,
    cancel: CancellationToken,
    reconnector: Option<LeaderReconnector>,
    policy: ReconnectPolicy,
) -> Result<LeaderBridge> {
    let (leader_tx, leader_rx) = conn.into_channels();
    bridge_channels(leader_tx, leader_rx, cancel, reconnector, policy)
}

enum BridgeReconnector {
    Live(LeaderReconnector),
    #[cfg(test)]
    Test {
        rx: mpsc::UnboundedReceiver<(
            mpsc::UnboundedSender<String>,
            mpsc::UnboundedReceiver<String>,
        )>,
        connected_tx: mpsc::UnboundedSender<()>,
    },
}

impl BridgeReconnector {
    async fn reconnect(
        &mut self,
        policy: ReconnectPolicy,
        cancel: &CancellationToken,
    ) -> Result<(
        mpsc::UnboundedSender<String>,
        mpsc::UnboundedReceiver<String>,
    )> {
        match self {
            Self::Live(reconnector) => {
                let (new_tx, new_rx, _disconnect_rx) =
                    reconnector.reconnect(policy, cancel).await?;
                Ok((new_tx, new_rx))
            }
            #[cfg(test)]
            Self::Test { rx, .. } => tokio::select! {
                biased;
                _ = cancel.cancelled() => anyhow::bail!("cancelled"),
                next = rx.recv() => next.ok_or_else(|| anyhow::anyhow!("test reconnector closed")),
            },
        }
    }

    fn notify_connected(&self) {
        match self {
            Self::Live(reconnector) => reconnector.notify_connected(),
            #[cfg(test)]
            Self::Test { connected_tx, .. } => {
                let _ = connected_tx.send(());
            }
        }
    }
}

/// Bridge raw IPC channels into an `AcpClientChannel`.
///
/// Spawns a dedicated thread with a `LocalSet` because `ClientSideConnection`
/// uses `spawn_local` internally. On leader disconnect, reconnects via
/// `reconnector` (if provided) or fires the cancel token.
pub(crate) fn bridge_channels(
    leader_tx: mpsc::UnboundedSender<String>,
    leader_rx: mpsc::UnboundedReceiver<String>,
    cancel: CancellationToken,
    reconnector: Option<LeaderReconnector>,
    policy: ReconnectPolicy,
) -> Result<LeaderBridge> {
    bridge_channels_with_config(
        leader_tx,
        leader_rx,
        cancel,
        reconnector.map(BridgeReconnector::Live),
        policy,
        MAX_BUF,
    )
}

fn bridge_channels_with_config(
    leader_tx: mpsc::UnboundedSender<String>,
    leader_rx: mpsc::UnboundedReceiver<String>,
    cancel: CancellationToken,
    mut reconnector: Option<BridgeReconnector>,
    policy: ReconnectPolicy,
    pipe_buf_size: usize,
) -> Result<LeaderBridge> {
    let (client_channel, agent_channel) = acp_channels();

    let (incoming_read, incoming_write) = simplex(pipe_buf_size);
    let (outgoing_read, outgoing_write) = simplex(pipe_buf_size);

    let bridge_cancel = cancel.clone();
    let thread_handle = thread::Builder::new()
        .name("pager-leader-bridge".into())
        .spawn(move || -> Result<()> {
            let mut builder = tokio::runtime::Builder::new_current_thread();
            let rt = xai_tty_utils::runtime::apply_blocking_pool(builder.enable_all()).build()?;
            let local = tokio::task::LocalSet::new();
            local.block_on(&rt, async move {
                let leader_tx_shared = Arc::new(TokioMutex::new(leader_tx));
                let in_flight: InFlightRequests = Rc::new(RefCell::new(HashMap::new()));
                let conn_epoch: Rc<Cell<u64>> = Rc::new(Cell::new(0));

                // Decouple leader_rx -> incoming_write and outgoing_read -> forward_outbound_line
                // with async channels so neither the reader nor ClientSideConnection can ever
                // mutually block on the finite simplex pipes across a disconnect/reconnect.
                let (to_client_tx, mut to_client_rx) = mpsc::unbounded_channel::<IncomingItem>();
                let (from_client_tx, mut from_client_rx) =
                    mpsc::unbounded_channel::<(String, Option<String>, u64)>();

                // Pump: to_client_rx -> incoming simplex pipe -> ClientSideConnection
                let cancel_in = bridge_cancel.clone();
                let incoming_pump_task = tokio::task::spawn_local(async move {
                    let mut incoming_write = incoming_write;
                    loop {
                        tokio::select! {
                            biased;
                            _ = cancel_in.cancelled() => break,
                            maybe_item = to_client_rx.recv() => {
                                let Some(item) = maybe_item else { break };
                                let json_line = match item {
                                    IncomingItem::Line(line) => line,
                                    IncomingItem::Flush(ack) => {
                                        let _ = incoming_write.flush().await;
                                        let _ = ack.send(());
                                        continue;
                                    }
                                };
                                let valid = match sanitize_ndjson_line(&json_line, MAX_LINE_SIZE) {
                                    Ok(Some(line)) => line,
                                    Ok(None) => continue,
                                    Err(reason) => {
                                        tracing::warn!(reason, len = json_line.len(), "Dropping invalid inbound leader line");
                                        continue;
                                    }
                                };
                                if incoming_write.write_all(valid.as_bytes()).await.is_err()
                                    || incoming_write.write_all(b"\n").await.is_err()
                                {
                                    break;
                                }
                            }
                        }
                    }
                });

                // Reader: leader IPC -> to_client_tx (never blocks on simplex pipes)
                let cancel_r = bridge_cancel.clone();
                let leader_tx_for_reader = leader_tx_shared.clone();
                let in_flight_for_reader = in_flight.clone();
                let conn_epoch_for_reader = conn_epoch.clone();
                let to_client_tx_for_reader = to_client_tx.clone();
                let reader_task = tokio::task::spawn_local(async move {
                    let mut leader_rx = leader_rx;
                    loop {
                        tokio::select! {
                            biased;
                            _ = cancel_r.cancelled() => break,
                            msg = leader_rx.recv() => {
                                match msg {
                                    Some(json_line) => {
                                        if let Some(resp_key) = extract_response_id_key(&json_line) {
                                            in_flight_for_reader.borrow_mut().remove(&resp_key);
                                        }
                                        if to_client_tx_for_reader
                                            .send(IncomingItem::Line(json_line))
                                            .is_err()
                                        {
                                            break;
                                        }
                                    }
                                    None => {
                                        tracing::warn!("Leader connection closed");
                                        // Advance the connection epoch so any stale outbound lines
                                        // still buffered in `from_client_rx` from the dead leader
                                        // are discarded instead of leaked onto the replacement leader.
                                        conn_epoch_for_reader
                                            .set(conn_epoch_for_reader.get().saturating_add(1));
                                        // Synthesize JSON-RPC error responses for all in-flight
                                        // requests on the dead leader so callers never hang across
                                        // disconnect or reconnect.
                                        drain_in_flight_with_errors(
                                            &in_flight_for_reader,
                                            &to_client_tx_for_reader,
                                        );

                                        if let Some(ref mut reconnector) = reconnector {
                                            tracing::info!("Attempting to reconnect to leader...");
                                            match reconnector.reconnect(policy, &cancel_r).await {
                                                Ok((new_tx, new_rx)) => {
                                                    tracing::info!("Reconnected to leader IPC");
                                                    leader_rx = new_rx;
                                                    *leader_tx_for_reader.lock().await = new_tx;
                                                    // Swap first, notify second — see
                                                    // `LeaderReconnector::notify_connected`.
                                                    reconnector.notify_connected();
                                                    continue;
                                                }
                                                Err(e) => {
                                                    tracing::error!(error = %e, "Failed to reconnect to leader");
                                                    flush_incoming_pump(&to_client_tx_for_reader).await;
                                                    cancel_r.cancel();
                                                    break;
                                                }
                                            }
                                        } else {
                                            // Ensure any final response received right before EOF
                                            // reaches `ClientSideConnection` before teardown.
                                            flush_incoming_pump(&to_client_tx_for_reader).await;
                                            cancel_r.cancel();
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                });

                // Outgoing reader: ClientSideConnection -> outgoing simplex pipe -> from_client_tx
                // Always drains `outgoing_read` immediately so `ClientSideConnection` never stalls.
                let cancel_out_read = bridge_cancel.clone();
                let in_flight_for_out_read = in_flight.clone();
                let conn_epoch_for_out_read = conn_epoch.clone();
                let outgoing_reader_task = tokio::task::spawn_local(async move {
                    let mut reader = BufReader::new(outgoing_read);
                    let mut line_bytes = Vec::new();
                    loop {
                        tokio::select! {
                            biased;
                            _ = cancel_out_read.cancelled() => break,
                            result = read_line_capped_tokio(&mut reader, &mut line_bytes, MAX_LINE_SIZE) => {
                                match result {
                                    Ok(0) => break,
                                    Ok(_) => {
                                        let Ok(line_str) = std::str::from_utf8(&line_bytes) else {
                                            tracing::warn!("Non-UTF-8 outbound ACP line from ClientSideConnection");
                                            cancel_out_read.cancel();
                                            break;
                                        };
                                        let pending = match sanitize_ndjson_line(line_str, MAX_LINE_SIZE) {
                                            Ok(Some(line)) => line.to_string(),
                                            Ok(None) => continue,
                                            Err(reason) => {
                                                tracing::warn!(reason, len = line_str.len(), "Invalid outbound ACP line");
                                                cancel_out_read.cancel();
                                                break;
                                            }
                                        };
                                        let req_key = if let Some((key, id)) = extract_request_id(&pending) {
                                            in_flight_for_out_read.borrow_mut().insert(key.clone(), id);
                                            Some(key)
                                        } else {
                                            None
                                        };
                                        let epoch = conn_epoch_for_out_read.get();
                                        if from_client_tx.send((pending, req_key, epoch)).is_err() {
                                            break;
                                        }
                                    }
                                    Err(err) => {
                                        tracing::warn!(%err, "Outbound ACP line read error");
                                        cancel_out_read.cancel();
                                        break;
                                    }
                                }
                            }
                        }
                    }
                });

                // Outgoing sender: from_client_rx -> leader IPC (handles reconnect swap & DroppedStale)
                let cancel_w = bridge_cancel.clone();
                let leader_tx_for_writer = leader_tx_shared;
                let in_flight_for_writer = in_flight;
                let conn_epoch_for_writer = conn_epoch;
                let to_client_tx_for_writer = to_client_tx;
                let writer_task = tokio::task::spawn_local(async move {
                    loop {
                        tokio::select! {
                            biased;
                            _ = cancel_w.cancelled() => break,
                            maybe_item = from_client_rx.recv() => {
                                let Some((pending, req_key, item_epoch)) = maybe_item else { break };
                                let outcome = if item_epoch < conn_epoch_for_writer.get() {
                                    ForwardOutcome::DroppedStale
                                } else {
                                    forward_outbound_line(
                                        &leader_tx_for_writer,
                                        &cancel_w,
                                        pending.clone(),
                                    )
                                    .await
                                };
                                match outcome {
                                    ForwardOutcome::Sent => {}
                                    ForwardOutcome::DroppedStale => {
                                        // Synthesize a JSON-RPC error response if the reader did
                                        // not already fail this request on disconnect, so callers
                                        // awaiting `acp_send` never hang forever.
                                        if let Some(key) = req_key
                                            && let Some(req_id) =
                                                in_flight_for_writer.borrow_mut().remove(&key)
                                        {
                                            let _ = to_client_tx_for_writer.send(
                                                IncomingItem::Line(
                                                    synthetic_disconnect_error_json(&req_id),
                                                ),
                                            );
                                        }
                                        // Unified-log marker: this drop is deliberate
                                        // (replaying a stale `session/load` would
                                        // double-replay the transcript), but it can eat
                                        // one-shot notifications like `session/cancel`, a
                                        // known stuck-cancel failure mode. Record WHAT was
                                        // dropped so the next
                                        // investigation sees it in the unified log.
                                        let method = serde_json::from_str::<serde_json::Value>(&pending)
                                            .ok()
                                            .and_then(|j| {
                                                j.get("method").and_then(|m| m.as_str()).map(str::to_owned)
                                            });
                                        crate::unified_log::warn(
                                            "leader.ipc.outbound_dropped_stale",
                                            None,
                                            Some(serde_json::json!({
                                                "method": method,
                                                "len": pending.len(),
                                            })),
                                        );
                                        tracing::debug!(
                                            "Dropped outbound line composed for a replaced leader connection"
                                        );
                                    }
                                    ForwardOutcome::Cancelled => break,
                                }
                            }
                        }
                    }
                });

                // Wire ClientSideConnection for JSON-RPC ser/deser.
                let gw_tx = AcpGatewaySender::new(agent_channel.tx).with_tracing(true);
                let incoming = LineBufferedRead::spawn_local(incoming_read.compat());
                let (conn, handle_io) = acp::ClientSideConnection::new(
                    gw_tx,
                    outgoing_write.compat_write(),
                    incoming,
                    |fut| { tokio::task::spawn_local(fut); },
                );
                let gw_rx = AcpGatewayReceiver::new(agent_channel.rx, conn).with_tracing(true);
                tokio::task::spawn_local(handle_io);
                tokio::task::spawn_local(gw_rx.run());
                tokio::task::yield_now().await;

                bridge_cancel.cancelled().await;
                reader_task.abort();
                incoming_pump_task.abort();
                outgoing_reader_task.abort();
                writer_task.abort();
                Ok(())
            })
        })?;

    Ok(LeaderBridge {
        channel: client_channel,
        cancel,
        thread_handle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_acp_lib::acp_send;

    #[tokio::test]
    async fn forward_outbound_line_delivers_on_live_channel() {
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let shared = TokioMutex::new(tx);
        let cancel = CancellationToken::new();

        assert_eq!(
            forward_outbound_line(&shared, &cancel, "hello".into()).await,
            ForwardOutcome::Sent
        );
        assert_eq!(rx.recv().await.as_deref(), Some("hello"));
    }

    /// Connection-scoped redelivery semantics: a line whose send failed is
    /// HELD (blocking later lines) until the reader swaps in a fresh tx, then
    /// DROPPED — neither discarded at first failure (silent outbound loss)
    /// nor replayed onto the new connection (a stale `session/load` would
    /// double-replay the transcript). Lines queued behind it flow onto the
    /// new connection.
    #[tokio::test]
    async fn forward_outbound_line_drops_stale_line_after_swap_and_sends_next() {
        let (dead_tx, dead_rx) = mpsc::unbounded_channel::<String>();
        drop(dead_rx);
        let shared = Arc::new(TokioMutex::new(dead_tx));
        let cancel = CancellationToken::new();

        let (new_tx, mut new_rx) = mpsc::unbounded_channel::<String>();
        let swapped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let swapper_shared = shared.clone();
        let swapper_swapped = swapped.clone();
        let swapper = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            // Flag BEFORE the swap: a `DroppedStale` return implies the new
            // tx was observed, which happens-after this store.
            swapper_swapped.store(true, std::sync::atomic::Ordering::SeqCst);
            *swapper_shared.lock().await = new_tx;
        });

        assert_eq!(
            forward_outbound_line(&shared, &cancel, "stale request".into()).await,
            ForwardOutcome::DroppedStale
        );
        assert!(
            swapped.load(std::sync::atomic::Ordering::SeqCst),
            "the line must be HELD until the swap, not dropped on first failure"
        );
        swapper.await.unwrap();

        assert_eq!(
            forward_outbound_line(&shared, &cancel, "fresh request".into()).await,
            ForwardOutcome::Sent
        );
        assert_eq!(
            new_rx.recv().await.as_deref(),
            Some("fresh request"),
            "the first line on the new connection is the post-swap one"
        );
        assert!(
            new_rx.try_recv().is_err(),
            "the stale line must not be re-delivered onto the new connection"
        );
    }

    #[tokio::test]
    async fn forward_outbound_line_cancellation_exits_retry() {
        let (dead_tx, dead_rx) = mpsc::unbounded_channel::<String>();
        drop(dead_rx);
        let shared = TokioMutex::new(dead_tx);
        let cancel = CancellationToken::new();
        cancel.cancel();

        assert_eq!(
            forward_outbound_line(&shared, &cancel, "x".into()).await,
            ForwardOutcome::Cancelled
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn bridge_passes_initialize_round_trip() {
        let cancel = CancellationToken::new();

        let (fake_leader_tx, bridge_leader_rx) = mpsc::unbounded_channel::<String>();
        let (bridge_leader_tx, mut fake_leader_rx) = mpsc::unbounded_channel::<String>();

        let bridge = bridge_channels(
            bridge_leader_tx,
            bridge_leader_rx,
            cancel.clone(),
            None,
            ReconnectPolicy::bounded(),
        )
        .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        let fake_leader = tokio::spawn(async move {
            let msg = fake_leader_rx.recv().await.expect("expected a message");
            let req: serde_json::Value =
                serde_json::from_str(&msg).expect("invalid JSON from bridge");
            let id = req.get("id").expect("missing id").clone();

            let response = serde_json::json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "1",
                    "serverCapabilities": {},
                    "authMethods": []
                }
            });
            fake_leader_tx
                .send(serde_json::to_string(&response).unwrap())
                .unwrap();
        });

        let _resp: acp::InitializeResponse = acp_send(
            acp::InitializeRequest::new(acp::ProtocolVersion::V1).client_capabilities(
                acp::ClientCapabilities::new()
                    .fs(acp::FileSystemCapabilities::new())
                    .terminal(false),
            ),
            &bridge.channel.tx,
        )
        .await
        .expect("initialize should succeed through bridge");

        fake_leader.await.unwrap();
        cancel.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn bridge_cancels_on_leader_disconnect_without_reconnector() {
        let cancel = CancellationToken::new();

        let (leader_inbound_tx, bridge_leader_rx) = mpsc::unbounded_channel::<String>();
        let (bridge_leader_tx, _leader_outbound_rx) = mpsc::unbounded_channel::<String>();

        let bridge = bridge_channels(
            bridge_leader_tx,
            bridge_leader_rx,
            cancel.clone(),
            None,
            ReconnectPolicy::bounded(),
        )
        .unwrap();

        drop(leader_inbound_tx);

        tokio::time::timeout(std::time::Duration::from_secs(5), bridge.cancel.cancelled())
            .await
            .expect("bridge should cancel after leader disconnect");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn writer_does_not_break_pipe_on_send_failure() {
        let cancel = CancellationToken::new();

        let (leader_inbound_tx, bridge_leader_rx) = mpsc::unbounded_channel::<String>();
        let (bridge_leader_tx, leader_outbound_rx) = mpsc::unbounded_channel::<String>();

        let bridge = bridge_channels(
            bridge_leader_tx,
            bridge_leader_rx,
            cancel.clone(),
            None,
            ReconnectPolicy::bounded(),
        )
        .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // Drop the outbound receiver so leader_tx.send() will fail in the writer.
        drop(leader_outbound_rx);

        // Spawn a background task that pushes an outbound ACP request.
        // acp_send blocks for a response that will never arrive (the outbound
        // receiver is dropped), but the writer task should survive the failed
        // send rather than breaking the simplex pipe.
        let tx = bridge.channel.tx.clone();
        tokio::spawn(async move {
            let _ = acp_send(
                acp::InitializeRequest::new(acp::ProtocolVersion::V1).client_capabilities(
                    acp::ClientCapabilities::new()
                        .fs(acp::FileSystemCapabilities::new())
                        .terminal(false),
                ),
                &tx,
            )
            .await;
        });

        // Give the writer time to hit the send failure and sleep/retry.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;

        // The bridge should still be alive — the writer must not have broken
        // the pipe by exiting.
        assert!(
            !cancel.is_cancelled(),
            "writer should survive send failures (reader not disconnected yet)"
        );

        // Now disconnect the leader fully so the reader triggers cancel.
        drop(leader_inbound_tx);
        tokio::time::timeout(std::time::Duration::from_secs(5), bridge.cancel.cancelled())
            .await
            .expect("bridge should eventually cancel after full disconnect");
    }

    #[test]
    fn sanitize_ndjson_line_rejects_embedded_newlines_and_oversized_lines() {
        assert_eq!(
            sanitize_ndjson_line("{\"id\":1}\r\n", 1024),
            Ok(Some("{\"id\":1}"))
        );
        assert_eq!(sanitize_ndjson_line("\n", 1024), Ok(None));
        assert!(sanitize_ndjson_line("{\"id\":1}\n{\"id\":2}", 1024).is_err());
        assert!(sanitize_ndjson_line(&"a".repeat(32), 16).is_err());
    }

    #[tokio::test]
    async fn read_line_capped_tokio_rejects_oversized_line() {
        let oversized = vec![b'z'; 32];
        let mut reader = BufReader::with_capacity(8, std::io::Cursor::new(oversized.as_slice()));
        let mut buf = Vec::new();
        let err = read_line_capped_tokio(&mut reader, &mut buf, 16)
            .await
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    /// Regression (INV-CM-20): in-flight requests on a dead leader AND `DroppedStale`
    /// requests receive synthetic JSON-RPC error responses across reconnect instead
    /// of hanging forever, and post-reconnect RPCs succeed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reconnect_synthesizes_errors_for_in_flight_and_dropped_stale_requests() {
        let cancel = CancellationToken::new();
        let (leader1_in_tx, bridge_leader_rx) = mpsc::unbounded_channel::<String>();
        let (bridge_leader_tx, mut leader1_out_rx) = mpsc::unbounded_channel::<String>();
        let (reconnect_tx, reconnect_rx) = mpsc::unbounded_channel();
        let (connected_tx, mut connected_rx) = mpsc::unbounded_channel();

        let bridge = bridge_channels_with_config(
            bridge_leader_tx,
            bridge_leader_rx,
            cancel.clone(),
            Some(BridgeReconnector::Test {
                rx: reconnect_rx,
                connected_tx,
            }),
            ReconnectPolicy::bounded(),
            MAX_BUF,
        )
        .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // Request 1: sent on leader 1, which never replies before dying.
        let tx1 = bridge.channel.tx.clone();
        let inflight_req = tokio::spawn(async move {
            acp_send(acp::InitializeRequest::new(acp::ProtocolVersion::V1), &tx1).await
        });

        let req1_raw =
            tokio::time::timeout(std::time::Duration::from_secs(2), leader1_out_rx.recv())
                .await
                .expect("leader 1 should receive request 1")
                .expect("request 1");
        assert!(req1_raw.contains("initialize"));

        // Kill leader 1's outbound receiver FIRST so Request 2 hits `DroppedStale`,
        // then kill leader 1's inbound sender to trigger reconnect.
        drop(leader1_out_rx);

        let tx2 = bridge.channel.tx.clone();
        let stale_req = tokio::spawn(async move {
            acp_send(acp::InitializeRequest::new(acp::ProtocolVersion::V1), &tx2).await
        });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // Disconnect leader 1 -> triggers drain + reconnect.
        drop(leader1_in_tx);

        // Provide leader 2 channels via test reconnector and wait for swap notification.
        let (leader2_in_tx, leader2_rx) = mpsc::unbounded_channel::<String>();
        let (leader2_tx, mut leader2_out_rx) = mpsc::unbounded_channel::<String>();
        reconnect_tx.send((leader2_tx, leader2_rx)).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(3), connected_rx.recv())
            .await
            .expect("reconnect must complete")
            .unwrap();

        // Both pre-reconnect requests must resolve with Err promptly (never hang!).
        let res1 = tokio::time::timeout(std::time::Duration::from_secs(3), inflight_req)
            .await
            .expect("in-flight request must not hang across reconnect")
            .unwrap();
        assert!(
            res1.is_err(),
            "in-flight request must fail with synthetic error"
        );

        let res2 = tokio::time::timeout(std::time::Duration::from_secs(3), stale_req)
            .await
            .expect("DroppedStale request must not hang across reconnect")
            .unwrap();
        assert!(
            res2.is_err(),
            "DroppedStale request must fail with synthetic error"
        );

        // Now send a fresh request on leader 2 and verify it succeeds end-to-end.
        let leader2_responder = tokio::spawn(async move {
            let msg = leader2_out_rx
                .recv()
                .await
                .expect("leader 2 receives fresh req");
            let req: serde_json::Value = serde_json::from_str(&msg).unwrap();
            let id = req.get("id").unwrap().clone();
            let resp = serde_json::json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "1",
                    "serverCapabilities": {},
                    "authMethods": []
                }
            });
            leader2_in_tx.send(resp.to_string()).unwrap();
        });

        let fresh_res = tokio::time::timeout(
            std::time::Duration::from_secs(3),
            acp_send(
                acp::InitializeRequest::new(acp::ProtocolVersion::V1),
                &bridge.channel.tx,
            ),
        )
        .await
        .expect("post-reconnect request must complete")
        .expect("post-reconnect initialize should succeed");
        let _ = fresh_res;
        leader2_responder.await.unwrap();
        cancel.cancel();
    }

    /// Regression (INV-CM-20): with a tiny simplex pipe buffer (1 KiB) saturated
    /// with >4 KiB of inbound notifications and concurrent outbound requests during
    /// disconnect/reconnect, the bridge must NEVER enter the 3-way circular deadlock.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn saturated_simplex_pipes_do_not_deadlock_during_disconnect_reconnect() {
        let cancel = CancellationToken::new();
        let (leader1_in_tx, bridge_leader_rx) = mpsc::unbounded_channel::<String>();
        let (bridge_leader_tx, leader1_out_rx) = mpsc::unbounded_channel::<String>();
        let (reconnect_tx, reconnect_rx) = mpsc::unbounded_channel();
        let (connected_tx, mut connected_rx) = mpsc::unbounded_channel();

        // Use a tiny 1 KiB simplex pipe so saturating both pipes is trivial & fast.
        let bridge = bridge_channels_with_config(
            bridge_leader_tx,
            bridge_leader_rx,
            cancel.clone(),
            Some(BridgeReconnector::Test {
                rx: reconnect_rx,
                connected_tx,
            }),
            ReconnectPolicy::bounded(),
            1024,
        )
        .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // Break leader1 outbound and flood >8 KiB of inbound notifications + outbound requests.
        drop(leader1_out_rx);
        let big_note = serde_json::json!({
            "jsonrpc": "2.0",
            "method": "_x.ai/noop",
            "params": { "pad": "x".repeat(512) }
        })
        .to_string();
        for _ in 0..16 {
            leader1_in_tx.send(big_note.clone()).unwrap();
        }
        // Enqueue multiple outbound requests while dead (would previously fill 1 KiB outgoing pipe).
        let mut req_handles = Vec::new();
        for _ in 0..8 {
            let tx = bridge.channel.tx.clone();
            req_handles.push(tokio::spawn(async move {
                acp_send(acp::InitializeRequest::new(acp::ProtocolVersion::V1), &tx).await
            }));
        }
        // Let all 8 requests enter the bridge while leader 1 is dead (before reconnect).
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        // Disconnect leader 1 FIRST so all 8 in-flight requests fail immediately even
        // while reconnect is pending, without deadlocking the saturated 1 KiB pipes.
        drop(leader1_in_tx);

        for handle in req_handles {
            let res = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
                .await
                .expect("bridge must not deadlock on saturated simplex pipes")
                .unwrap();
            assert!(res.is_err());
        }

        // Now provide leader 2, wait for reconnect notification, and verify post-reconnect traffic flows cleanly.
        let (leader2_in_tx, leader2_rx) = mpsc::unbounded_channel::<String>();
        let (leader2_tx, mut leader2_out_rx) = mpsc::unbounded_channel::<String>();
        reconnect_tx.send((leader2_tx, leader2_rx)).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(3), connected_rx.recv())
            .await
            .expect("reconnect must complete after saturated pipe disconnect")
            .unwrap();

        // Verify post-reconnect traffic flows cleanly.
        let responder = tokio::spawn(async move {
            let msg = leader2_out_rx.recv().await.unwrap();
            let req: serde_json::Value = serde_json::from_str(&msg).unwrap();
            let resp = serde_json::json!({
                "jsonrpc": "2.0",
                "id": req.get("id").unwrap(),
                "result": {
                    "protocolVersion": "1",
                    "serverCapabilities": {},
                    "authMethods": []
                }
            });
            leader2_in_tx.send(resp.to_string()).unwrap();
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            acp_send(
                acp::InitializeRequest::new(acp::ProtocolVersion::V1),
                &bridge.channel.tx,
            ),
        )
        .await
        .expect("post-reconnect RPC must not deadlock")
        .expect("post-reconnect RPC succeeds");
        responder.await.unwrap();
        cancel.cancel();
    }
}
