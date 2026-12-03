#![cfg_attr(rustfmt, rustfmt::skip)]
//! Async effect execution.
//!
//! This module takes [`Effect`] values produced by [`super::dispatch`] and
//! spawns them as async tasks on a [`JoinSet`].  When tasks complete,
//! the event loop converts their output into [`TaskResult`] and feeds it
//! back through dispatch.
mod antigravity;
mod helpers;
mod rewind_order;
use super::actions;
use super::session_title_resolve::worktree_resume_failure_message;
#[allow(unused_imports)]
use super::{agent, dispatch};
pub use helpers::ConversationsPartial;
pub(crate) use helpers::timed_out_while;
#[cfg(feature = "local-workspace")]
pub(crate) use helpers::reject_non_fs_only_advertised_tools;
pub(super) use helpers::{
    parse_session_load_running_prompt_id, parse_session_scheduler_background_loops,
};
pub(crate) use helpers::{
    EffectMeta, RestoreProgressMsg, SessionFlags, is_disk_full_error,
    persist_permission_mode_and_notify, persist_setting, sanitize_user_error,
};
use helpers::*;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use agent_client_protocol as acp;
use tokio::task::JoinSet;
use xai_acp_lib::{AcpAgentTx, acp_send};
use xai_grok_telemetry::startup::{self, StartupPhase};
use actions::{
    ClipboardPasteTarget, Effect, ProbedAttachment, SubagentKillOutcome,
    SwitchModelError, TaskResult, WorkspaceMemberUpsertFailure,
};
#[cfg(test)]
use actions::PermissionModePersist;
#[cfg(test)]
use agent::AgentId;
use crate::unified_log as ulog;
use xai_grok_shell::kimi_models::KimiApiEndpoint;
use xai_grok_shell::sampling::error::http_status_from_error;
use xai_grok_shell::session::{ExtMethodResult, SessionInfoResponse};

pub(crate) async fn set_startup_session_mode(
    tx: &xai_acp_lib::AcpAgentTx,
    session_id: &acp::SessionId,
    mode: &xai_grok_tools::types::SessionMode,
) -> Result<(), helpers::SessionRpcError> {
    let request = acp::SetSessionModeRequest::new(
        session_id.clone(),
        acp::SessionModeId::new(mode.as_id()),
    );
    helpers::acp_send_bounded(request, tx, "Setting startup session mode").await?;
    Ok(())
}

fn session_list_next_cursor(payload: &serde_json::Value) -> Result<Option<&str>, &'static str> {
    match payload.get("nextCursor") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(cursor)) if !cursor.is_empty() => Ok(Some(cursor)),
        _ => Err("Invalid session list cursor"),
    }
}

fn apply_permission_mode_override(
    meta: &mut Option<acp::Meta>,
    permission_mode_override: Option<actions::PermissionModeKind>,
) {
    let Some(mode) = permission_mode_override else {
        return;
    };
    let meta = meta.get_or_insert_with(acp::Meta::new);
    meta.insert("yoloMode".into(), serde_json::Value::Bool(mode.is_always_approve()));
    meta.insert("autoMode".into(), serde_json::Value::Bool(mode.is_auto()));
}

fn active_session_registration_warning(
    result: std::io::Result<Option<PathBuf>>,
) -> Option<String> {
    match result {
        Ok(Some(backup)) => Some(format!(
            "Active session registry was corrupted; readable sessions were recovered. Backup: {}",
            backup.display()
        )),
        Ok(None) => None,
        Err(error) => {
            tracing::warn!(?error, "Failed to register active session");
            Some(format!("Couldn't register active session: {error}"))
        }
    }
}

/// Kimi endpoint, credential, and live-catalog mutations share one critical
/// section. Latest-request tokens are tracked independently so an unrelated
/// credential write cannot supersede an endpoint selection (or vice versa).
static KIMI_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static KIMI_MUTATION_QUEUE: LazyLock<KimiMutationQueue> =
    LazyLock::new(KimiMutationQueue::new);
static PERPLEXITY_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static PERPLEXITY_MUTATION_QUEUE: LazyLock<KimiMutationQueue> =
    LazyLock::new(KimiMutationQueue::new);
static NEXT_KIMI_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_KIMI_ENDPOINT_SELECTION: AtomicU64 = AtomicU64::new(0);
static LATEST_KIMI_ACTIVE_APPLY: AtomicU64 = AtomicU64::new(0);
static LATEST_KIMI_PLATFORM_KEY: AtomicU64 = AtomicU64::new(0);
static LATEST_KIMI_CODE_KEY: AtomicU64 = AtomicU64::new(0);
/// Fireworks AI credential mutations share one serialized critical section,
/// independent from the Kimi selector/key transactions.
static FIREWORKS_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static FIREWORKS_MUTATION_QUEUE: LazyLock<KimiMutationQueue> =
    LazyLock::new(KimiMutationQueue::new);
static NEXT_FIREWORKS_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_FIREWORKS_KEY: AtomicU64 = AtomicU64::new(0);
static DEEPSEEK_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static DEEPSEEK_MUTATION_QUEUE: LazyLock<KimiMutationQueue> =
    LazyLock::new(KimiMutationQueue::new);
static NEXT_DEEPSEEK_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_DEEPSEEK_KEY: AtomicU64 = AtomicU64::new(0);
static META_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static META_MUTATION_QUEUE: LazyLock<KimiMutationQueue> = LazyLock::new(KimiMutationQueue::new);
static NEXT_META_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_META_KEY: AtomicU64 = AtomicU64::new(0);
static OPENCODE_GO_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static OPENCODE_GO_MUTATION_QUEUE: LazyLock<KimiMutationQueue> =
    LazyLock::new(KimiMutationQueue::new);
static NEXT_OPENCODE_GO_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_OPENCODE_GO_MUTATION: AtomicU64 = AtomicU64::new(0);
static OPENROUTER_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static OPENROUTER_MUTATION_QUEUE: LazyLock<KimiMutationQueue> =
    LazyLock::new(KimiMutationQueue::new);
static NEXT_OPENROUTER_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_OPENROUTER_MUTATION: AtomicU64 = AtomicU64::new(0);
static WAFER_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static WAFER_MUTATION_QUEUE: LazyLock<KimiMutationQueue> = LazyLock::new(KimiMutationQueue::new);
static NEXT_WAFER_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_WAFER_MUTATION: AtomicU64 = AtomicU64::new(0);
static ZAI_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static ZAI_MUTATION_QUEUE: LazyLock<KimiMutationQueue> = LazyLock::new(KimiMutationQueue::new);
static NEXT_ZAI_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_ZAI_MUTATION: AtomicU64 = AtomicU64::new(0);
static RUNINFRA_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static RUNINFRA_MUTATION_QUEUE: LazyLock<KimiMutationQueue> = LazyLock::new(KimiMutationQueue::new);
static NEXT_RUNINFRA_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_RUNINFRA_MUTATION: AtomicU64 = AtomicU64::new(0);
static GEMINI_MUTATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static GEMINI_MUTATION_QUEUE: LazyLock<KimiMutationQueue> = LazyLock::new(KimiMutationQueue::new);
static NEXT_GEMINI_TRANSPORT_TOKEN: AtomicU64 = AtomicU64::new(0);
static LATEST_GEMINI_MUTATION: AtomicU64 = AtomicU64::new(0);

/// Admission queue for Kimi mutations.
///
/// `tokio::sync::Mutex` is not FIFO when tasks reach it in a different order
/// than their effects were dispatched. Each effect therefore receives a
/// start gate synchronously, before its task is spawned. Completion is RAII:
/// aborting or unwinding a task marks its entry complete, but only the
/// contiguous queue head advances, so cancelling a middle waiter cannot let a
/// later mutation bypass an earlier one.
struct KimiMutationQueue {
    inner: Arc<KimiMutationQueueInner>,
}

struct KimiMutationQueueInner {
    state: Mutex<KimiMutationQueueState>,
}

#[derive(Default)]
struct KimiMutationQueueState {
    next_ticket: u64,
    pending: VecDeque<KimiMutationQueueEntry>,
}

struct KimiMutationQueueEntry {
    ticket: u64,
    completed: bool,
    start: Option<tokio::sync::oneshot::Sender<()>>,
}

struct KimiMutationTicket {
    queue: Arc<KimiMutationQueueInner>,
    ticket: u64,
    start: Option<tokio::sync::oneshot::Receiver<()>>,
}

impl KimiMutationQueue {
    fn new() -> Self {
        Self {
            inner: Arc::new(KimiMutationQueueInner {
                state: Mutex::new(KimiMutationQueueState::default()),
            }),
        }
    }

    fn enqueue(&self) -> KimiMutationTicket {
        let (start_tx, start_rx) = tokio::sync::oneshot::channel();
        let (ticket, start_now) = {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.next_ticket = state
                .next_ticket
                .checked_add(1)
                .expect("Kimi mutation ticket overflow");
            let ticket = state.next_ticket;
            state.pending.push_back(KimiMutationQueueEntry {
                ticket,
                completed: false,
                start: Some(start_tx),
            });
            let start_now = if state.pending.len() == 1 {
                state.pending.front_mut().and_then(|entry| entry.start.take())
            } else {
                None
            };
            (ticket, start_now)
        };
        if let Some(start) = start_now {
            let _ = start.send(());
        }
        KimiMutationTicket {
            queue: Arc::clone(&self.inner),
            ticket,
            start: Some(start_rx),
        }
    }
}

impl KimiMutationTicket {
    async fn wait_turn(&mut self) {
        if let Some(start) = self.start.take() {
            let _ = start.await;
        }
    }
}

impl Drop for KimiMutationTicket {
    fn drop(&mut self) {
        let start_next = {
            let mut state = self
                .queue
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let Some(entry) = state
                .pending
                .iter_mut()
                .find(|entry| entry.ticket == self.ticket)
            else {
                return;
            };
            entry.completed = true;
            while state.pending.front().is_some_and(|entry| entry.completed) {
                state.pending.pop_front();
            }
            state
                .pending
                .front_mut()
                .and_then(|entry| entry.start.take())
        };
        if let Some(start) = start_next {
            let _ = start.send(());
        }
    }
}

/// Admit title RPCs synchronously in dispatch order, independently per session.
/// Weak entries prevent closed sessions from accumulating process-wide state.
fn title_mutation_ticket(session_id: &acp::SessionId) -> KimiMutationTicket {
    static QUEUES: LazyLock<Mutex<std::collections::HashMap<String, std::sync::Weak<KimiMutationQueueInner>>>> =
        LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));
    let mut queues = QUEUES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    queues.retain(|_, queue| queue.strong_count() > 0);
    let key = session_id.0.to_string();
    let inner = queues.get(&key).and_then(std::sync::Weak::upgrade).unwrap_or_else(|| {
        let queue = KimiMutationQueue::new();
        queues.insert(key, Arc::downgrade(&queue.inner));
        queue.inner
    });
    KimiMutationQueue { inner }.enqueue()
}

static SETTING_PERSIST_LATEST_GEN: LazyLock<Mutex<std::collections::HashMap<&'static str, u64>>> =
    LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));
static NEXT_SETTING_PERSIST_GEN: AtomicU64 = AtomicU64::new(1);

/// Mint and record a monotonic persist generation for `key` so stale failures
/// can be rejected without exposing the internal mutation ticket type.
pub(crate) fn next_setting_persist_generation(key: &'static str) -> u64 {
    let generation = NEXT_SETTING_PERSIST_GEN.fetch_add(1, Ordering::Relaxed);
    {
        let mut latest = SETTING_PERSIST_LATEST_GEN
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        latest.insert(key, generation);
    }
    generation
}

/// Admit `Effect::PersistSetting` tasks synchronously in dispatch order,
/// serialized independently per setting key, and mint a monotonic per-key
/// generation token so stale failures never roll back newer writes.
fn persist_setting_ticket(key: &'static str) -> (KimiMutationTicket, u64) {
    static QUEUES: LazyLock<
        Mutex<std::collections::HashMap<&'static str, std::sync::Weak<KimiMutationQueueInner>>>,
    > = LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));
    let mut queues = QUEUES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    queues.retain(|_, queue| queue.strong_count() > 0);
    let inner = queues
        .get(key)
        .and_then(std::sync::Weak::upgrade)
        .unwrap_or_else(|| {
            let queue = KimiMutationQueue::new();
            queues.insert(key, Arc::downgrade(&queue.inner));
            queue.inner
        });
    let generation = next_setting_persist_generation(key);
    (KimiMutationQueue { inner }.enqueue(), generation)
}

/// Whether `generation` is still the latest persist generation dispatched for `key`.
pub(crate) fn is_latest_setting_persist_generation(key: &'static str, generation: u64) -> bool {
    let latest = SETTING_PERSIST_LATEST_GEN
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    latest.get(key).copied() == Some(generation)
}

static MODEL_SWITCH_LATEST_GEN: LazyLock<Mutex<std::collections::HashMap<String, u64>>> =
    LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));
static NEXT_MODEL_SWITCH_GEN: AtomicU64 = AtomicU64::new(1);

/// Mint and record a monotonic model-switch generation for `session_id` so
/// stale completions cannot clear `model_switch_pending`, overwrite newer
/// models, or prematurely drain held prompts.
pub(crate) fn next_model_switch_generation(session_id: &acp::SessionId) -> u64 {
    let generation = NEXT_MODEL_SWITCH_GEN.fetch_add(1, Ordering::Relaxed);
    {
        let mut latest = MODEL_SWITCH_LATEST_GEN
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        latest.insert(session_id.0.to_string(), generation);
    }
    generation
}

/// Whether `request_id` is still the latest model-switch generation for `session_id`.
pub(crate) fn is_latest_model_switch_generation(
    session_id: &acp::SessionId,
    request_id: u64,
) -> bool {
    let latest = MODEL_SWITCH_LATEST_GEN
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    latest.get(session_id.0.as_ref()).copied() == Some(request_id)
}

/// Admit `Effect::SwitchModel` RPCs synchronously in FIFO order per session and
/// mint a monotonic generation token.
fn model_switch_ticket(session_id: &acp::SessionId) -> (KimiMutationTicket, u64) {
    static QUEUES: LazyLock<
        Mutex<std::collections::HashMap<String, std::sync::Weak<KimiMutationQueueInner>>>,
    > = LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));
    let mut queues = QUEUES.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    queues.retain(|_, queue| queue.strong_count() > 0);
    let key = session_id.0.to_string();
    let inner = queues
        .get(&key)
        .and_then(std::sync::Weak::upgrade)
        .unwrap_or_else(|| {
            let queue = KimiMutationQueue::new();
            queues.insert(key, Arc::downgrade(&queue.inner));
            queue.inner
        });
    let request_id = next_model_switch_generation(session_id);
    (KimiMutationQueue { inner }.enqueue(), request_id)
}

fn latest_kimi_key_transport_token(endpoint: KimiApiEndpoint) -> &'static AtomicU64 {
    match endpoint {
        KimiApiEndpoint::Platform => &LATEST_KIMI_PLATFORM_KEY,
        KimiApiEndpoint::Code => &LATEST_KIMI_CODE_KEY,
    }
}

fn next_kimi_transport_token() -> u64 {
    NEXT_KIMI_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

fn publish_kimi_transport_token(latest: &AtomicU64, token: u64) {
    latest.fetch_max(token, Ordering::SeqCst);
}

fn is_latest_kimi_transport_token(latest: &AtomicU64, token: u64) -> bool {
    latest.load(Ordering::SeqCst) == token
}

fn is_current_kimi_endpoint_apply(transport_token: u64) -> bool {
    is_latest_kimi_transport_token(&LATEST_KIMI_ENDPOINT_SELECTION, transport_token)
        && is_latest_kimi_transport_token(&LATEST_KIMI_ACTIVE_APPLY, transport_token)
}

const fn kimi_key_apply_owned_at_lock(
    active: bool,
    key_token_is_current: bool,
    active_token_is_current: bool,
) -> bool {
    !active || (key_token_is_current && active_token_is_current)
}

fn is_current_kimi_key_apply(endpoint: KimiApiEndpoint, transport_token: u64) -> bool {
    kimi_key_apply_owned_at_lock(
        true,
        is_latest_kimi_transport_token(
            latest_kimi_key_transport_token(endpoint),
            transport_token,
        ),
        is_latest_kimi_transport_token(&LATEST_KIMI_ACTIVE_APPLY, transport_token),
    )
}

/// Read the exact user-layer value that [`set_kimi_api_endpoint`] updates.
///
/// The pager's `previous` snapshot can lag a serialized mutation whose stale
/// completion was intentionally ignored. Reading under `KIMI_MUTATION_LOCK`
/// makes rollback relative to durable state immediately before this operation.
/// Invalid or absent values have the same Platform fallback as `ModelsConfig`.
fn persisted_kimi_endpoint(fallback: KimiApiEndpoint) -> KimiApiEndpoint {
    let root = match xai_grok_shell::config::load_from_disk() {
        Ok(root) => root,
        Err(error) => {
            tracing::warn!(
                error = %error,
                "failed to read persisted Kimi endpoint before mutation"
            );
            return fallback;
        }
    };
    root.get("models")
        .and_then(|models| models.get("kimi_endpoint"))
        .and_then(toml::Value::as_str)
        .and_then(KimiApiEndpoint::from_canonical)
        .unwrap_or_default()
}

async fn fetch_xai_usage(tx: &AcpAgentTx) -> Result<actions::XaiUsageSnapshot, String> {
    use xai_grok_shell::extensions::billing::BillingConfigResponse;

    let req = acp::ExtRequest::new(
        "x.ai/billing",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize billing params")
            .into(),
    );
    let response = acp_send(req, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let wrapper: serde_json::Value = serde_json::from_str(response.0.get()).unwrap_or_default();
    let result = wrapper.get("result").unwrap_or(&wrapper);
    let billing = serde_json::from_value::<BillingConfigResponse>(result.clone())
        .map_err(|error| format!("Parse error: {error}"))?;
    let subscription_tier = billing.subscription_tier;
    let balance = billing.config.map(credit_balance_from_config);
    let autotopup = if has_prepaid_credits(balance.as_ref()) {
        fetch_auto_topup_info(tx).await
    } else {
        crate::views::credit_bar::AutoTopupFetch::Cleared
    };
    Ok(actions::XaiUsageSnapshot {
        balance,
        subscription_tier,
        autotopup,
    })
}

fn is_codex_session_auth_required(error: &acp::Error) -> bool {
    error
        .data
        .as_ref()
        .and_then(|data| data.get("kind"))
        .and_then(serde_json::Value::as_str)
        == Some(xai_grok_shell::codex_auth::CODEX_AUTH_REQUIRED_ERROR_KIND)
}

/// Ask the in-process shell to rebuild and broadcast its Codex model catalog
/// after OAuth succeeds. The request is deliberately completed before the
/// login task result is delivered so startup can select Sol against the live
/// catalog rather than racing a later notification.
async fn refresh_codex_models(tx: &AcpAgentTx) -> Result<acp::SessionModelState, String> {
    let request = acp::ExtRequest::new(
        "open-grok/codex/models/refresh",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize Codex model refresh params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("Codex model refresh returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    if let Some(warning) = result.get("warning").and_then(serde_json::Value::as_str) {
        tracing::warn!(%warning, "Codex login is using cached/embedded model catalog");
    }
    let models = result
        .get("models")
        .cloned()
        .ok_or_else(|| "Codex model refresh did not return a model catalog".to_string())?;
    serde_json::from_value(models)
        .map_err(|error| format!("Codex model refresh returned an invalid catalog: {error}"))
}

/// Clear account-scoped Codex catalog entries after logout while leaving the
/// embedded fallback and all xAI models untouched.
async fn clear_codex_models(tx: &AcpAgentTx) -> Result<(), String> {
    let request = acp::ExtRequest::new(
        "open-grok/codex/models/clear",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize Codex model clear params")
            .into(),
    );
    acp_send(request, tx)
        .await
        .map(|_| ())
        .map_err(|error| sanitize_user_error(&format!("{error}")))
}

/// Ask the shell to live-apply a Kimi service profile and rebuild its isolated
/// model partition. Credential material never crosses ACP.
struct KimiEndpointApply {
    effective_endpoint: KimiApiEndpoint,
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
}

async fn apply_kimi_endpoint(
    tx: &AcpAgentTx,
    endpoint: xai_grok_shell::kimi_models::KimiApiEndpoint,
) -> Result<KimiEndpointApply, String> {
    let request = acp::ExtRequest::new(
        "open-grok/kimi/endpoint/apply",
        serde_json::value::to_raw_value(&serde_json::json!({
            "endpoint": endpoint.as_canonical(),
        }))
            .expect("serialize Kimi endpoint params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("Kimi endpoint update returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let effective_endpoint = match result.get("effective_endpoint") {
        None => endpoint,
        Some(value) => {
            let canonical = value.as_str().ok_or_else(|| {
                "Kimi endpoint update returned a non-string effective endpoint".to_string()
            })?;
            KimiApiEndpoint::from_canonical(canonical)
                .filter(|parsed| parsed.as_canonical() == canonical)
                .ok_or_else(|| {
                    format!(
                        "Kimi endpoint update returned an invalid effective endpoint: {canonical}"
                    )
                })?
        }
    };
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("Kimi endpoint update returned an invalid catalog: {error}"))?;
    Ok(KimiEndpointApply {
        effective_endpoint,
        warning,
        models,
    })
}

fn next_fireworks_transport_token() -> u64 {
    NEXT_FIREWORKS_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

fn next_deepseek_transport_token() -> u64 {
    NEXT_DEEPSEEK_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

fn next_meta_transport_token() -> u64 {
    NEXT_META_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

/// Ask the shell to live-apply the Fireworks AI credential change and rebuild
/// its isolated model partition. Credential material never crosses ACP.
struct FireworksModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
}

async fn apply_fireworks_models(tx: &AcpAgentTx) -> Result<FireworksModelsApply, String> {
    let request = acp::ExtRequest::new(
        "open-grok/fireworks/models/apply",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize Fireworks models apply params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("Fireworks models apply returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("Fireworks models apply returned an invalid catalog: {error}"))?;
    Ok(FireworksModelsApply { warning, models })
}

struct DeepSeekModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
}

struct MetaModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
}

async fn apply_meta_models(tx: &AcpAgentTx) -> Result<MetaModelsApply, String> {
    let request = acp::ExtRequest::new(
        "open-grok/meta/models/apply",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize Meta models apply params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("Meta models apply returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("Meta models apply returned an invalid catalog: {error}"))?;
    Ok(MetaModelsApply { warning, models })
}

async fn apply_deepseek_models(tx: &AcpAgentTx) -> Result<DeepSeekModelsApply, String> {
    let request = acp::ExtRequest::new(
        "open-grok/deepseek/models/apply",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize DeepSeek models apply params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("DeepSeek models apply returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("DeepSeek models apply returned an invalid catalog: {error}"))?;
    Ok(DeepSeekModelsApply { warning, models })
}

struct OpenCodeGoModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
    catalog: Vec<xai_grok_shell::opencode_go_models::OpenCodeGoModelDescriptor>,
    enabled_models: Vec<String>,
}

async fn apply_opencode_go_models(
    tx: &AcpAgentTx,
    method: &'static str,
    enabled_models: Option<&[String]>,
) -> Result<OpenCodeGoModelsApply, String> {
    let params = enabled_models
        .map(|models| serde_json::json!({ "enabled_models": models }))
        .unwrap_or_else(|| serde_json::json!({}));
    let request = acp::ExtRequest::new(
        method,
        serde_json::value::to_raw_value(&params)
            .expect("serialize OpenCode Go models params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("OpenCode Go models update returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("OpenCode Go update returned an invalid catalog: {error}"))?;
    let catalog = result
        .get("catalog")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| format!("OpenCode Go update returned invalid model metadata: {error}"))?
        .unwrap_or_default();
    let enabled_models = result
        .get("enabled_models")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| format!("OpenCode Go update returned invalid enabled models: {error}"))?
        .unwrap_or_default();
    Ok(OpenCodeGoModelsApply {
        warning,
        models,
        catalog,
        enabled_models,
    })
}

fn next_opencode_go_transport_token() -> u64 {
    NEXT_OPENCODE_GO_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

struct OpenRouterModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
    catalog: Vec<xai_grok_shell::openrouter_models::OpenRouterModelDescriptor>,
    enabled_models: Vec<String>,
}

async fn apply_openrouter_models(
    tx: &AcpAgentTx,
    method: &'static str,
    enabled_models: Option<&[String]>,
) -> Result<OpenRouterModelsApply, String> {
    let params = enabled_models
        .map(|models| serde_json::json!({ "enabled_models": models }))
        .unwrap_or_else(|| serde_json::json!({}));
    let request = acp::ExtRequest::new(
        method,
        serde_json::value::to_raw_value(&params)
            .expect("serialize OpenRouter models params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("OpenRouter models update returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("OpenRouter update returned an invalid catalog: {error}"))?;
    let catalog = result
        .get("catalog")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| format!("OpenRouter update returned invalid model metadata: {error}"))?
        .unwrap_or_default();
    let enabled_models = result
        .get("enabled_models")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| format!("OpenRouter update returned invalid enabled models: {error}"))?
        .unwrap_or_default();
    Ok(OpenRouterModelsApply {
        warning,
        models,
        catalog,
        enabled_models,
    })
}

fn next_openrouter_transport_token() -> u64 {
    NEXT_OPENROUTER_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

fn next_wafer_transport_token() -> u64 {
    NEXT_WAFER_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

struct WaferModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
}

async fn apply_wafer_models(tx: &AcpAgentTx) -> Result<WaferModelsApply, String> {
    let request = acp::ExtRequest::new(
        "open-grok/wafer/models/apply",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize Wafer models apply params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("Wafer models apply returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("Wafer models apply returned an invalid catalog: {error}"))?;
    Ok(WaferModelsApply { warning, models })
}

fn next_zai_transport_token() -> u64 {
    NEXT_ZAI_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

struct ZaiModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
}

struct CustomModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
    custom_models: Vec<crate::settings::CustomModelRecord>,
}

async fn apply_custom_models(
    tx: &AcpAgentTx,
    method: &'static str,
    params: serde_json::Value,
) -> Result<CustomModelsApply, String> {
    let request = acp::ExtRequest::new(
        method,
        serde_json::value::to_raw_value(&params)
            .expect("serialize custom models params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("custom models update returned invalid JSON: {error}"))?;
    if let Some(error) = envelope.get("error").filter(|value| !value.is_null()) {
        return Err(sanitize_user_error(
            error
                .get("message")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("custom models update failed"),
        ));
    }
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("custom models update returned an invalid catalog: {error}"))?;
    let custom_models = result
        .get("custom_models")
        .cloned()
        .or_else(|| result.get("models").cloned().filter(|_| models.is_none()))
        .map(serde_json::from_value::<Vec<crate::settings::CustomModelRecord>>)
        .transpose()
        .map_err(|error| format!("custom models update returned invalid records: {error}"))?
        .unwrap_or_default();
    Ok(CustomModelsApply {
        warning,
        models,
        custom_models,
    })
}

fn custom_models_list_params_models(
    result: &serde_json::Value,
) -> Result<Vec<crate::settings::CustomModelRecord>, String> {
    result
        .get("models")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| format!("custom models list returned invalid records: {error}"))
        .map(|models| models.unwrap_or_default())
}

/// Ask the shell to enumerate models at a user-supplied address.
///
/// Kept next to `apply_custom_models` so the RPC envelope handling - including
/// the same `sanitize_user_error` pass - stays in one place. The error string
/// is meant for the wizard's inline notice, so it must never contain the key.
async fn discover_custom_models(
    tx: &AcpAgentTx,
    params: serde_json::Value,
) -> Result<crate::views::custom_provider_modal::DiscoverResponse, String> {
    let request = acp::ExtRequest::new(
        "open-grok/custom-providers/discover",
        serde_json::value::to_raw_value(&params)
            .expect("serialize custom provider discover params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("model discovery returned invalid JSON: {error}"))?;
    if let Some(error) = envelope.get("error").filter(|value| !value.is_null()) {
        return Err(sanitize_user_error(
            error
                .get("message")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("model discovery failed"),
        ));
    }
    let result = envelope.get("result").unwrap_or(&envelope);
    serde_json::from_value::<crate::views::custom_provider_modal::DiscoverResponse>(
        result.clone(),
    )
    .map_err(|error| format!("model discovery returned an unexpected shape: {error}"))
}

async fn list_custom_models(tx: &AcpAgentTx) -> Result<CustomModelsApply, String> {
    let request = acp::ExtRequest::new(
        "open-grok/custom-models/list",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize custom models list params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("custom models list returned invalid JSON: {error}"))?;
    if let Some(error) = envelope.get("error").filter(|value| !value.is_null()) {
        return Err(sanitize_user_error(
            error
                .get("message")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("custom models list failed"),
        ));
    }
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    Ok(CustomModelsApply {
        warning,
        models: None,
        custom_models: custom_models_list_params_models(result)?,
    })
}

fn next_runinfra_transport_token() -> u64 {
    NEXT_RUNINFRA_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

fn next_gemini_transport_token() -> u64 {
    NEXT_GEMINI_TRANSPORT_TOKEN
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

struct RuninfraModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
}

async fn apply_runinfra_models(tx: &AcpAgentTx) -> Result<RuninfraModelsApply, String> {
    let request = acp::ExtRequest::new(
        "open-grok/runinfra/models/apply",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize RunInfra models apply params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("RunInfra models apply returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("RunInfra models apply returned an invalid catalog: {error}"))?;
    Ok(RuninfraModelsApply { warning, models })
}

struct GeminiModelsApply {
    warning: Option<String>,
    models: Option<acp::SessionModelState>,
}

async fn apply_gemini_models(tx: &AcpAgentTx) -> Result<GeminiModelsApply, String> {
    let request = acp::ExtRequest::new(
        "open-grok/gemini/models/apply",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize Gemini models apply params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("Gemini models apply returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("Gemini models apply returned an invalid catalog: {error}"))?;
    Ok(GeminiModelsApply { warning, models })
}

async fn apply_zai_models(tx: &AcpAgentTx) -> Result<ZaiModelsApply, String> {
    let request = acp::ExtRequest::new(
        "open-grok/zai/models/apply",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize Z AI models apply params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|error| format!("Z AI models apply returned invalid JSON: {error}"))?;
    let result = envelope.get("result").unwrap_or(&envelope);
    let warning = result
        .get("warning")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_user_error);
    let models = result
        .get("models")
        .cloned()
        .map(serde_json::from_value::<acp::SessionModelState>)
        .transpose()
        .map_err(|error| format!("Z AI models apply returned an invalid catalog: {error}"))?;
    Ok(ZaiModelsApply { warning, models })
}

fn persisted_perplexity_web_search_enabled(fallback: bool) -> bool {
    xai_grok_shell::config::load_from_disk()
        .ok()
        .as_ref()
        .and_then(|root| root.get("toolset"))
        .and_then(|toolset| toolset.get("perplexity_web_search"))
        .and_then(|perplexity| perplexity.get("enabled"))
        .and_then(toml::Value::as_bool)
        .unwrap_or(fallback)
}

async fn apply_perplexity_web_search(tx: &AcpAgentTx) -> Result<(), String> {
    let request = acp::ExtRequest::new(
        "open-grok/toolset/perplexity-web-search/reload",
        serde_json::value::to_raw_value(&serde_json::json!({}))
            .expect("serialize Perplexity web search reload params")
            .into(),
    );
    let response = acp_send(request, tx)
        .await
        .map_err(|error| sanitize_user_error(&format!("{error}")))?;
    let envelope: serde_json::Value = serde_json::from_str(response.0.get())
        .map_err(|_| "web search reload returned invalid JSON".to_string())?;
    if let Some(error) = envelope.get("error").filter(|value| !value.is_null()) {
        return Err(sanitize_user_error(
            error.as_str().unwrap_or("web search reload failed"),
        ));
    }
    if envelope.get("result").is_none() {
        return Err("web search reload returned no result".to_string());
    }
    Ok(())
}

pub(crate) fn execute(
    effect: Effect,
    tasks: &mut JoinSet<TaskResult>,
    acp_tx: &AcpAgentTx,
    cwd: &Path,
    session_flags: &SessionFlags,
    progress_tx: &tokio::sync::mpsc::UnboundedSender<RestoreProgressMsg>,
) -> (bool, EffectMeta) {
    let mut meta = EffectMeta::default();
    let effect_is_send_now = matches!(effect, Effect::SendPromptNow { .. });
    match effect {
        Effect::UpdateFireworksApiKey { generation, key } => {
            let transport_token = next_fireworks_transport_token();
            publish_kimi_transport_token(&LATEST_FIREWORKS_KEY, transport_token);
            let mut mutation_ticket = FIREWORKS_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = FIREWORKS_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_FIREWORKS_KEY, transport_token) {
                    return TaskResult::FireworksApiKeyUpdated {
                        configured,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Fireworks,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Fireworks,
                    ),
                };
                if let Err(error) = storage_result {
                    return TaskResult::FireworksApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_FIREWORKS_KEY,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                    };
                }
                // Credential persistence has begun; finish the live apply even
                // if a newer token was published meanwhile. Its queued
                // transaction will run next under the same lock.
                match apply_fireworks_models(&tx).await {
                    Ok(applied) => TaskResult::FireworksApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_FIREWORKS_KEY,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                    },
                    Err(warning) => TaskResult::FireworksApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_FIREWORKS_KEY,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                    },
                }
            });
        }
        Effect::UpdateDeepSeekApiKey { generation, key } => {
            let transport_token = next_deepseek_transport_token();
            publish_kimi_transport_token(&LATEST_DEEPSEEK_KEY, transport_token);
            let mut mutation_ticket = DEEPSEEK_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = DEEPSEEK_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_DEEPSEEK_KEY, transport_token) {
                    return TaskResult::DeepSeekApiKeyUpdated {
                        configured,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::DeepSeek,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::DeepSeek,
                    ),
                };
                if let Err(error) = storage_result {
                    return TaskResult::DeepSeekApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_DEEPSEEK_KEY,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                    };
                }
                match apply_deepseek_models(&tx).await {
                    Ok(applied) => TaskResult::DeepSeekApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_DEEPSEEK_KEY,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                    },
                    Err(warning) => TaskResult::DeepSeekApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_DEEPSEEK_KEY,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                    },
                }
            });
        }
        Effect::UpdateMetaApiKey { generation, key } => {
            let transport_token = next_meta_transport_token();
            publish_kimi_transport_token(&LATEST_META_KEY, transport_token);
            let mut mutation_ticket = META_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = META_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_META_KEY, transport_token) {
                    return TaskResult::MetaApiKeyUpdated {
                        configured,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Meta,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Meta,
                    ),
                };
                if let Err(error) = storage_result {
                    return TaskResult::MetaApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_META_KEY,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                    };
                }
                match apply_meta_models(&tx).await {
                    Ok(applied) => TaskResult::MetaApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_META_KEY,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                    },
                    Err(warning) => TaskResult::MetaApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_META_KEY,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                    },
                }
            });
        }
        Effect::UpdateWaferApiKey { generation, key } => {
            let transport_token = next_wafer_transport_token();
            publish_kimi_transport_token(&LATEST_WAFER_MUTATION, transport_token);
            let mut mutation_ticket = WAFER_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = WAFER_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_WAFER_MUTATION, transport_token) {
                    return TaskResult::WaferApiKeyUpdated {
                        configured,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Wafer,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Wafer,
                    ),
                };
                if let Err(error) = storage_result {
                    return TaskResult::WaferApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_WAFER_MUTATION,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                    };
                }
                match apply_wafer_models(&tx).await {
                    Ok(applied) => TaskResult::WaferApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_WAFER_MUTATION,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                    },
                    Err(warning) => TaskResult::WaferApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_WAFER_MUTATION,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                    },
                }
            });
        }
        Effect::UpdateRuninfraApiKey { generation, key } => {
            let transport_token = next_runinfra_transport_token();
            publish_kimi_transport_token(&LATEST_RUNINFRA_MUTATION, transport_token);
            let mut mutation_ticket = RUNINFRA_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = RUNINFRA_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_RUNINFRA_MUTATION, transport_token) {
                    return TaskResult::RuninfraApiKeyUpdated {
                        configured,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Runinfra,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Runinfra,
                    ),
                };
                if let Err(error) = storage_result {
                    return TaskResult::RuninfraApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_RUNINFRA_MUTATION,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                    };
                }
                match apply_runinfra_models(&tx).await {
                    Ok(applied) => TaskResult::RuninfraApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_RUNINFRA_MUTATION,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                    },
                    Err(warning) => TaskResult::RuninfraApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_RUNINFRA_MUTATION,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                    },
                }
            });
        }
        Effect::UpdateGeminiApiKey { generation, key } => {
            let transport_token = next_gemini_transport_token();
            publish_kimi_transport_token(&LATEST_GEMINI_MUTATION, transport_token);
            let mut mutation_ticket = GEMINI_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = GEMINI_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_GEMINI_MUTATION, transport_token) {
                    return TaskResult::GeminiApiKeyUpdated {
                        configured,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Gemini,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Gemini,
                    ),
                };
                if let Err(error) = storage_result {
                    return TaskResult::GeminiApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_GEMINI_MUTATION,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                    };
                }
                match apply_gemini_models(&tx).await {
                    Ok(applied) => TaskResult::GeminiApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_GEMINI_MUTATION,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                    },
                    Err(warning) => TaskResult::GeminiApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_GEMINI_MUTATION,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                    },
                }
            });
        }
        Effect::UpdateZaiApiKey { generation, key } => {
            let transport_token = next_zai_transport_token();
            publish_kimi_transport_token(&LATEST_ZAI_MUTATION, transport_token);
            let mut mutation_ticket = ZAI_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = ZAI_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_ZAI_MUTATION, transport_token) {
                    return TaskResult::ZaiApiKeyUpdated {
                        configured,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Zai,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::Zai,
                    ),
                };
                if let Err(error) = storage_result {
                    return TaskResult::ZaiApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_ZAI_MUTATION,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                    };
                }
                match apply_zai_models(&tx).await {
                    Ok(applied) => TaskResult::ZaiApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_ZAI_MUTATION,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                    },
                    Err(warning) => TaskResult::ZaiApiKeyUpdated {
                        configured,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_ZAI_MUTATION,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                    },
                }
            });
        }
        Effect::UpdateOpenCodeGoApiKey { generation, key } => {
            let transport_token = next_opencode_go_transport_token();
            publish_kimi_transport_token(&LATEST_OPENCODE_GO_MUTATION, transport_token);
            let mut mutation_ticket = OPENCODE_GO_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = OPENCODE_GO_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_OPENCODE_GO_MUTATION, transport_token) {
                    return TaskResult::OpenCodeGoModelsUpdated {
                        configured: Some(configured),
                        mutation: true,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    };
                }
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::OpenCodeGo,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::OpenCodeGo,
                    ),
                };
                if let Err(error) = storage_result {
                    return TaskResult::OpenCodeGoModelsUpdated {
                        configured: Some(configured),
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENCODE_GO_MUTATION,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    };
                }
                match apply_opencode_go_models(
                    &tx,
                    "open-grok/opencode-go/models/credential-apply",
                    None,
                )
                .await
                {
                    Ok(applied) => TaskResult::OpenCodeGoModelsUpdated {
                        configured: Some(configured),
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENCODE_GO_MUTATION,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        catalog: applied.catalog,
                        enabled_models: applied.enabled_models,
                    },
                    Err(warning) => TaskResult::OpenCodeGoModelsUpdated {
                        configured: Some(configured),
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENCODE_GO_MUTATION,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    },
                }
            });
        }
        Effect::UpdateOpenCodeGoEnabledModels { generation, models } => {
            let transport_token = next_opencode_go_transport_token();
            publish_kimi_transport_token(&LATEST_OPENCODE_GO_MUTATION, transport_token);
            let mut mutation_ticket = OPENCODE_GO_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let _guard = OPENCODE_GO_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_OPENCODE_GO_MUTATION, transport_token) {
                    return TaskResult::OpenCodeGoModelsUpdated {
                        configured: None,
                        mutation: true,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    };
                }
                if let Err(error) = xai_grok_shell::util::config::set_opencode_go_enabled_models(
                    models.clone(),
                )
                .await
                {
                    return TaskResult::OpenCodeGoModelsUpdated {
                        configured: None,
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENCODE_GO_MUTATION,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    };
                }
                match apply_opencode_go_models(
                    &tx,
                    "open-grok/opencode-go/models/apply",
                    Some(&models),
                )
                .await
                {
                    Ok(applied) => TaskResult::OpenCodeGoModelsUpdated {
                        configured: None,
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENCODE_GO_MUTATION,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        catalog: applied.catalog,
                        enabled_models: applied.enabled_models,
                    },
                    Err(warning) => TaskResult::OpenCodeGoModelsUpdated {
                        configured: None,
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENCODE_GO_MUTATION,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    },
                }
            });
        }
        Effect::QueryCustomModels { generation } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                match list_custom_models(&tx).await {
                    Ok(applied) => TaskResult::CustomModelsUpdated {
                        generation,
                        stale: false,
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        custom_models: applied.custom_models,
                    },
                    Err(error) => TaskResult::CustomModelsUpdated {
                        generation,
                        stale: false,
                        warning: None,
                        error: Some(error),
                        models: None,
                        custom_models: Vec::new(),
                    },
                }
            });
        }
        Effect::DiscoverCustomProvider {
            generation,
            server_address,
            format,
            api_key,
        } => {
            // The address is untrusted third-party infrastructure. The pager
            // forwards the raw string (the shell normalizes and validates it)
            // and attaches only the key typed for it - never a first-party
            // credential, never an env lookup, never a second hop.
            let tx = acp_tx.clone();
            let params = serde_json::json!({
                "server_address": server_address,
                "format": format,
                "api_key": api_key.as_ref().map(|key| key.expose().to_owned()),
            });
            tasks.spawn(async move {
                match discover_custom_models(&tx, params).await {
                    Ok(response) => TaskResult::CustomProviderDiscovered {
                        generation,
                        error: None,
                        response: Some(response),
                    },
                    Err(error) => TaskResult::CustomProviderDiscovered {
                        generation,
                        error: Some(error),
                        response: None,
                    },
                }
            });
        }
        Effect::UpsertCustomModelsMany {
            generation,
            api_backend,
            auth_scheme,
            base_url,
            api_key,
            rows,
        } => {
            // Zero selections never reach this arm (dispatch emits no effect),
            // but an empty batch is a no-op request, so drop it here too.
            if rows.is_empty() {
                return (false, meta);
            }
            let tx = acp_tx.clone();
            let params = crate::views::custom_provider_modal::upsert_many_params(
                &api_backend,
                &auth_scheme,
                &base_url,
                api_key.as_ref().map(|key| key.expose()),
                &rows,
            );
            tasks.spawn(async move {
                match apply_custom_models(
                    &tx,
                    "open-grok/custom-models/upsert-many",
                    params,
                )
                .await
                {
                    Ok(applied) => TaskResult::CustomModelsUpdated {
                        generation,
                        stale: false,
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        custom_models: applied.custom_models,
                    },
                    Err(error) => TaskResult::CustomModelsUpdated {
                        generation,
                        stale: false,
                        warning: None,
                        error: Some(error),
                        models: None,
                        custom_models: Vec::new(),
                    },
                }
            });
        }
        Effect::UpsertCustomModel {
            generation,
            key,
            model,
            name,
            provider,
            base_url,
            context_window,
            max_context_window,
            api_backend,
            env_key,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let mut params = serde_json::json!({
                    "key": key,
                    "model": model,
                });
                if let Some(name) = name {
                    params["name"] = serde_json::Value::String(name);
                }
                if let Some(provider) = provider {
                    params["provider"] = serde_json::Value::String(provider);
                }
                if let Some(base_url) = base_url {
                    params["base_url"] = serde_json::Value::String(base_url);
                }
                if let Some(max_context_window) = max_context_window { params["max_context_window"] = serde_json::json!(max_context_window); }
                if let Some(context_window) = context_window {
                    params["context_window"] = serde_json::json!(context_window);
                }
                if let Some(api_backend) = api_backend {
                    params["api_backend"] = serde_json::Value::String(api_backend);
                }
                if let Some(env_key) = env_key {
                    params["env_key"] = serde_json::Value::String(env_key);
                }
                match apply_custom_models(&tx, "open-grok/custom-models/upsert", params).await {
                    Ok(applied) => TaskResult::CustomModelsUpdated {
                        generation,
                        stale: false,
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        custom_models: applied.custom_models,
                    },
                    Err(error) => TaskResult::CustomModelsUpdated {
                        generation,
                        stale: false,
                        warning: None,
                        error: Some(error),
                        models: None,
                        custom_models: Vec::new(),
                    },
                }
            });
        }
        Effect::DeleteCustomModel { generation, key } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let params = serde_json::json!({ "key": key });
                match apply_custom_models(&tx, "open-grok/custom-models/delete", params).await {
                    Ok(applied) => TaskResult::CustomModelsUpdated {
                        generation,
                        stale: false,
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        custom_models: applied.custom_models,
                    },
                    Err(error) => TaskResult::CustomModelsUpdated {
                        generation,
                        stale: false,
                        warning: None,
                        error: Some(error),
                        models: None,
                        custom_models: Vec::new(),
                    },
                }
            });
        }
        Effect::QueryOpenCodeGoModels { generation } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                match apply_opencode_go_models(
                    &tx,
                    "open-grok/opencode-go/models/get",
                    None,
                )
                .await
                {
                    Ok(applied) => TaskResult::OpenCodeGoModelsUpdated {
                        configured: None,
                        mutation: false,
                        generation,
                        stale: false,
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        catalog: applied.catalog,
                        enabled_models: applied.enabled_models,
                    },
                    Err(error) => TaskResult::OpenCodeGoModelsUpdated {
                        configured: None,
                        mutation: false,
                        generation,
                        stale: false,
                        warning: None,
                        error: Some(error),
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    },
                }
            });
        }
        Effect::UpdateOpenRouterApiKey { generation, key } => {
            let transport_token = next_openrouter_transport_token();
            publish_kimi_transport_token(&LATEST_OPENROUTER_MUTATION, transport_token);
            let mut mutation_ticket = OPENROUTER_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = OPENROUTER_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_OPENROUTER_MUTATION, transport_token) {
                    return TaskResult::OpenRouterModelsUpdated {
                        configured: Some(configured),
                        mutation: true,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    };
                }
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::OpenRouter,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_provider_api_key(
                        &grok_home,
                        xai_grok_shell::sampling::types::ModelProvider::OpenRouter,
                    ),
                };
                if let Err(error) = storage_result {
                    return TaskResult::OpenRouterModelsUpdated {
                        configured: Some(configured),
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENROUTER_MUTATION,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    };
                }
                match apply_openrouter_models(
                    &tx,
                    "open-grok/openrouter/models/credential-apply",
                    None,
                )
                .await
                {
                    Ok(applied) => TaskResult::OpenRouterModelsUpdated {
                        configured: Some(configured),
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENROUTER_MUTATION,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        catalog: applied.catalog,
                        enabled_models: applied.enabled_models,
                    },
                    Err(warning) => TaskResult::OpenRouterModelsUpdated {
                        configured: Some(configured),
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENROUTER_MUTATION,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    },
                }
            });
        }
        Effect::UpdateOpenRouterEnabledModels { generation, models } => {
            let transport_token = next_openrouter_transport_token();
            publish_kimi_transport_token(&LATEST_OPENROUTER_MUTATION, transport_token);
            let mut mutation_ticket = OPENROUTER_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let _guard = OPENROUTER_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(&LATEST_OPENROUTER_MUTATION, transport_token) {
                    return TaskResult::OpenRouterModelsUpdated {
                        configured: None,
                        mutation: true,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    };
                }
                if let Err(error) = xai_grok_shell::util::config::set_openrouter_enabled_models(
                    models.clone(),
                )
                .await
                {
                    return TaskResult::OpenRouterModelsUpdated {
                        configured: None,
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENROUTER_MUTATION,
                            transport_token,
                        ),
                        warning: None,
                        error: Some(sanitize_user_error(&error.to_string())),
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    };
                }
                match apply_openrouter_models(
                    &tx,
                    "open-grok/openrouter/models/apply",
                    Some(&models),
                )
                .await
                {
                    Ok(applied) => TaskResult::OpenRouterModelsUpdated {
                        configured: None,
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENROUTER_MUTATION,
                            transport_token,
                        ),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        catalog: applied.catalog,
                        enabled_models: applied.enabled_models,
                    },
                    Err(warning) => TaskResult::OpenRouterModelsUpdated {
                        configured: None,
                        mutation: true,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            &LATEST_OPENROUTER_MUTATION,
                            transport_token,
                        ),
                        warning: Some(warning),
                        error: None,
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    },
                }
            });
        }
        Effect::QueryOpenRouterModels { generation } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                match apply_openrouter_models(
                    &tx,
                    "open-grok/openrouter/models/get",
                    None,
                )
                .await
                {
                    Ok(applied) => TaskResult::OpenRouterModelsUpdated {
                        configured: None,
                        mutation: false,
                        generation,
                        stale: false,
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                        catalog: applied.catalog,
                        enabled_models: applied.enabled_models,
                    },
                    Err(error) => TaskResult::OpenRouterModelsUpdated {
                        configured: None,
                        mutation: false,
                        generation,
                        stale: false,
                        warning: None,
                        error: Some(error),
                        models: None,
                        catalog: Vec::new(),
                        enabled_models: Vec::new(),
                    },
                }
            });
        }
        Effect::UpdatePerplexityWebSearch {
            enabled,
            generation,
            key,
            clear_key,
        } => {
            let mut mutation_ticket = PERPLEXITY_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let _guard = PERPLEXITY_MUTATION_LOCK.lock().await;
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let previous_enabled = persisted_perplexity_web_search_enabled(false);
                let previous_key = xai_grok_shell::auth::read_perplexity_api_key(&grok_home)
                    .map(crate::settings::SecretInput::new);
                let desired_enabled = enabled.unwrap_or(previous_enabled);
                let desired_key_configured = if key.is_some() {
                    true
                } else if clear_key {
                    false
                } else {
                    previous_key.is_some()
                };

                let persist_result: anyhow::Result<()> = if let Some(enabled) = enabled {
                    xai_grok_shell::util::config::set_perplexity_web_search_enabled(enabled)
                        .await
                } else if let Some(secret) = key.as_ref() {
                    xai_grok_shell::auth::store_perplexity_api_key(
                        &grok_home,
                        secret.expose(),
                    )
                    .map_err(anyhow::Error::from)
                } else if clear_key {
                    xai_grok_shell::auth::clear_perplexity_api_key(&grok_home)
                        .map_err(anyhow::Error::from)
                } else {
                    Ok(())
                };
                if let Err(error) = persist_result {
                    return TaskResult::PerplexityWebSearchUpdated {
                        enabled: previous_enabled,
                        api_key_configured: previous_key.is_some(),
                        generation,
                        error: Some(sanitize_user_error(&error.to_string())),
                        reconciled: true,
                    };
                }

                if let Err(apply_error) = apply_perplexity_web_search(&tx).await {
                    let rollback_result: anyhow::Result<()> = if enabled.is_some() {
                        xai_grok_shell::util::config::set_perplexity_web_search_enabled(
                            previous_enabled,
                        )
                        .await
                    } else if key.is_some() || clear_key {
                        match previous_key.as_ref() {
                            Some(secret) => xai_grok_shell::auth::store_perplexity_api_key(
                                &grok_home,
                                secret.expose(),
                            )
                            .map_err(anyhow::Error::from),
                            None => xai_grok_shell::auth::clear_perplexity_api_key(&grok_home)
                                .map_err(anyhow::Error::from),
                        }
                    } else {
                        Ok(())
                    };
                    let mut error = apply_error;
                    let reconciled = match rollback_result {
                        Ok(()) => match apply_perplexity_web_search(&tx).await {
                            Ok(()) => true,
                            Err(reconcile_error) => {
                                error = format!(
                                    "{error}; live rollback also failed: {reconcile_error}"
                                );
                                false
                            }
                        },
                        Err(rollback_error) => {
                            error = format!(
                                "{error}; persistence rollback also failed: {}",
                                sanitize_user_error(&rollback_error.to_string())
                            );
                            false
                        }
                    };
                    return TaskResult::PerplexityWebSearchUpdated {
                        enabled: previous_enabled,
                        api_key_configured: previous_key.is_some(),
                        generation,
                        error: Some(error),
                        reconciled,
                    };
                }

                TaskResult::PerplexityWebSearchUpdated {
                    enabled: desired_enabled,
                    api_key_configured: desired_key_configured,
                    generation,
                    error: None,
                    reconciled: true,
                }
            });
        }
        Effect::UpdateKimiApiEndpoint {
            endpoint,
            previous,
            generation,
        } => {
            let transport_token = next_kimi_transport_token();
            publish_kimi_transport_token(
                &LATEST_KIMI_ENDPOINT_SELECTION,
                transport_token,
            );
            publish_kimi_transport_token(&LATEST_KIMI_ACTIVE_APPLY, transport_token);
            let mut mutation_ticket = KIMI_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let _guard = KIMI_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(
                    &LATEST_KIMI_ENDPOINT_SELECTION,
                    transport_token,
                ) {
                    return TaskResult::KimiApiEndpointUpdated {
                        endpoint,
                        effective_endpoint: endpoint,
                        previous,
                        generation,
                        stale: true,
                        credential_configured: false,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                let previous = persisted_kimi_endpoint(previous);
                if let Err(error) =
                    xai_grok_shell::util::config::set_kimi_api_endpoint(
                        endpoint.as_canonical().to_owned(),
                    )
                    .await
                {
                    let mut effective_endpoint = previous;
                    let mut surfaced_error = sanitize_user_error(&error.to_string());
                    // A prior serialized operation may have updated disk but
                    // had its stale completion ignored. If this latest write
                    // fails, explicitly restore runtime from the durable value
                    // so disk and the live sampler cannot remain split.
                    if is_current_kimi_endpoint_apply(transport_token) {
                        match apply_kimi_endpoint(&tx, previous).await {
                            Ok(reconciled) => {
                                effective_endpoint = reconciled.effective_endpoint;
                            }
                            Err(reconciliation_error) => {
                                tracing::warn!(
                                    generation,
                                    error = %reconciliation_error,
                                    "failed to reconcile live Kimi endpoint after persistence failure"
                                );
                                surfaced_error = sanitize_user_error(&format!(
                                    "{surfaced_error}; live endpoint reconciliation also failed: {reconciliation_error}"
                                ));
                            }
                        }
                    }
                    return TaskResult::KimiApiEndpointUpdated {
                        endpoint,
                        effective_endpoint,
                        previous,
                        generation,
                        stale: !is_current_kimi_endpoint_apply(transport_token),
                        credential_configured: false,
                        warning: None,
                        error: Some(surfaced_error),
                        models: None,
                    };
                }
                // Do not exit on a newly-published token after persistence has
                // begun. Finish this serialized transaction; the queued newer
                // operation will then overwrite both disk and runtime.
                match apply_kimi_endpoint(&tx, endpoint).await {
                    Ok(applied) => {
                        let grok_home = xai_grok_tools::util::grok_home::grok_home();
                        let credential_configured =
                            xai_grok_shell::kimi_models::environment_api_key_is_configured(
                                applied.effective_endpoint,
                            ) || xai_grok_shell::auth::kimi_api_key_is_configured(
                                &grok_home,
                                applied.effective_endpoint,
                            );
                        TaskResult::KimiApiEndpointUpdated {
                            endpoint,
                            effective_endpoint: applied.effective_endpoint,
                            previous,
                            generation,
                            stale: !is_current_kimi_endpoint_apply(transport_token),
                            credential_configured,
                            warning: applied.warning,
                            error: None,
                            models: applied.models,
                        }
                    }
                    Err(error) => {
                        let stale = !is_current_kimi_endpoint_apply(transport_token);
                        let mut effective_endpoint = endpoint;
                        let mut surfaced_error = sanitize_user_error(&error);
                        if !stale {
                            if is_current_kimi_endpoint_apply(transport_token) {
                                if let Err(rollback_error) =
                                    xai_grok_shell::util::config::set_kimi_api_endpoint(
                                        previous.as_canonical().to_owned(),
                                    )
                                    .await
                                {
                                    tracing::warn!(
                                        generation,
                                        error = %rollback_error,
                                        "failed to roll back persisted Kimi endpoint"
                                    );
                                    surfaced_error = sanitize_user_error(&format!(
                                        "{surfaced_error}; persisted endpoint rollback also failed: {rollback_error}"
                                    ));
                                }
                            }
                            if is_latest_kimi_transport_token(
                                &LATEST_KIMI_ACTIVE_APPLY,
                                transport_token,
                            ) {
                                match apply_kimi_endpoint(&tx, previous).await {
                                    Ok(rollback) => {
                                        effective_endpoint = rollback.effective_endpoint;
                                    }
                                    Err(rollback_error) => {
                                        tracing::warn!(
                                            generation,
                                            error = %rollback_error,
                                            "failed to roll back live Kimi endpoint"
                                        );
                                        surfaced_error = sanitize_user_error(&format!(
                                            "{surfaced_error}; live endpoint rollback also failed: {rollback_error}"
                                        ));
                                    }
                                }
                            }
                        }
                        TaskResult::KimiApiEndpointUpdated {
                            endpoint,
                            effective_endpoint,
                            previous,
                            generation,
                            stale: !is_current_kimi_endpoint_apply(transport_token),
                            credential_configured: false,
                            warning: None,
                            error: Some(surfaced_error),
                            models: None,
                        }
                    }
                }
            });
        }
        Effect::UpdateKimiApiKey {
            endpoint,
            configured_endpoint,
            active,
            generation,
            key,
        } => {
            let transport_token = next_kimi_transport_token();
            publish_kimi_transport_token(
                latest_kimi_key_transport_token(endpoint),
                transport_token,
            );
            if active {
                publish_kimi_transport_token(
                    &LATEST_KIMI_ACTIVE_APPLY,
                    transport_token,
                );
            }
            let mut mutation_ticket = KIMI_MUTATION_QUEUE.enqueue();
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                mutation_ticket.wait_turn().await;
                let configured = key.is_some();
                let _guard = KIMI_MUTATION_LOCK.lock().await;
                if !is_latest_kimi_transport_token(
                    latest_kimi_key_transport_token(endpoint),
                    transport_token,
                ) {
                    return TaskResult::KimiApiKeyUpdated {
                        endpoint,
                        effective_endpoint: endpoint,
                        configured,
                        active,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                // Credential writes are service-local, but selector/runtime
                // ownership is global. Capture that ownership at lock entry:
                // a newer active operation that already ran (or is queued)
                // must not be overwritten, while an operation superseded only
                // after it starts must finish for deterministic convergence.
                let owns_active_apply_at_start = kimi_key_apply_owned_at_lock(
                    active,
                    is_latest_kimi_transport_token(
                        latest_kimi_key_transport_token(endpoint),
                        transport_token,
                    ),
                    is_latest_kimi_transport_token(
                        &LATEST_KIMI_ACTIVE_APPLY,
                        transport_token,
                    ),
                );
                let grok_home = xai_grok_tools::util::grok_home::grok_home();
                let storage_result = match key.as_ref() {
                    Some(secret) => xai_grok_shell::auth::store_kimi_api_key(
                        &grok_home,
                        endpoint,
                        secret.expose(),
                    ),
                    None => xai_grok_shell::auth::clear_kimi_api_key(&grok_home, endpoint),
                };
                if let Err(error) = storage_result {
                    let mut effective_endpoint = endpoint;
                    let mut surfaced_error = sanitize_user_error(&error.to_string());
                    // An earlier stale active-key operation may have updated
                    // credential storage before failing its live apply. The
                    // latest active failure still reconciles the sampler from
                    // durable selection, even though this write did not land.
                    if active && is_current_kimi_key_apply(endpoint, transport_token) {
                        let previous = persisted_kimi_endpoint(configured_endpoint);
                        match apply_kimi_endpoint(&tx, previous).await {
                            Ok(reconciled) => {
                                effective_endpoint = reconciled.effective_endpoint;
                            }
                            Err(reconciliation_error) => {
                                tracing::warn!(
                                    generation,
                                    error = %reconciliation_error,
                                    "failed to reconcile live Kimi endpoint after credential storage failure"
                                );
                                surfaced_error = sanitize_user_error(&format!(
                                    "{surfaced_error}; live endpoint reconciliation also failed: {reconciliation_error}"
                                ));
                            }
                        }
                    }
                    return TaskResult::KimiApiKeyUpdated {
                        endpoint,
                        effective_endpoint,
                        configured,
                        active,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            latest_kimi_key_transport_token(endpoint),
                            transport_token,
                        ) || (active
                            && !is_latest_kimi_transport_token(
                                &LATEST_KIMI_ACTIVE_APPLY,
                                transport_token,
                            )),
                        warning: None,
                        error: Some(surfaced_error),
                        models: None,
                    };
                }
                if !active {
                    return TaskResult::KimiApiKeyUpdated {
                        endpoint,
                        effective_endpoint: endpoint,
                        configured,
                        active,
                        generation,
                        stale: !is_latest_kimi_transport_token(
                            latest_kimi_key_transport_token(endpoint),
                            transport_token,
                        ),
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                if !owns_active_apply_at_start {
                    return TaskResult::KimiApiKeyUpdated {
                        endpoint,
                        effective_endpoint: endpoint,
                        configured,
                        active,
                        generation,
                        stale: true,
                        warning: None,
                        error: None,
                        models: None,
                    };
                }
                let previous = persisted_kimi_endpoint(configured_endpoint);
                if let Err(error) =
                    xai_grok_shell::util::config::set_kimi_api_endpoint(
                        configured_endpoint.as_canonical().to_owned(),
                    )
                    .await
                {
                    let mut effective_endpoint = previous;
                    let mut surfaced_error = sanitize_user_error(&error.to_string());
                    // The credential write already succeeded. If this remains
                    // the newest active operation, rebuild from the durable
                    // selector so the live sampler consumes that credential
                    // even though the selector write itself failed.
                    match apply_kimi_endpoint(&tx, previous).await {
                        Ok(reconciled) => {
                            effective_endpoint = reconciled.effective_endpoint;
                        }
                        Err(reconciliation_error) => {
                            tracing::warn!(
                                generation,
                                error = %reconciliation_error,
                                "failed to reconcile live Kimi endpoint after active key persistence failure"
                            );
                            surfaced_error = sanitize_user_error(&format!(
                                "{surfaced_error}; live endpoint reconciliation also failed: {reconciliation_error}"
                            ));
                        }
                    }
                    return TaskResult::KimiApiKeyUpdated {
                        endpoint,
                        effective_endpoint,
                        configured,
                        active,
                        generation,
                        stale: !is_current_kimi_key_apply(endpoint, transport_token),
                        warning: None,
                        error: Some(surfaced_error),
                        models: None,
                    };
                }
                // Credential and selector persistence have begun; finish the
                // live apply even if a newer token was published meanwhile.
                // Its queued transaction will run next under the same lock.
                match apply_kimi_endpoint(&tx, configured_endpoint).await {
                    Ok(applied) => TaskResult::KimiApiKeyUpdated {
                        endpoint,
                        effective_endpoint: applied.effective_endpoint,
                        configured,
                        active,
                        generation,
                        stale: !is_current_kimi_key_apply(endpoint, transport_token),
                        warning: applied.warning,
                        error: None,
                        models: applied.models,
                    },
                    Err(warning) => TaskResult::KimiApiKeyUpdated {
                        endpoint,
                        effective_endpoint: endpoint,
                        configured,
                        active,
                        generation,
                        stale: !is_current_kimi_key_apply(endpoint, transport_token),
                        warning: Some(warning),
                        error: None,
                        models: None,
                    },
                }
            });
        }
        Effect::RegisterActiveSession { session_id, cwd } => {
            crate::app::signal_handler::set_current_session_id(Some(session_id.clone()));
            let result = xai_grok_shell::active_sessions::register_reporting(xai_grok_shell::active_sessions::ActiveSession {
                session_id: session_id.clone(),
                pid: std::process::id(),
                cwd,
                opened_at: chrono::Utc::now(),
            });
            if let Some(message) = active_session_registration_warning(result) {
                tasks.spawn(async move {
                    TaskResult::ActiveSessionRegistrationWarning { session_id, message }
                });
            }
        }
        Effect::UnregisterActiveSession { session_id } => {
            crate::app::signal_handler::set_current_session_id(None);
            unregister_active_session_best_effort(&session_id);
        }
        Effect::Quit => {
            ulog::info("pager quit", None, None);
            return (true, meta);
        }
        Effect::SetWorkingDir { path } => {
            if let Err(e) = std::env::set_current_dir(&path) {
                tracing::warn!(error = %e, "change location: failed to set_current_dir");
            }
        }
        Effect::LoadAgentsPluginRegistry { agent_id, cwd, request_id } => {
            tasks.spawn(async move {
                let result = tokio::task::spawn_blocking(move || {
                    crate::views::agents_modal::load_agents_plugin_catalog(&cwd)
                }).await.map_err(|_| "Could not load plugin agents.".to_owned());
                TaskResult::AgentsPluginRegistryLoaded { agent_id, request_id, result }
            });
        }
        Effect::RunStatusLineCommand(run) => {
            tasks
                .spawn(async move {
                    let (id, outcome) = run.execute().await;
                    TaskResult::StatusLineCommandFinished {
                        id,
                        outcome,
                    }
                });
        }
        Effect::ScheduleClearAuthCopyFeedback { generation } => {
            tasks
                .spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    TaskResult::AuthCopyFeedbackTimeout {
                        generation,
                    }
                });
        }
        Effect::Logout {
            xai_targets,
            codex_targets,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                // xAI logout must not invoke or depend on an OpenAI network
                // refresh. Presence of the isolated local Codex credential
                // store is sufficient to preserve those tabs; their sampler
                // owns refresh/re-auth if the access token later proves stale.
                let codex_account = xai_grok_shell::codex_auth::load_credentials()
                    .ok()
                    .flatten()
                    .as_ref()
                    .map(xai_grok_shell::codex_auth::CodexAccountSummary::from);
                send_logout(&tx).await;
                TaskResult::LogoutComplete {
                    xai_targets,
                    codex_targets,
                    codex_account,
                }
            });
        }
        Effect::CancelAuth { request_seq } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move { send_auth_cancel(&tx, request_seq).await });
        }
        Effect::LoginAntigravity { agent_id } => {
            let cwd = cwd.to_path_buf();
            let (url_tx, url_rx) = tokio::sync::oneshot::channel::<String>();
            let (shown_tx, shown_rx) = tokio::sync::oneshot::channel();
            tasks.spawn(async move {
                let (url, opened, copied) = match url_rx.await {
                    Ok(url) => {
                        let opened = antigravity::open_authorization_url(&url).await;
                        let copied = if !opened && agent_id.is_none() {
                            let clipboard_url = url.clone();
                            matches!(tokio::time::timeout(
                                std::time::Duration::from_secs(5),
                                tokio::task::spawn_blocking(move || {
                                    crate::clipboard::SystemClipboard::try_set(&clipboard_url).reported_success()
                                }),
                            ).await, Ok(Ok(true)))
                        } else { false };
                        (Some(actions::SensitiveAuthUrl(url)), opened, copied)
                    }
                    Err(_) => (None, false, false),
                };
                TaskResult::AntigravityLoginUrlReady {
                    agent_id,
                    url, opened, copied, shown: Some(shown_tx),
                }
            });
            tasks.spawn(async move {
                let result = async {
                    let launch = xai_grok_shell::agent::antigravity_acp::Launch::discover(
                        xai_grok_shell::util::grok_home::grok_home(), cwd,
                    ).map_err(|e| e.to_string())?;
                    let cancel = tokio_util::sync::CancellationToken::new();
                    let mut url_tx = Some(url_tx);
                    let login = xai_grok_shell::agent::antigravity_acp::login_user(
                        &launch,
                        move |url| {
                            let tx = url_tx.take().ok_or_else(|| std::io::Error::other("Authorization URL already delivered"))?;
                            tx.send(url.to_owned()).map_err(|_| std::io::Error::other("Could not deliver authorization URL"))
                        },
                        &cancel,
                    );
                    match tokio::time::timeout(std::time::Duration::from_secs(600), login).await {
                        Ok(result) => result.map_err(|e| e.to_string()),
                        Err(_) => Err("Antigravity sign-in timed out".to_owned()),
                    }
                }.await;
                // Process the URL event before completion can dismiss its modal.
                let _ = shown_rx.await;
                TaskResult::AntigravityAuthComplete { agent_id, logout: false, result }
            });
        }
        Effect::LogoutAntigravity { agent_id } => {
            let cwd = cwd.to_path_buf();
            tasks.spawn(async move {
                let result = async {
                    let launch = xai_grok_shell::agent::antigravity_acp::Launch::discover(
                        xai_grok_shell::util::grok_home::grok_home(), cwd,
                    ).map_err(|e| e.to_string())?;
                    xai_grok_shell::agent::antigravity_acp::logout_user(
                        &launch, &tokio_util::sync::CancellationToken::new(),
                    ).await.map_err(|e| e.to_string())
                }.await;
                TaskResult::AntigravityAuthComplete { agent_id, logout: true, result }
            });
        }
        Effect::LoginCodex { agent_id, purpose } => {
            let tx = acp_tx.clone();
            let (fallback_tx, fallback_rx) =
                tokio::sync::oneshot::channel::<xai_grok_shell::codex_auth::CodexBrowserFallback>();
            tasks.spawn(async move {
                let authorization_url = match fallback_rx.await {
                    Ok(fallback) => {
                        ulog::warn(
                            "codex.login.browser_open_failed",
                            None,
                            Some(serde_json::json!({
                                "error": sanitize_user_error(&fallback.error),
                            })),
                        );
                        Some(fallback.authorization_url)
                    }
                    Err(_) => None,
                };
                TaskResult::CodexLoginUrlReady {
                    agent_id,
                    purpose,
                    authorization_url,
                }
            });
            tasks.spawn(async move {
                let result = xai_grok_shell::codex_auth::run_tui_login(fallback_tx)
                    .await
                    .map_err(|error| sanitize_user_error(&format!("{error:#}")));
                if let Err(error) = &result {
                    ulog::error(
                        "codex.login.failed",
                        None,
                        Some(serde_json::json!({ "error": error })),
                    );
                }
                let models = if result.is_ok() {
                    match refresh_codex_models(&tx).await {
                        Ok(models) => Some(models),
                        Err(error) => {
                            // OAuth succeeded and is independently usable even
                            // when an older shell does not implement refresh.
                            tracing::warn!(%error, "Codex model catalog refresh failed after login");
                            None
                        }
                    }
                } else {
                    None
                };
                TaskResult::CodexLoginComplete {
                    agent_id,
                    purpose,
                    result,
                    models,
                }
            });
        }
        Effect::LogoutCodex {
            agent_id,
            targets,
            primary_was_codex,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let result = xai_grok_shell::codex_auth::run_cli_logout()
                    .await
                    .map_err(|error| sanitize_user_error(&format!("{error:#}")));
                if result.is_ok()
                    && let Err(error) = clear_codex_models(&tx).await
                {
                    tracing::warn!(%error, "Codex model catalog clear failed after logout");
                }
                TaskResult::CodexLogoutComplete {
                    agent_id,
                    targets,
                    primary_was_codex,
                    result,
                }
            });
        }
        Effect::CheckSubscription { verify } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move { send_check_subscription(&tx, verify).await });
        }
        Effect::CreditLimitRecheck { agent_id } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move { send_credit_limit_recheck(&tx, agent_id).await });
        }
        Effect::SchedulePaywallCheck => {
            tasks
                .spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                    TaskResult::PaywallCheckTick
                });
        }
        Effect::ScheduleGateVerifyTimeout { generation } => {
            tasks
                .spawn(async move {
                    tokio::time::sleep(crate::app::subscription::GATE_VERIFY_TIMEOUT)
                        .await;
                    TaskResult::GateVerifyTimeout {
                        generation,
                    }
                });
        }
        Effect::SwitchAccount { request_seq, method_id, use_oauth } => {
            let tx = acp_tx.clone();
            let abort_handle = tasks
                .spawn(async move {
                    send_logout(&tx).await;
                    send_authenticate(&tx, request_seq, method_id, use_oauth, false)
                        .await
                });
            meta.auth_abort_handle = Some((request_seq, abort_handle));
        }
        Effect::CreateSession {
            agent_id,
            cwd: session_cwd,
            permission_mode_override,
            model_id,
            preferred_session_id,
            chat_kind,
        } => {
            let tx = acp_tx.clone();
            let compat = xai_grok_tools::types::compat::CompatConfig::default();
            let mcp_servers = xai_grok_shell::util::config::load_mcp_servers(
                &session_cwd,
                &compat,
            );
            let mcp_count = mcp_servers.len();
            #[allow(unused_mut)]
            let mut meta = session_flags.to_meta();
            let is_chat_path = chat_kind || session_flags.chat_mode;
            finalize_chat_session_meta(&mut meta, is_chat_path, session_flags);
            apply_permission_mode_override(&mut meta, permission_mode_override);
            if let Some(ref mid) = model_id {
                meta.get_or_insert_with(acp::Meta::new)
                    .insert("modelId".into(), serde_json::json!(mid.0));
            }
            if let Some(ref sid) = preferred_session_id {
                meta.get_or_insert_with(acp::Meta::new)
                    .insert("sessionId".into(), serde_json::json!(sid));
            }
            if is_chat_path {
                scrub_chat_workspace_bind_meta(&mut meta);
            }
            let preferred_for_preflight = preferred_session_id.clone();
            tasks
                .spawn(async move {
                    if let Some(ref sid) = preferred_for_preflight {
                        let session_cwd_str = session_cwd.to_string_lossy();
                        if let Err(e) = crate::app::session_startup::ensure_session_id_available(
                            sid,
                            &session_cwd_str,
                        ) {
                            return TaskResult::SessionFailed {
                                agent_id,
                                error: sanitize_user_error(&e.to_string()),
                                timed_out: false,
                            };
                        }
                    }
                    let _phase = startup::phase_scope(StartupPhase::SessionCreate);
                    ulog::info(
                        "session.create.start",
                        None,
                        Some(serde_json::json!({"mcp_server_count": mcp_count})),
                    );
                    let create_start = std::time::Instant::now();
                    let result = helpers::acp_send_bounded(
                            acp::NewSessionRequest::new(session_cwd.clone())
                                .mcp_servers(mcp_servers)
                                .meta(meta),
                            &tx,
                            "Session creation",
                        )
                        .await;
                    let create_elapsed_ms = create_start.elapsed().as_millis() as u64;
                    match result {
                        Ok(resp) => {
                            ulog::info(
                                "session.create.done",
                                Some(&resp.session_id.0),
                                Some(
                                    serde_json::json!({
                                "elapsed_ms": create_elapsed_ms,
                                "mcp_server_count": mcp_count,
                            }),
                                ),
                            );
                            TaskResult::SessionCreated {
                                agent_id,
                                session_id: resp.session_id,
                                models: resp.models,
                                scheduler_background_loops:
                                    parse_session_scheduler_background_loops(
                                        resp.meta.as_ref(),
                                    ),
                            }
                        }
                        Err(e) => {
                            let timed_out = e.timed_out();
                            let error = e.to_string();
                            ulog::error(
                                "session.create.failed",
                                None,
                                Some(
                                    serde_json::json!({
                                "elapsed_ms": create_elapsed_ms,
                                "error": &error,
                            }),
                                ),
                            );
                            TaskResult::SessionFailed {
                                agent_id,
                                error: sanitize_user_error(&error),
                                timed_out,
                            }
                        }
                    }
                });
        }
        Effect::CreateWorktreeSession {
            agent_id,
            permission_mode_override,
            load_session_id,
            label,
            git_ref,
            model_id,
            preferred_session_id,
            minted_session_id,
            chat_kind,
        } => {
            let tx = acp_tx.clone();
            let cwd = cwd.to_path_buf();
            let mut meta = session_flags.to_meta();
            finalize_chat_session_meta(
                &mut meta,
                chat_kind || session_flags.chat_mode,
                session_flags,
            );
            apply_permission_mode_override(&mut meta, permission_mode_override);
            if let Some(ref mid) = model_id {
                meta.get_or_insert_with(acp::Meta::new)
                    .insert("modelId".into(), serde_json::json!(mid.0));
            }
            let client_session_id = load_session_id
                .is_none()
                .then(|| preferred_session_id.clone().or(minted_session_id))
                .flatten();
            if let Some(ref sid) = client_session_id {
                meta.get_or_insert_with(acp::Meta::new)
                    .insert("sessionId".into(), serde_json::json!(sid));
            }
            let restore_code = session_flags.restore_code;
            let resume_local_miss = session_flags.resume_local_miss.clone();
            tracing::info!(
                ?restore_code,
                ?load_session_id,
                ?git_ref,
                "CreateWorktreeSession: restore_code, load_session_id, git_ref"
            );
            tasks
                .spawn(async move {
                    if let Some(sid) = load_session_id {
                        let local_miss = resume_local_miss
                            .as_deref()
                            .filter(|t| *t == sid);
                        let resume_started = std::time::Instant::now();
                        let wt_type = xai_grok_shell::util::config::worktree_type();
                        let copy_mode = if git_ref.is_some() {
                            "clean"
                        } else {
                            "dirty"
                        };
                        let mut payload = serde_json::json!({
                        "sessionId": sid,
                        "sourceCwd": cwd.to_string_lossy(),
                        "copyMode": copy_mode,
                        "worktreeType": wt_type,
                    });
                        if let Some(rc) = restore_code {
                            payload["restoreCode"] = serde_json::Value::Bool(rc);
                        }
                        if let Some(ref r) = git_ref {
                            payload["gitRef"] = serde_json::Value::String(r.clone());
                        }
                        let ext_req = acp::ExtRequest::new(
                            "x.ai/git/worktree/resume_session",
                            serde_json::value::to_raw_value(&payload)
                                .expect("serialize resume params")
                                .into(),
                        );
                        let _phase = startup::phase_scope(StartupPhase::SessionCreate);
                        let ext_resp = match helpers::acp_send_bounded(
                                ext_req,
                                &tx,
                                "Worktree session resume",
                            )
                            .await
                        {
                            Ok(resp) => {
                                tracing::info!(
                                session_id = %sid,
                                elapsed_ms = resume_started.elapsed().as_millis() as u64,
                                "worktree resume_session: ACP call completed"
                            );
                                resp
                            }
                            Err(e) => {
                                tracing::warn!(
                                session_id = %sid,
                                elapsed_ms = resume_started.elapsed().as_millis() as u64,
                                error = %e,
                                "worktree resume_session: ACP call failed"
                            );
                                return TaskResult::WorktreeSessionFailed {
                                    agent_id,
                                    error: worktree_resume_failure_message(
                                        local_miss,
                                        &sanitize_user_error(&e.to_string()),
                                    ),
                                    orphaned_worktree_root: None,
                                    timed_out: e.timed_out(),
                                };
                            }
                        };
                        let resp_value: serde_json::Value = match serde_json::from_str(
                            ext_resp.0.get(),
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                return TaskResult::WorktreeSessionFailed {
                                    agent_id,
                                    error: worktree_resume_failure_message(
                                        local_miss,
                                        &sanitize_user_error(&e.to_string()),
                                    ),
                                    orphaned_worktree_root: None,
                                    timed_out: false,
                                };
                            }
                        };
                        if let Some(err) = resp_value
                            .get("error")
                            .filter(|v| !v.is_null())
                        {
                            let msg = err
                                .as_str()
                                .map(String::from)
                                .unwrap_or_else(|| err.to_string());
                            return TaskResult::WorktreeSessionFailed {
                                agent_id,
                                error: worktree_resume_failure_message(
                                    local_miss,
                                    &sanitize_user_error(&msg),
                                ),
                                orphaned_worktree_root: None,
                                timed_out: false,
                            };
                        }
                        let result_obj = resp_value.get("result").unwrap_or(&resp_value);
                        let (new_session_id, wt_path, eff_cwd) = match
                            crate::app::session_startup::validate_worktree_resume_response(result_obj, &cwd)
                        {
                            Ok(paths) => paths,
                            Err(e) => {
                                return TaskResult::WorktreeSessionFailed {
                                    agent_id,
                                    error: worktree_resume_failure_message(
                                        local_miss,
                                        &sanitize_user_error(&e.to_string()),
                                    ),
                                    orphaned_worktree_root: None,
                                    timed_out: false,
                                };
                            }
                        };
                        let (code_restored, restore_summary, restore_degree) = parse_worktree_restore_payload(
                            result_obj,
                        );
                        return TaskResult::WorktreeForked {
                            agent_id,
                            session_id: acp::SessionId::new(new_session_id),
                            worktree_path: wt_path,
                            session_cwd: eff_cwd,
                            code_restored,
                            restore_summary,
                            restore_degree,
                            resume_session_id: Some(sid),
                        };
                    }
                    let worktree_id = preferred_session_id
                        .clone()
                        .unwrap_or_else(|| {
                            format!("pager-{}", &uuid::Uuid::new_v4().simple().to_string()[..12])
                        });
                    let copy_mode = if git_ref.is_some() { "clean" } else { "dirty" };
                    let mut params = serde_json::json!({
                    "sourceWorktreePath": cwd.to_string_lossy(),
                    "newSessionId": worktree_id,
                    "copyMode": copy_mode,
                });
                    if let Some(ref lbl) = label {
                        params["label"] = serde_json::Value::String(lbl.clone());
                    }
                    if let Some(ref r) = git_ref {
                        params["gitRef"] = serde_json::Value::String(r.clone());
                    }
                    let ext_req = acp::ExtRequest::new(
                        "x.ai/git/worktree/create_from_worktree_sync",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize worktree params")
                            .into(),
                    );
                    let ext_resp = match acp_send(ext_req, &tx).await {
                        Ok(resp) => resp,
                        Err(e) => {
                            return TaskResult::WorktreeSessionFailed {
                                agent_id,
                                error: sanitize_user_error(
                                    &format!("couldn't create worktree: {e}"),
                                ),
                                orphaned_worktree_root: None,
                                timed_out: false,
                            };
                        }
                    };
                    let resp_value: serde_json::Value = match serde_json::from_str(
                        ext_resp.0.get(),
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            return TaskResult::WorktreeSessionFailed {
                                agent_id,
                                error: sanitize_user_error(
                                    &format!("couldn't create worktree: {e}"),
                                ),
                                orphaned_worktree_root: None,
                                timed_out: false,
                            };
                        }
                    };
                    if let Some(err) = resp_value.get("error") {
                        let msg = err
                            .as_str()
                            .map(String::from)
                            .unwrap_or_else(|| err.to_string());
                        return TaskResult::WorktreeSessionFailed {
                            agent_id,
                            error: sanitize_user_error(
                                &format!("couldn't create worktree: {msg}"),
                            ),
                            orphaned_worktree_root: None,
                            timed_out: false,
                        };
                    }
                    let result_obj = resp_value.get("result").unwrap_or(&resp_value);
                    let worktree_root = match result_obj
                        .get("worktreePath")
                        .and_then(|v| v.as_str())
                    {
                        Some(p) => PathBuf::from(p),
                        None => {
                            return TaskResult::WorktreeSessionFailed {
                                agent_id,
                                error: sanitize_user_error(
                                    "couldn't create worktree: response missing worktreePath",
                                ),
                                orphaned_worktree_root: None,
                                timed_out: false,
                            };
                        }
                    };
                    let session_cwd = if let Some(git_root) = result_obj
                        .get("sourceGitRoot")
                        .and_then(|v| v.as_str())
                    {
                        let cwd_str = cwd.to_string_lossy();
                        if let Some(relative) = cwd_str.strip_prefix(git_root) {
                            let relative = relative.trim_start_matches('/');
                            if relative.is_empty() {
                                worktree_root.clone()
                            } else {
                                worktree_root.join(relative)
                            }
                        } else {
                            worktree_root.clone()
                        }
                    } else {
                        worktree_root.clone()
                    };
                    if let Some(ref sid) = client_session_id {
                        let session_cwd_str = session_cwd.to_string_lossy();
                        if let Err(e) = crate::app::session_startup::ensure_session_id_available(
                            sid,
                            &session_cwd_str,
                        ) {
                            return TaskResult::WorktreeSessionFailed {
                                agent_id,
                                error: sanitize_user_error(&e.to_string()),
                                orphaned_worktree_root: Some(worktree_root),
                                timed_out: false,
                            };
                        }
                    }
                    let mcp_servers = xai_grok_shell::util::config::load_mcp_servers(
                        &session_cwd,
                        &xai_grok_tools::types::compat::CompatConfig::default(),
                    );
                    let _phase = startup::phase_scope(StartupPhase::SessionCreate);
                    let result = helpers::acp_send_bounded(
                            acp::NewSessionRequest::new(session_cwd.clone())
                                .mcp_servers(mcp_servers)
                                .meta(meta),
                            &tx,
                            "Worktree session creation",
                        )
                        .await;
                    match result {
                        Ok(resp) => {
                            TaskResult::WorktreeSessionCreated {
                                agent_id,
                                session_id: resp.session_id,
                                worktree_path: worktree_root,
                                session_cwd,
                                models: resp.models,
                                scheduler_background_loops:
                                    parse_session_scheduler_background_loops(
                                        resp.meta.as_ref(),
                                    ),
                            }
                        }
                        Err(e) => {
                            TaskResult::WorktreeSessionFailed {
                                agent_id,
                                error: sanitize_user_error(
                                    &format!(
                            "couldn't create session in worktree: {e}"
                        ),
                                ),
                                orphaned_worktree_root: Some(worktree_root),
                                timed_out: e.timed_out(),
                            }
                        }
                    }
                });
        }
        Effect::LoadSession { agent_id, session_id, session_cwd, chat_kind } => {
            let tx = acp_tx.clone();
            let mut meta = session_flags.to_meta();
            let is_chat_path = chat_kind || session_flags.chat_mode;
            finalize_chat_session_meta(&mut meta, is_chat_path, session_flags);
            if let Some(rc) = session_flags.restore_code {
                meta.get_or_insert_with(acp::Meta::new)
                    .insert("x.ai/restore_code".into(), serde_json::Value::Bool(rc));
            }
            let cwd = session_cwd.unwrap_or_else(|| cwd.to_path_buf());
            let mcp_started = std::time::Instant::now();
            let mcp_servers = xai_grok_shell::util::config::load_mcp_servers(
                &cwd,
                &xai_grok_tools::types::compat::CompatConfig::default(),
            );
            tracing::info!(
                elapsed_ms = mcp_started.elapsed().as_millis() as u64,
                server_count = mcp_servers.len(),
                "load_session: mcp server discovery"
            );
            let acp_session_id = acp::SessionId::new(session_id);
            tasks
                .spawn(async move {
                    let _phase = startup::phase_scope(StartupPhase::SessionCreate);
                    ulog::info("session.load.start", Some(&acp_session_id.0), None);
                    let load_started = std::time::Instant::now();
                    let result = helpers::acp_send_bounded(
                            acp::LoadSessionRequest::new(
                                    acp_session_id.clone(),
                                    cwd.clone(),
                                )
                                .mcp_servers(mcp_servers.clone())
                                .meta(meta.clone()),
                            &tx,
                            "Session loading",
                        )
                        .await;
                    let load_elapsed_ms = load_started.elapsed().as_millis() as u64;
                    tracing::info!(
                    session_id = %acp_session_id.0,
                    elapsed_ms = load_elapsed_ms,
                    ok = result.is_ok(),
                    "load_session: acp load_session completed"
                );
                    match result {
                        Ok(resp) => {
                            ulog::info(
                                "session.load.done",
                                Some(&acp_session_id.0),
                                Some(serde_json::json!({"elapsed_ms": load_elapsed_ms})),
                            );
                            let (code_restored, restore_summary, restore_degree) = parse_session_load_restore_meta(
                                resp.meta.as_ref(),
                            );
                            let running_prompt_id = parse_session_load_running_prompt_id(
                                resp.meta.as_ref(),
                            );
                            TaskResult::SessionLoaded {
                                agent_id,
                                session_id: acp_session_id,
                                models: resp.models,
                                code_restored,
                                restore_summary,
                                restore_degree,
                                running_prompt_id,
                                scheduler_background_loops:
                                    parse_session_scheduler_background_loops(
                                        resp.meta.as_ref(),
                                    ),
                            }
                        }
                        Err(e) => {
                            let codex_auth_required = matches!(&e, SessionRpcError::Rpc(e) if is_codex_session_auth_required(e));
                            let error = e.to_string();
                            ulog::error(
                                "session.load.failed",
                                Some(&acp_session_id.0),
                                Some(
                                    serde_json::json!({"elapsed_ms": load_elapsed_ms, "error": &error}),
                                ),
                            );
                            if codex_auth_required {
                                TaskResult::CodexSessionLoadAuthRequired {
                                    agent_id,
                                    session_id: acp_session_id,
                                }
                            } else {
                                TaskResult::SessionLoadFailed {
                                    agent_id,
                                    session_id: acp_session_id,
                                    error: sanitize_user_error(&error),
                                }
                            }
                        }
                    }
                });
        }
        Effect::ScanForeignSessions { cwd, compat, grok_home, coordinator, seq } => {
            if coordinator.latest_seq() != seq {
                return (false, meta);
            }
            let semaphore = coordinator.semaphore();
            let latest_seq = coordinator.latest_seq_handle();
            let abort_handle = tasks
                .spawn(async move {
                    let Ok(permit) = semaphore.acquire_owned().await else {
                        return TaskResult::ForeignSessionsScanned {
                            entries: Vec::new(),
                            seq,
                        };
                    };
                    if latest_seq.load(std::sync::atomic::Ordering::Acquire) != seq {
                        return TaskResult::ForeignSessionsScanned {
                            entries: Vec::new(),
                            seq,
                        };
                    }
                    let enabled = crate::app::foreign_sessions::gated_sources_async(
                            compat,
                            &grok_home,
                        )
                        .await;
                    if latest_seq.load(std::sync::atomic::Ordering::Acquire) != seq
                        || !(enabled.claude || enabled.codex || enabled.cursor)
                    {
                        return TaskResult::ForeignSessionsScanned {
                            entries: Vec::new(),
                            seq,
                        };
                    }
                    let summaries = tokio::task::spawn_blocking(move || {
                            let _permit = permit;
                            xai_grok_foreign_sessions::scan_foreign_sessions(
                                &cwd,
                                enabled,
                            )
                        })
                        .await
                        .unwrap_or_else(|error| {
                            tracing::warn!(%error, "foreign session scan task failed");
                            Vec::new()
                        });
                    let entries = summaries
                        .into_iter()
                        .map(crate::app::foreign_sessions::map_summary)
                        .collect();
                    TaskResult::ForeignSessionsScanned {
                        entries,
                        seq,
                    }
                });
            coordinator.install_abort_handle(seq, abort_handle);
        }
        Effect::CanonicalizeForeignResumeCwd { requested_cwd, launch_token } => {
            tasks
                .spawn(async move {
                    let cwd_for_task = requested_cwd.clone();
                    let canonical_cwd = tokio::task::spawn_blocking(move || {
                            dunce::canonicalize(cwd_for_task).ok()
                        })
                        .await
                        .unwrap_or_else(|error| {
                            tracing::warn!(%error, "foreign resume cwd canonicalization task failed");
                            None
                        });
                    TaskResult::ForeignResumeCwdCanonicalized {
                        requested_cwd,
                        canonical_cwd,
                        launch_token,
                    }
                });
        }
        Effect::DetectForeignResumeHint {
            canonical_cwd,
            compat,
            grok_home,
            launch_token,
        } => {
            tasks
                .spawn(async move {
                    let cwd_for_scan = canonical_cwd.clone();
                    let recent = crate::app::foreign_sessions::with_gated_sources_async(
                            compat,
                            &grok_home,
                            |enabled| async move {
                                tokio::task::spawn_blocking(move || xai_grok_foreign_sessions::most_recent_foreign_session(
                                        &cwd_for_scan,
                                        enabled,
                                        crate::app::foreign_sessions::RESUME_HINT_WINDOW,
                                    ))
                                    .await
                                    .unwrap_or_else(|error| {
                                        tracing::warn!(%error, "foreign resume detection task failed");
                                        None
                                    })
                            },
                        )
                        .await
                        .flatten();
                    TaskResult::ForeignResumeHintDetected {
                        canonical_cwd,
                        launch_token,
                        hint: recent,
                    }
                });
        }
        Effect::FetchSessionList {
            host,
            cursor,
            cwd_override,
            generation,
            query,
            seq,
            kind_filter,
            headless_policy,
        } => {
            let tx = acp_tx.clone();
            let cwd = cwd_override.unwrap_or_else(|| cwd.to_path_buf());
            tasks.spawn(async move {
                let fail = |error: String| TaskResult::SessionListFailed {
                    host, generation, error, seq, query: query.clone(), cursor: cursor.clone(),
                };
                let mut params = serde_json::json!({
                    "cwd": cwd.to_string_lossy(),
                    "limit": 30,
                    "headless": headless_policy.as_wire_str(),
                });
                if let Some(cursor) = &cursor {
                    params["cursor"] = serde_json::Value::String(cursor.clone());
                }
                if let Some(q) = &query {
                    params["query"] = serde_json::Value::String(q.clone());
                } else {
                    params["allowRelax"] = serde_json::Value::Bool(true);
                }
                if let Some(kinds) = &kind_filter {
                    params["_meta"] = serde_json::json!({
                        "x.ai/facetFilters": { "kind": kinds },
                    });
                    tracing::info!(
                        target: "opengrok.pager.workspace_mode",
                        event = "session_list_fetch",
                        kind_filter = ?kinds,
                        query = ?query,
                        ?host,
                        generation,
                        seq,
                        "FetchSessionList with kind facet filter"
                    );
                }
                let request = acp::ExtRequest::new(
                    "x.ai/session/list",
                    serde_json::value::to_raw_value(&params)
                        .expect("serialize session list params").into(),
                );
                let response = match acp_send(request, &tx).await {
                    Ok(response) => response,
                    Err(error) => return fail(sanitize_user_error(&error.to_string())),
                };
                let wrapper: serde_json::Value = match serde_json::from_str(response.0.get()) {
                    Ok(wrapper) => wrapper,
                    Err(_) => return fail("Invalid session list response".into()),
                };
                if let Some(error) = wrapper.get("error") {
                    return fail(error.as_str().unwrap_or("unknown error").to_owned());
                }
                let payload = wrapper.get("result").unwrap_or(&wrapper);
                if !payload.get("sessions").is_some_and(serde_json::Value::is_array) {
                    return fail("Invalid session list response".into());
                }
                let next_cursor = match session_list_next_cursor(payload) {
                    Ok(next) => next.map(str::to_owned),
                    Err(error) => return fail(error.into()),
                };
                TaskResult::SessionListLoaded {
                    host, generation, cursor, next_cursor, seq, query,
                    sessions: parse_session_picker_entries(payload, SessionListPurpose::ResumePicker),
                    partial: parse_session_list_partial(payload),
                    scope: parse_session_list_scope(payload),
                }
            });
        }
        Effect::FetchSessionListForResume {
            argument, host, cwd_override, generation, seq, kind_filter, headless_policy,
        } => {
            let tx = acp_tx.clone();
            let cwd = cwd_override.unwrap_or_else(|| cwd.to_path_buf());
            tasks.spawn(async move {
                let fail = |error: String| TaskResult::SessionListFailed {
                    host, generation, error, seq, query: None, cursor: None,
                };
                let mut params = serde_json::json!({
                    "cwd": cwd.to_string_lossy(),
                    "limit": 1000,
                    "headless": headless_policy.as_wire_str(),
                    "allowRelax": true,
                    "_meta": { "x.ai/exhaustiveBuild": true },
                });
                if uuid::Uuid::try_parse(&argument).is_ok() {
                    params["query"] = serde_json::Value::String(argument);
                }
                if let Some(kinds) = kind_filter {
                    params["_meta"]["x.ai/facetFilters"] = serde_json::json!({ "kind": kinds });
                }
                let mut sessions = Vec::new();
                let mut partial = None;
                let mut scope = None;
                let mut seen_cursors = std::collections::HashSet::new();
                let mut build_complete = true;
                // Bound defective servers and avoid trusting a repeating cursor.
                for _ in 0..10 {
                    let request = acp::ExtRequest::new(
                        "x.ai/session/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize session list params").into(),
                    );
                    let response = match acp_send(request, &tx).await {
                        Ok(response) => response,
                        Err(error) => return fail(sanitize_user_error(&format!("{error}"))),
                    };
                    let wrapper: serde_json::Value = match serde_json::from_str(response.0.get()) {
                        Ok(value) => value,
                        Err(_) => return fail("Invalid session list response".into()),
                    };
                    if let Some(error) = wrapper.get("error") {
                        return fail(error.as_str().unwrap_or("unknown error").to_string());
                    }
                    let payload = wrapper.get("result").unwrap_or(&wrapper);
                    let Some(rows) = payload.get("sessions").and_then(|rows| rows.as_array()) else {
                        return fail("Invalid session list response".into());
                    };
                    build_complete &= payload.get("_meta")
                        .and_then(|meta| meta.get("x.ai/buildListComplete"))
                        .and_then(|complete| complete.as_bool()) == Some(true);
                    // Unparseable identities cannot be silently omitted from a uniqueness check.
                    build_complete &= rows.iter().all(|row| {
                        row.get("sessionId").or_else(|| row.get("session_id"))
                            .and_then(|id| id.as_str()).is_some_and(|id| !id.is_empty())
                            && row.get("summary").and_then(|summary| summary.as_str()).is_some()
                    });
                    let page_scope = parse_session_list_scope(payload);
                    if scope.is_some_and(|s| s != page_scope) {
                        return fail("Session list scope changed while loading".into());
                    }
                    scope = Some(page_scope);
                    partial = partial.or_else(|| parse_session_list_partial(payload));
                    sessions.extend(parse_session_picker_entries(payload, SessionListPurpose::ResolveArgument));
                    let next = match session_list_next_cursor(payload) {
                        Ok(next) => next,
                        Err(error) => return fail(error.into()),
                    };
                    let Some(next) = next else {
                        if !build_complete {
                            partial = partial.or(Some(ConversationsPartial::BuildIncomplete));
                        }
                        return TaskResult::SessionListLoaded {
                            host, generation, sessions, partial,
                            scope: scope.unwrap_or_default(), seq, query: None,
                            cursor: None, next_cursor: None,
                        };
                    };
                    // Each page is a new live snapshot. Never infer title uniqueness
                    // when a row can move across the cursor between requests.
                    build_complete = false;
                    if !seen_cursors.insert(next.to_owned()) {
                        return fail("Session list cursor repeated".into());
                    }
                    params["cursor"] = serde_json::Value::String(next.to_owned());
                }
                TaskResult::SessionListLoaded {
                    host, generation, sessions,
                    partial: partial.or(Some(ConversationsPartial::BuildIncomplete)),
                    scope: scope.unwrap_or_default(), seq, query: None,
                    cursor: None, next_cursor: None,
                }
            });
        }
        Effect::DebounceSessionSearch { host, generation, query, seq } => {
            tasks
                .spawn(async move {
                    tokio::time::sleep(
                            std::time::Duration::from_millis(SESSION_SEARCH_DEBOUNCE_MS),
                        )
                        .await;
                    TaskResult::SessionSearchDebounceExpired {
                        host,
                        generation,
                        query,
                        seq,
                    }
                });
        }
        Effect::FetchRoster => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let request = acp::ExtRequest::new(
                        "x.ai/sessions/list",
                        serde_json::value::to_raw_value(&serde_json::json!({}))
                            .expect("serialize roster list params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let parsed = crate::app::roster::parse_roster_list_response(
                                resp.0.get(),
                            );
                            match parsed {
                                Some(r) => {
                                    TaskResult::RosterLoaded {
                                        sessions: r.sessions,
                                    }
                                }
                                None => {
                                    tracing::warn!("failed to parse x.ai/sessions/list response");
                                    TaskResult::RosterFailed {
                                        error: "parse error".to_string(),
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            TaskResult::RosterFailed {
                                error: sanitize_user_error(&format!("{e}")),
                            }
                        }
                    }
                });
        }
        Effect::FetchDashboardSessions => {
            let tx = acp_tx.clone();
            let cwd = cwd.to_path_buf();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "cwd": cwd.to_string_lossy(),
                    "limit": 30,
                    "headless": xai_grok_shell::session::unified_list::HeadlessPolicy::Exclude
                        .as_wire_str(),
                });
                    let request = acp::ExtRequest::new(
                        "x.ai/session/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize session list params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            if wrapper.get("error").is_some() {
                                return TaskResult::DashboardSessionsLoaded {
                                    sessions: vec![],
                                };
                            }
                            let payload = wrapper.get("result").unwrap_or(&wrapper);
                            let sessions = parse_session_picker_entries(payload, SessionListPurpose::DashboardRoster)
                                .iter()
                                .map(session_picker_entry_to_roster)
                                .collect();
                            TaskResult::DashboardSessionsLoaded {
                                sessions,
                            }
                        }
                        Err(_) => {
                            TaskResult::DashboardSessionsLoaded {
                                sessions: vec![],
                            }
                        }
                    }
                });
        }
        Effect::LoadWorkspaceSnapshot { db_path } => {
            tasks
                .spawn(async move {
                    match tokio::task::spawn_blocking(move || {
                            let store = xai_grok_dashboard_store::WorkspaceStore::open(
                                &db_path,
                            )?;
                            let snapshot = store.snapshot()?;
                            Ok::<
                                _,
                                xai_grok_dashboard_store::StoreError,
                            >((store, snapshot))
                        })
                        .await
                    {
                        Ok(Ok((store, snapshot))) => {
                            TaskResult::WorkspaceSnapshotLoaded {
                                store,
                                snapshot,
                            }
                        }
                        Ok(Err(error)) => {
                            TaskResult::WorkspaceSnapshotFailed {
                                error: error.to_string(),
                            }
                        }
                        Err(error) => {
                            TaskResult::WorkspaceSnapshotFailed {
                                error: format!("workspace loader task failed: {error}"),
                            }
                        }
                    }
                });
        }
        Effect::UpsertWorkspaceMembers { store, members } => {
            let db_path = store.path().to_path_buf();
            tasks
                .spawn(async move {
                    match tokio::task::spawn_blocking(move || {
                            let mut store = store;
                            let mut failures = Vec::new();
                            for member in members.iter().cloned() {
                                let session_id = member.key.session_id.to_string();
                                if let Err(error) = store.insert_member(member) {
                                    let retryable = matches!(
                                &error,
                                xai_grok_dashboard_store::StoreError::Busy { .. }
                            );
                                    failures
                                        .push(WorkspaceMemberUpsertFailure {
                                            session_id,
                                            error: error.to_string(),
                                            retryable,
                                        });
                                }
                            }
                            let snapshot = store
                                .snapshot()
                                .map_err(|error| error.to_string());
                            (store, snapshot, failures, members)
                        })
                        .await
                    {
                        Ok((store, snapshot, failures, attempted)) => {
                            TaskResult::WorkspaceMembersUpserted {
                                store,
                                snapshot,
                                failures,
                                attempted,
                            }
                        }
                        Err(error) => {
                            TaskResult::WorkspaceMembersUpsertTaskFailed {
                                db_path,
                                error: format!("workspace writer task failed: {error}"),
                            }
                        }
                    }
                });
        }
        Effect::RestoreAndLoadSession { agent_id, session_id, session_cwd: _ } => {
            use xai_grok_shell::agent::session_registry_client::SessionRegistryClient;
            use xai_grok_shell::session::restore::restore_session_with_storage;
            let setup_started = std::time::Instant::now();
            let raw_config = xai_grok_shell::config::load_effective_config();
            let setup = raw_config
                .ok()
                .and_then(|raw| {
                    let cfg = xai_grok_shell::agent::config::Config::new_from_toml_cfg(
                            &raw,
                        )
                        .ok()?;
                    let proxy_base = cfg.endpoints.proxy_url();
                    let deployment_key = cfg.endpoints.deployment_key.clone();
                    let alpha_test_key = cfg.endpoints.alpha_test_key.clone();
                    let auth_manager = crate::app::session_startup::pre_acp_auth_manager(
                        &cfg,
                    );
                    let registry = SessionRegistryClient::new(&proxy_base, String::new())
                        .with_deployment_key(deployment_key.clone())
                        .with_alpha_test_key(alpha_test_key.clone())
                        .with_session_id(session_id.clone())
                        .with_auth(auth_manager.clone());
                    let storage = xai_grok_shell::auth::credential_provider::build_storage_client_for_proxy(
                        &proxy_base,
                        deployment_key,
                        alpha_test_key,
                        Some(auth_manager.clone()),
                        None,
                        Some(session_id.clone()),
                        "grok-pager",
                    );
                    Some((auth_manager, registry, storage))
                });
            tracing::info!(
                elapsed_ms = setup_started.elapsed().as_millis() as u64,
                ok = setup.is_some(),
                "restore: auth/client setup"
            );
            let target_cwd = cwd.to_path_buf();
            let ptx = progress_tx.clone();
            tasks
                .spawn(async move {
                    let Some((auth_manager, registry_client, storage_client)) = setup
                    else {
                        return TaskResult::SessionRestoreFailed {
                            agent_id,
                            error: "Failed to load configuration.".into(),
                        };
                    };
                    let _ = auth_manager.auth().await;
                    let progress: Option<
                        xai_grok_shell::session::restore::ProgressCallback,
                    > = {
                        use xai_grok_shell::session::restore::{PhaseStep, RestorePhase};
                        Some(
                            Box::new(move |event| {
                                let msg = match (event.phase, event.step) {
                                    (RestorePhase::Download, PhaseStep::Start) => {
                                        Some("Downloading session archives...".to_string())
                                    }
                                    (RestorePhase::Download, PhaseStep::End) => {
                                        Some(
                                            format!(
                                "Downloads finished ({}).",
                                format_restore_elapsed(event.elapsed),
                            ),
                                        )
                                    }
                                    (RestorePhase::Codebase, PhaseStep::Start) => {
                                        Some("Restoring code...".to_string())
                                    }
                                    (RestorePhase::Codebase, PhaseStep::End) => {
                                        event
                                            .detail
                                            .as_ref()
                                            .map(|detail| format!("Code restored ({detail})."))
                                    }
                                    (RestorePhase::Memory, PhaseStep::Start) => {
                                        Some("Restoring memory...".to_string())
                                    }
                                    (RestorePhase::SessionState, PhaseStep::Start) => {
                                        Some("Restoring session state...".to_string())
                                    }
                                    (RestorePhase::SessionState, PhaseStep::End) => {
                                        event
                                            .detail
                                            .as_ref()
                                            .map(|detail| format!("Session state restored ({detail})."))
                                    }
                                    (RestorePhase::Finalize, _) => {
                                        let elapsed_secs = event.elapsed.as_secs();
                                        let status = if event.incomplete {
                                            "Restore incomplete"
                                        } else {
                                            "Restore complete"
                                        };
                                        if elapsed_secs >= 60 {
                                            Some(
                                                format!(
                                        "{status} ({}m{:02}s).",
                                        elapsed_secs / 60,
                                        elapsed_secs % 60
                                    ),
                                            )
                                        } else {
                                            Some(format!("{status} ({elapsed_secs}s)."))
                                        }
                                    }
                                    _ => None,
                                };
                                if let Some(text) = msg {
                                    let _ = ptx
                                        .send(RestoreProgressMsg {
                                            agent_id,
                                            message: text,
                                        });
                                }
                            }),
                        )
                    };
                    let cwd_str = target_cwd.to_string_lossy().to_string();
                    match restore_session_with_storage(
                            &registry_client,
                            &storage_client,
                            &session_id,
                            &cwd_str,
                            xai_grok_shell::session::restore::RestoreSessionOpts {
                                turn_override: None,
                                progress,
                                restore_code: true,
                            },
                        )
                        .await
                    {
                        Ok(result) => {
                            let effective_id = if result.local_session_id.is_empty() {
                                session_id
                            } else {
                                result.local_session_id
                            };
                            TaskResult::SessionRestored {
                                agent_id,
                                local_session_id: effective_id,
                            }
                        }
                        Err(e) => {
                            TaskResult::SessionRestoreFailed {
                                agent_id,
                                error: format!("{e:#}"),
                            }
                        }
                    }
                });
        }
        Effect::LoadCardDetail { host, generation, source, session_id, cwd, seq } => {
            tasks
                .spawn(async move {
                    use crate::app::app_view::CardDetail;
                    let result_session_id = session_id.clone();
                    let detail = tokio::task::spawn_blocking(move || {
                            let info = xai_grok_shell::session::info::Info {
                                id: acp::SessionId::new(session_id),
                                cwd,
                            };
                            let history_path = xai_grok_shell::session::persistence::session_dir(
                                    &info,
                                )
                                .join("chat_history.jsonl");
                            let first_prompt_preview = extract_first_user_prompt(&info)
                                .unwrap_or_default();
                            let (turn_count, tool_call_count) = count_chat_history_stats(
                                &history_path,
                            );
                            CardDetail {
                                turn_count,
                                tool_call_count,
                                first_prompt_preview,
                            }
                        })
                        .await
                        .unwrap_or(CardDetail {
                            turn_count: 0,
                            tool_call_count: 0,
                            first_prompt_preview: String::new(),
                        });
                    TaskResult::CardDetailLoaded {
                        host,
                        generation,
                        source,
                        session_id: result_session_id,
                        seq,
                        detail,
                    }
                });
        }
        Effect::SendPrompt {
            agent_id,
            session_id,
            text,
            prompt_id,
            skill_token_ranges,
        } => {
            let tx = acp_tx.clone();
            let screen_mode = session_flags.screen_mode_label;
            let is_api_key_auth = session_flags.is_api_key_auth;
            tasks
                .spawn(async move {
                    ulog::info(
                        "prompt.acp_send.start",
                        Some(&session_id.0),
                        Some(
                            serde_json::json!({
                        "kind": "text",
                        "len": text.len(),
                        "prompt_id": prompt_id,
                    }),
                        ),
                    );
                    let send_start = std::time::Instant::now();
                    let prompt = vec![plain_prompt_content_block(text, &skill_token_ranges)];
                    let req = acp::PromptRequest::new(session_id.clone(), prompt)
                        .meta(
                            prompt_request_meta(&prompt_id, screen_mode)
                                .as_object()
                                .cloned(),
                        );
                    let result = acp_send(req, &tx).await;
                    let send_elapsed_ms = send_start.elapsed().as_millis() as u64;
                    ulog::info(
                        "prompt.acp_send.done",
                        Some(&session_id.0),
                        Some(
                            serde_json::json!({
                        "kind": "text",
                        "elapsed_ms": send_elapsed_ms,
                        "ok": result.is_ok(),
                        "prompt_id": prompt_id,
                    }),
                        ),
                    );
                    log_prompt_result(&session_id, &result);
                    let http_status = result
                        .as_ref()
                        .err()
                        .and_then(http_status_from_error);
                    TaskResult::PromptResponse {
                        agent_id,
                        result: result
                            .map_err(|e| format_acp_error(&e, is_api_key_auth)),
                        http_status,
                        prompt_id: Some(prompt_id),
                    }
                });
        }
        Effect::SendPromptBlocks { agent_id, session_id, blocks, prompt_id }
        | Effect::SendPromptNow { agent_id, session_id, blocks, prompt_id } => {
            let send_now = effect_is_send_now;
            let tx = acp_tx.clone();
            let screen_mode = session_flags.screen_mode_label;
            let is_api_key_auth = session_flags.is_api_key_auth;
            tasks
                .spawn(async move {
                    ulog::info(
                        "prompt.acp_send.start",
                        Some(&session_id.0),
                        Some(
                            serde_json::json!({
                        "kind": if send_now { "send_now" } else { "blocks" },
                        "block_count": blocks.len(),
                        "prompt_id": prompt_id,
                    }),
                        ),
                    );
                    let send_start = std::time::Instant::now();
                    let mut meta = prompt_request_meta(&prompt_id, screen_mode);
                    if send_now && let Some(map) = meta.as_object_mut() {
                        map.insert("sendNow".into(), serde_json::Value::Bool(true));
                    }
                    let requeue_blocks = send_now.then(|| blocks.clone());
                    let req = acp::PromptRequest::new(session_id.clone(), blocks)
                        .meta(meta.as_object().cloned());
                    let result = acp_send(req, &tx).await;
                    let send_elapsed_ms = send_start.elapsed().as_millis() as u64;
                    ulog::info(
                        "prompt.acp_send.done",
                        Some(&session_id.0),
                        Some(
                            serde_json::json!({
                        "kind": if send_now { "send_now" } else { "blocks" },
                        "elapsed_ms": send_elapsed_ms,
                        "ok": result.is_ok(),
                        "prompt_id": prompt_id,
                    }),
                        ),
                    );
                    log_prompt_result(&session_id, &result);
                    if let (Some(blocks), Err(e)) = (requeue_blocks, &result) {
                        return TaskResult::SendPromptNowFailed {
                            agent_id,
                            session_id,
                            prompt_id,
                            error: format_acp_error(e, is_api_key_auth),
                            blocks,
                        };
                    }
                    let http_status = result
                        .as_ref()
                        .err()
                        .and_then(http_status_from_error);
                    TaskResult::PromptResponse {
                        agent_id,
                        result: result
                            .map_err(|e| format_acp_error(&e, is_api_key_auth)),
                        http_status,
                        prompt_id: Some(prompt_id),
                    }
                });
        }
        Effect::SendBashCommand { agent_id, session_id, command, prompt_id } => {
            let tx = acp_tx.clone();
            let screen_mode = session_flags.screen_mode_label;
            let is_api_key_auth = session_flags.is_api_key_auth;
            tasks
                .spawn(async move {
                    use xai_grok_shell::extensions::prompt_meta::PromptBlockMeta;
                    ulog::info(
                        "prompt.acp_send.start",
                        Some(&session_id.0),
                        Some(
                            serde_json::json!({
                        "kind": "bash",
                        "len": command.len(),
                        "prompt_id": prompt_id,
                    }),
                        ),
                    );
                    let send_start = std::time::Instant::now();
                    let meta = PromptBlockMeta::bash(&command);
                    let prompt = vec![acp::ContentBlock::Text(
                    acp::TextContent::new(command).meta(
                        serde_json::to_value(&meta)
                            .expect("PromptBlockMeta serializes")
                            .as_object()
                            .cloned(),
                    ),
                )];
                    let req = acp::PromptRequest::new(session_id.clone(), prompt)
                        .meta(
                            prompt_request_meta(&prompt_id, screen_mode)
                                .as_object()
                                .cloned(),
                        );
                    let result = acp_send(req, &tx).await;
                    let send_elapsed_ms = send_start.elapsed().as_millis() as u64;
                    ulog::info(
                        "prompt.acp_send.done",
                        Some(&session_id.0),
                        Some(
                            serde_json::json!({
                        "kind": "bash",
                        "elapsed_ms": send_elapsed_ms,
                        "ok": result.is_ok(),
                        "prompt_id": prompt_id,
                    }),
                        ),
                    );
                    log_prompt_result(&session_id, &result);
                    let http_status = result
                        .as_ref()
                        .err()
                        .and_then(http_status_from_error);
                    TaskResult::PromptResponse {
                        agent_id,
                        result: result
                            .map_err(|e| format_acp_error(&e, is_api_key_auth)),
                        http_status,
                        prompt_id: Some(prompt_id),
                    }
                });
        }
        Effect::CancelTurn {
            session_id,
            cancel_subagents,
            trigger,
            rewind_if_no_output,
            rewind_prompt_id,
        } => {
            let tx = acp_tx.clone();
            let trigger_str = trigger.map(|t| t.as_wire_str());
            tasks
                .spawn(async move {
                    ulog::info(
                        "cancel.acp_send.start",
                        Some(&session_id.0),
                        Some(
                            serde_json::json!({
                        "cancel_subagents": cancel_subagents,
                        "trigger": trigger_str,
                        "rewind_if_no_output": rewind_if_no_output,
                    }),
                        ),
                    );
                    let send_start = std::time::Instant::now();
                    let meta = rewind_order::cancel_meta(
                        cancel_subagents,
                        trigger_str,
                        rewind_if_no_output.then_some(rewind_prompt_id.as_deref()).flatten(),
                    );
                    let req = acp::CancelNotification::new(session_id.clone()).meta(Some(meta));
                    let result = acp_send(req, &tx).await;
                    ulog::info(
                        "cancel.acp_send.done",
                        Some(&session_id.0),
                        Some(
                            serde_json::json!({
                        "ok": result.is_ok(),
                        "elapsed_ms": send_start.elapsed().as_millis() as u64,
                    }),
                        ),
                    );
                    if let Err(e) = result {
                        tracing::warn!("Failed to send cancel notification: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::TogglePlanMode { session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                });
                    let notification = acp::ExtNotification::new(
                        "x.ai/toggle_plan_mode",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize toggle_plan_mode params")
                            .into(),
                    );
                    if let Err(e) = acp_send(notification, &tx).await {
                        tracing::warn!("Failed to send toggle_plan_mode notification: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::QueueRemove { session_id, id, expected_version } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "id": id,
                    "expectedVersion": expected_version,
                });
                    let notification = acp::ExtNotification::new(
                        "x.ai/queue/remove",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize queue/remove params")
                            .into(),
                    );
                    if let Err(e) = acp_send(notification, &tx).await {
                        tracing::warn!("Failed to send queue/remove notification: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::QueueReorder { session_id, ordered_ids } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "orderedIds": ordered_ids,
                });
                    let notification = acp::ExtNotification::new(
                        "x.ai/queue/reorder",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize queue/reorder params")
                            .into(),
                    );
                    if let Err(e) = acp_send(notification, &tx).await {
                        tracing::warn!("Failed to send queue/reorder notification: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::QueueClear { session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                });
                    let notification = acp::ExtNotification::new(
                        "x.ai/queue/clear",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize queue/clear params")
                            .into(),
                    );
                    if let Err(e) = acp_send(notification, &tx).await {
                        tracing::warn!("Failed to send queue/clear notification: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::QueueEdit { session_id, id, new_text } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "id": id,
                    "newText": new_text,
                });
                    let notification = acp::ExtNotification::new(
                        "x.ai/queue/edit",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize queue/edit params")
                            .into(),
                    );
                    if let Err(e) = acp_send(notification, &tx).await {
                        tracing::warn!("Failed to send queue/edit notification: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::QueueHoldEdit { session_id, id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "id": id,
                });
                    let notification = acp::ExtNotification::new(
                        "x.ai/queue/hold_edit",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize queue/hold_edit params")
                            .into(),
                    );
                    if let Err(e) = acp_send(notification, &tx).await {
                        tracing::warn!("Failed to send queue/hold_edit notification: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::QueueReleaseEdit { session_id, id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "id": id,
                });
                    let notification = acp::ExtNotification::new(
                        "x.ai/queue/release_edit",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize queue/release_edit params")
                            .into(),
                    );
                    if let Err(e) = acp_send(notification, &tx).await {
                        tracing::warn!("Failed to send queue/release_edit notification: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::QueueInterject { session_id, id, expected_version, new_text } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let mut params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "id": id,
                    "expectedVersion": expected_version,
                });
                    if let Some(new_text) = new_text {
                        params["newText"] = serde_json::Value::String(new_text);
                    }
                    let notification = acp::ExtNotification::new(
                        "x.ai/queue/interject",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize queue/interject params")
                            .into(),
                    );
                    if let Err(e) = acp_send(notification, &tx).await {
                        tracing::warn!("Failed to send queue/interject notification: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::NotifySwarmMode { session_id, enabled, trigger } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "enabled": enabled,
                    "trigger": trigger,
                });
                let notification = acp::ExtNotification::new(
                    "x.ai/swarm_mode_changed",
                    serde_json::value::to_raw_value(&params)
                        .expect("serialize swarm_mode_changed params")
                        .into(),
                );
                if let Err(e) = acp_send(notification, &tx).await {
                    tracing::warn!("Failed to send swarm_mode_changed notification: {e}");
                }
                TaskResult::CancelComplete
            });
        }
        Effect::SetStartupSessionMode {
            agent_id,
            session_id,
            binding_epoch,
            mode,
            ready,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let result = match set_startup_session_mode(&tx, &session_id, &mode).await {
                    Ok(()) => ready,
                    Err(error) => {
                        // The session already exists. Keep the tab and its held
                        // draft for recovery. An ID-only close could cancel a peer
                        // that has since attached to the same session.
                        let mut error = format!(
                            "Couldn't set startup session mode for {session_id}: {}. Resume it with `open-grok --permission-mode {} --resume {session_id}`.",
                            sanitize_user_error(&error.to_string()), mode.as_id()
                        );
                        if let TaskResult::WorktreeSessionCreated { worktree_path, .. } = &*ready {
                            error.push_str(&format!(" Worktree: {}", worktree_path.display()));
                        }
                        Box::new(TaskResult::SessionLoadFailed {
                            agent_id, session_id: session_id.clone(), error,
                        })
                    }
                };
                TaskResult::StartupSessionModeCompleted {
                    agent_id, session_id, binding_epoch, mode, result,
                }
            });
        }
        Effect::SetSessionMode { session_id, mode_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let req = acp::SetSessionModeRequest::new(session_id, mode_id);
                    if let Err(e) = acp_send(req, &tx).await {
                        tracing::warn!("Failed to set session mode: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::SwarmModeThenPrompt {
            session_id,
            agent_id,
            text,
            prompt_id,
            skill_token_ranges,
            enabled,
            trigger,
            rollback_enabled,
        } => {
            let tx = acp_tx.clone();
            let screen_mode = session_flags.screen_mode_label;
            let is_api_key_auth = session_flags.is_api_key_auth;
            tasks.spawn(async move {
                let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "enabled": enabled,
                    "trigger": trigger,
                });
                let notification = acp::ExtNotification::new(
                    "x.ai/swarm_mode_changed",
                    serde_json::value::to_raw_value(&params)
                        .expect("serialize swarm_mode_changed params")
                        .into(),
                );
                if let Err(error) = acp_send(notification, &tx).await {
                    tracing::warn!("Failed to send swarm_mode_changed notification: {error}");
                    return TaskResult::SwarmPromptSetupFailed {
                        agent_id,
                        prompt_id,
                        text,
                        error: format_acp_error(&error, is_api_key_auth),
                        pending_rollback_enabled: None,
                    };
                }
                ulog::info("prompt submitted", Some(&session_id.0), Some(serde_json::json!({ "len": text.len() })));
                let prompt = vec![plain_prompt_content_block(text.clone(), &skill_token_ranges)];
                let req = acp::PromptRequest::new(session_id.clone(), prompt).meta(
                    prompt_request_meta(&prompt_id, screen_mode).as_object().cloned(),
                );
                let result = acp_send(req, &tx).await;
                log_prompt_result(&session_id, &result);
                match result {
                    Ok(response) => TaskResult::PromptResponse {
                        agent_id,
                        result: Ok(response),
                        http_status: None,
                        prompt_id: Some(prompt_id),
                    },
                    Err(error) => {
                        let pending_rollback_enabled = if let Some(rollback_enabled) = rollback_enabled {
                            let rollback_params = serde_json::json!({
                                "sessionId": session_id.0.to_string(),
                                "enabled": rollback_enabled,
                                "trigger": trigger,
                            });
                            let rollback = acp::ExtNotification::new(
                                "x.ai/swarm_mode_changed",
                                serde_json::value::to_raw_value(&rollback_params)
                                    .expect("serialize swarm mode rollback params")
                                    .into(),
                            );
                            if let Err(rollback_error) = acp_send(rollback, &tx).await {
                                tracing::warn!(
                                    "Failed to roll back swarm mode after prompt send failure: {rollback_error}"
                                );
                                (!rollback_enabled).then_some(rollback_enabled)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        TaskResult::SwarmPromptSetupFailed {
                            agent_id,
                            prompt_id,
                            text,
                            error: format_acp_error(&error, is_api_key_auth),
                            pending_rollback_enabled,
                        }
                    }
                }
            });
        }
        Effect::SetModeThenPrompt {
            session_id,
            mode_id,
            agent_id,
            text,
            prompt_id,
            skill_token_ranges,
        } => {
            let tx = acp_tx.clone();
            let screen_mode = session_flags.screen_mode_label;
            let is_api_key_auth = session_flags.is_api_key_auth;
            tasks
                .spawn(async move {
                    let mode_req = acp::SetSessionModeRequest::new(
                        session_id.clone(),
                        mode_id,
                    );
                    if let Err(e) = acp_send(mode_req, &tx).await {
                        tracing::warn!("Failed to set session mode: {e}");
                    }
                    ulog::info(
                        "prompt submitted",
                        Some(&session_id.0),
                        Some(serde_json::json!({"len": text.len()})),
                    );
                    let prompt = vec![plain_prompt_content_block(text, &skill_token_ranges)];
                    let req = acp::PromptRequest::new(session_id.clone(), prompt)
                        .meta(
                            prompt_request_meta(&prompt_id, screen_mode)
                                .as_object()
                                .cloned(),
                        );
                    let result = acp_send(req, &tx).await;
                    log_prompt_result(&session_id, &result);
                    let http_status = result
                        .as_ref()
                        .err()
                        .and_then(http_status_from_error);
                    TaskResult::PromptResponse {
                        agent_id,
                        result: result
                            .map_err(|e| format_acp_error(&e, is_api_key_auth)),
                        http_status,
                        prompt_id: Some(prompt_id),
                    }
                });
        }
        Effect::Compact { agent_id, session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/compact_conversation",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize compact params")
                            .into(),
                    );
                    let result = acp_send(req, &tx).await;
                    TaskResult::CompactComplete {
                        agent_id,
                        result: result
                            .map(|_| ())
                            .map_err(|e| sanitize_user_error(&e.to_string())),
                    }
                });
        }
        Effect::FetchPromptHistory { agent_id, cwd, session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "cwd": cwd.to_string_lossy(),
                    "filter_session_id": session_id,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/prompt_history",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize prompt_history params")
                            .into(),
                    );
                    match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let resp_value: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let prompts = resp_value
                                .get("result")
                                .and_then(|r| r.get("prompts"))
                                .or_else(|| resp_value.get("prompts"))
                                .and_then(|v| v.as_array())
                                .map(|arr| {
                                    arr
                                        .iter()
                                        .filter_map(|v| v.as_str().map(String::from))
                                        .collect::<Vec<String>>()
                                })
                                .unwrap_or_default();
                            TaskResult::PromptHistoryLoaded {
                                agent_id,
                                prompts,
                            }
                        }
                        Err(e) => {
                            tracing::warn!("Failed to fetch prompt history: {e}");
                            TaskResult::PromptHistoryLoaded {
                                agent_id,
                                prompts: Vec::new(),
                            }
                        }
                    }
                });
        }
        Effect::KillBgTask {
            session_id,
            task_id,
            source,
        } => {
            let tx = acp_tx.clone();
            let sid = session_id.0.to_string();
            tasks
                .spawn(async move {
                    let params = xai_grok_shell::extensions::task::KillTaskRequest {
                        session_id: sid.clone(),
                        task_id: task_id.clone(),
                        source,
                    };
                    let req = acp::ExtRequest::new(
                        "x.ai/task/kill",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize kill params")
                            .into(),
                    );
                    match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let outcome = parse_kill_outcome(resp.0.get());
                            TaskResult::BgTaskKilled {
                                session_id: sid,
                                task_id,
                                outcome,
                            }
                        }
                        Err(e) => {
                            TaskResult::BgTaskKillFailed {
                                session_id: sid,
                                task_id,
                                error: sanitize_user_error(&e.to_string()),
                            }
                        }
                    }
                });
        }
        Effect::KillSubagent { session_id, subagent_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "subagentId": &subagent_id,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/subagent/cancel",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize cancel params")
                            .into(),
                    );
                    let outcome = match acp_send(req, &tx).await {
                        Ok(resp) => parse_subagent_kill_outcome(resp.0.get()),
                        Err(e) => {
                            tracing::warn!("Failed to cancel subagent: {e}");
                            SubagentKillOutcome::RpcFailed
                        }
                    };
                    TaskResult::KillSubagentComplete {
                        session_id,
                        subagent_id,
                        outcome,
                    }
                });
        }
        Effect::DeleteScheduledTask { session_id, task_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "taskId": task_id,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/scheduler/delete",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize scheduler delete params")
                            .into(),
                    );
                    if let Err(e) = acp_send(req, &tx).await {
                        tracing::warn!(task_id, "Failed to delete scheduled task: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::DemoteToBackground { session_id, tool_call_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "terminalId": tool_call_id,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/terminal/background",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize background params")
                            .into(),
                    );
                    if let Err(e) = acp_send(req, &tx).await {
                        tracing::warn!("Failed to send background request: {e}");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::RebindKimiModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
            effective_endpoint,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort
                    .map(|eff| {
                        use xai_grok_shell::sampling::types::{
                            REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                        };
                        let mut m = acp::Meta::new();
                        m.insert(
                            REASONING_EFFORT_META_KEY.to_string(),
                            reasoning_effort_meta_value(eff),
                        );
                        m
                    });
                let req = acp::SetSessionModelRequest::new(
                        session_id.clone(),
                        model_id.clone(),
                    )
                    .meta(meta);
                let result = acp_send(req, &tx)
                    .await
                    .map(|_| ())
                    .map_err(|error| {
                        use xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError;
                        if let Some(typed) =
                            ModelSwitchIncompatibleAgentError::from_acp_error(&error)
                        {
                            SwitchModelError::IncompatibleAgent {
                                error: typed,
                                prev_model_id: None,
                            }
                        } else {
                            SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                        }
                    });
                TaskResult::KimiModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    effective_endpoint,
                    result,
                }
            });
        }
        Effect::RebindFireworksModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort
                    .map(|eff| {
                        use xai_grok_shell::sampling::types::{
                            REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                        };
                        let mut m = acp::Meta::new();
                        m.insert(
                            REASONING_EFFORT_META_KEY.to_string(),
                            reasoning_effort_meta_value(eff),
                        );
                        m
                    });
                let req = acp::SetSessionModelRequest::new(
                        session_id.clone(),
                        model_id.clone(),
                    )
                    .meta(meta);
                let result = acp_send(req, &tx)
                    .await
                    .map(|_| ())
                    .map_err(|error| {
                        use xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError;
                        if let Some(typed) =
                            ModelSwitchIncompatibleAgentError::from_acp_error(&error)
                        {
                            SwitchModelError::IncompatibleAgent {
                                error: typed,
                                prev_model_id: None,
                            }
                        } else {
                            SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                        }
                    });
                TaskResult::FireworksModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    result,
                }
            });
        }
        Effect::RebindDeepSeekModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort.map(|eff| {
                    use xai_grok_shell::sampling::types::{
                        REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                    };
                    let mut metadata = acp::Meta::new();
                    metadata.insert(
                        REASONING_EFFORT_META_KEY.to_string(),
                        reasoning_effort_meta_value(eff),
                    );
                    metadata
                });
                let request = acp::SetSessionModelRequest::new(
                    session_id.clone(),
                    model_id.clone(),
                )
                .meta(meta);
                let result = acp_send(request, &tx).await.map(|_| ()).map_err(|error| {
                    use xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError;
                    if let Some(typed) = ModelSwitchIncompatibleAgentError::from_acp_error(&error) {
                        SwitchModelError::IncompatibleAgent {
                            error: typed,
                            prev_model_id: None,
                        }
                    } else {
                        SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                    }
                });
                TaskResult::DeepSeekModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    result,
                }
            });
        }
        Effect::RebindMetaModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort.map(|eff| {
                    use xai_grok_shell::sampling::types::{
                        REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                    };
                    let mut metadata = acp::Meta::new();
                    metadata.insert(
                        REASONING_EFFORT_META_KEY.to_string(),
                        reasoning_effort_meta_value(eff),
                    );
                    metadata
                });
                let request = acp::SetSessionModelRequest::new(
                    session_id.clone(),
                    model_id.clone(),
                )
                .meta(meta);
                let result = acp_send(request, &tx).await.map(|_| ()).map_err(|error| {
                    use xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError;
                    if let Some(typed) = ModelSwitchIncompatibleAgentError::from_acp_error(&error) {
                        SwitchModelError::IncompatibleAgent {
                            error: typed,
                            prev_model_id: None,
                        }
                    } else {
                        SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                    }
                });
                TaskResult::MetaModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    result,
                }
            });
        }
        Effect::RebindOpenCodeGoModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort.map(|eff| {
                    use xai_grok_shell::sampling::types::{
                        REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                    };
                    let mut meta = acp::Meta::new();
                    meta.insert(
                        REASONING_EFFORT_META_KEY.to_string(),
                        reasoning_effort_meta_value(eff),
                    );
                    meta
                });
                let request =
                    acp::SetSessionModelRequest::new(session_id.clone(), model_id.clone()).meta(meta);
                let result = acp_send(request, &tx)
                    .await
                    .map(|_| ())
                    .map_err(|error| {
                        if let Some(typed) = xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError::from_acp_error(&error)
                        {
                            SwitchModelError::IncompatibleAgent {
                                error: typed,
                                prev_model_id: None,
                            }
                        } else {
                            SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                        }
                    });
                TaskResult::OpenCodeGoModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    result,
                }
            });
        }
        Effect::RebindOpenRouterModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort.map(|eff| {
                    use xai_grok_shell::sampling::types::{
                        REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                    };
                    let mut meta = acp::Meta::new();
                    meta.insert(
                        REASONING_EFFORT_META_KEY.to_string(),
                        reasoning_effort_meta_value(eff),
                    );
                    meta
                });
                let request =
                    acp::SetSessionModelRequest::new(session_id.clone(), model_id.clone()).meta(meta);
                let result = acp_send(request, &tx)
                    .await
                    .map(|_| ())
                    .map_err(|error| {
                        if let Some(typed) = xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError::from_acp_error(&error)
                        {
                            SwitchModelError::IncompatibleAgent {
                                error: typed,
                                prev_model_id: None,
                            }
                        } else {
                            SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                        }
                    });
                TaskResult::OpenRouterModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    result,
                }
            });
        }
        Effect::RebindWaferModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort.map(|eff| {
                    use xai_grok_shell::sampling::types::{
                        REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                    };
                    let mut metadata = acp::Meta::new();
                    metadata.insert(
                        REASONING_EFFORT_META_KEY.to_string(),
                        reasoning_effort_meta_value(eff),
                    );
                    metadata
                });
                let request =
                    acp::SetSessionModelRequest::new(session_id.clone(), model_id.clone())
                        .meta(meta);
                let result = acp_send(request, &tx).await.map(|_| ()).map_err(|error| {
                    if let Some(typed) =
                        xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError::from_acp_error(&error)
                    {
                        SwitchModelError::IncompatibleAgent {
                            error: typed,
                            prev_model_id: None,
                        }
                    } else {
                        SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                    }
                });
                TaskResult::WaferModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    result,
                }
            });
        }
        Effect::RebindRuninfraModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort.map(|eff| {
                    use xai_grok_shell::sampling::types::{
                        REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                    };
                    let mut metadata = acp::Meta::new();
                    metadata.insert(
                        REASONING_EFFORT_META_KEY.to_string(),
                        reasoning_effort_meta_value(eff),
                    );
                    metadata
                });
                let request =
                    acp::SetSessionModelRequest::new(session_id.clone(), model_id.clone())
                        .meta(meta);
                let result = acp_send(request, &tx).await.map(|_| ()).map_err(|error| {
                    if let Some(typed) =
                        xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError::from_acp_error(&error)
                    {
                        SwitchModelError::IncompatibleAgent {
                            error: typed,
                            prev_model_id: None,
                        }
                    } else {
                        SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                    }
                });
                TaskResult::RuninfraModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    result,
                }
            });
        }
        Effect::RebindGeminiModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort.map(|eff| {
                    use xai_grok_shell::sampling::types::{
                        REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                    };
                    let mut metadata = acp::Meta::new();
                    metadata.insert(
                        REASONING_EFFORT_META_KEY.to_string(),
                        reasoning_effort_meta_value(eff),
                    );
                    metadata
                });
                let request =
                    acp::SetSessionModelRequest::new(session_id.clone(), model_id.clone())
                        .meta(meta);
                let result = acp_send(request, &tx).await.map(|_| ()).map_err(|error| {
                    if let Some(typed) =
                        xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError::from_acp_error(&error)
                    {
                        SwitchModelError::IncompatibleAgent {
                            error: typed,
                            prev_model_id: None,
                        }
                    } else {
                        SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                    }
                });
                TaskResult::GeminiModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    result,
                }
            });
        }
        Effect::RebindZaiModel {
            agent_id,
            session_id,
            model_id,
            effort,
            generation,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let meta = effort.map(|eff| {
                    use xai_grok_shell::sampling::types::{
                        REASONING_EFFORT_META_KEY, reasoning_effort_meta_value,
                    };
                    let mut metadata = acp::Meta::new();
                    metadata.insert(
                        REASONING_EFFORT_META_KEY.to_string(),
                        reasoning_effort_meta_value(eff),
                    );
                    metadata
                });
                let request =
                    acp::SetSessionModelRequest::new(session_id.clone(), model_id.clone())
                        .meta(meta);
                let result = acp_send(request, &tx).await.map(|_| ()).map_err(|error| {
                    if let Some(typed) =
                        xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError::from_acp_error(&error)
                    {
                        SwitchModelError::IncompatibleAgent {
                            error: typed,
                            prev_model_id: None,
                        }
                    } else {
                        SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                    }
                });
                TaskResult::ZaiModelRebindComplete {
                    agent_id,
                    session_id,
                    model_id,
                    effort,
                    generation,
                    result,
                }
            });
        }
        Effect::SwitchModel {
            agent_id,
            session_id,
            model_id,
            effort,
            service_tier,
            prev_model_id,
        } => {
            let tx = acp_tx.clone();
            let (mut ticket, request_id) = model_switch_ticket(&session_id);
            tasks
                .spawn(async move {
                    ticket.wait_turn().await;
                    let _ticket = ticket;
                    use xai_grok_shell::sampling::types::{
                        REASONING_EFFORT_META_KEY, SERVICE_TIER_META_KEY,
                        reasoning_effort_meta_value, service_tier_meta_value,
                    };
                    let mut meta = acp::Meta::new();
                    if let Some(eff) = effort {
                        meta.insert(
                            REASONING_EFFORT_META_KEY.to_string(),
                            reasoning_effort_meta_value(eff),
                        );
                    }
                    if let Some(tier_selection) = service_tier.as_ref() {
                        meta.insert(
                            SERVICE_TIER_META_KEY.to_string(),
                            service_tier_meta_value(tier_selection.as_deref()),
                        );
                    }
                    let meta = (!meta.is_empty()).then_some(meta);
                    let req =
                        acp::SetSessionModelRequest::new(session_id.clone(), model_id.clone())
                            .meta(meta);
                    let result = acp_send(req, &tx)
                        .await
                        .map(|_| ())
                        .map_err(|e| {
                            use xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError;
                            if let Some(typed) = ModelSwitchIncompatibleAgentError::from_acp_error(
                                &e,
                            ) {
                                SwitchModelError::IncompatibleAgent {
                                    error: typed,
                                    prev_model_id: prev_model_id.clone(),
                                }
                            } else {
                                SwitchModelError::Other(sanitize_user_error(&e.to_string()))
                            }
                        });
                    TaskResult::SwitchModelComplete {
                        agent_id,
                        session_id: Some(session_id),
                        request_id,
                        model_id,
                        effort,
                        service_tier,
                        result,
                        prev_model_id,
                    }
                });
        }
        Effect::SwitchModelWithWindow { agent_id, request_id, session_id, model_id, source_model_id, effort, window } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                use xai_grok_shell::sampling::types::{
                    CONTEXT_WINDOW_META_KEY, REASONING_EFFORT_META_KEY,
                    context_window_meta_value, reasoning_effort_meta_value,
                };
                let mut meta = acp::Meta::new();
                meta.insert(CONTEXT_WINDOW_META_KEY.to_owned(), context_window_meta_value(window));
                if let Some(effort) = effort {
                    meta.insert(REASONING_EFFORT_META_KEY.to_owned(), reasoning_effort_meta_value(effort));
                }
                let req = acp::SetSessionModelRequest::new(session_id.clone(), model_id.clone()).meta(Some(meta));
                let result = acp_send(req, &tx).await.map(|_| ()).map_err(|error| {
                    if xai_grok_shell::agent::config::ModelSwitchIncompatibleAgentError::from_acp_error(&error).is_some() {
                        SwitchModelError::Other("This model needs a new session. Switch to it first, then select the context window.".into())
                    } else {
                        SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                    }
                });
                TaskResult::ModelWindowSwitchComplete { agent_id, request_id, session_id, model_id, source_model_id, effort, window, result }
            });
        }
        Effect::SwitchContextWindow { agent_id, request_id, session_id, model_id, effort, window } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                use xai_grok_shell::sampling::types::{
                    CONTEXT_WINDOW_META_KEY, REASONING_EFFORT_META_KEY,
                    context_window_meta_value, reasoning_effort_meta_value,
                };
                let mut meta = acp::Meta::new();
                meta.insert(CONTEXT_WINDOW_META_KEY.to_owned(), context_window_meta_value(window));
                if let Some(effort) = effort {
                    meta.insert(REASONING_EFFORT_META_KEY.to_owned(), reasoning_effort_meta_value(effort));
                }
                let req = acp::SetSessionModelRequest::new(session_id.clone(), model_id.clone()).meta(Some(meta));
                let result = acp_send(req, &tx).await.map(|_| ()).map_err(|error| {
                    SwitchModelError::Other(sanitize_user_error(&error.to_string()))
                });
                TaskResult::ContextWindowComplete { agent_id, request_id, session_id, model_id, effort, window, result }
            });
        }
        Effect::ProbeClipboardAttachment { ctx, change_count } => {
            tasks
                .spawn(async move {
                    let probe_target = ctx.target.clone();
                    let probe_text = ctx.source.text().map(str::to_owned);
                    let probe_bracketed = ctx.source.is_bracketed();
                    let probe = tokio::task::spawn_blocking(move || {
                        if change_count.is_some()
                            && crate::clipboard::clipboard_change_count() != change_count
                        {
                            return (ProbedAttachment::ProbeDropped, None);
                        }
                        if probe_bracketed
                            && crate::terminal::terminal_context()
                                .brand
                                .delivers_ime_as_bracketed_paste()
                        {
                            match crate::clipboard::bracketed_payload_came_from_clipboard_result(
                                probe_text.as_deref().unwrap_or(""),
                            ) {
                                Ok(true) => {}
                                Ok(false) => return (ProbedAttachment::ProbeDropped, None),
                                Err(_) => return (ProbedAttachment::ProbeFailed, None),
                            }
                        }
                        let (image_data, file_urls) = match crate::clipboard::system_clipboard_probe_attachments(
                            probe_text.as_deref(),
                        ) {
                            Ok(probe) => probe,
                            Err(_) => return (ProbedAttachment::ProbeFailed, None),
                        };
                        let image = match image_data {
                            Some(data) => {
                                let mut pasted = crate::prompt_images::from_clipboard_data(
                                    &data,
                                );
                                pasted.prepare_preview_blocking();
                                match &probe_target {
                                    ClipboardPasteTarget::AgentPrompt {
                                        images_dir: Some(dir),
                                        ..
                                    } => {
                                        match crate::prompt_images::persist_to_session(
                                            &mut pasted,
                                            dir,
                                        ) {
                                            Ok(()) => ProbedAttachment::Image(pasted),
                                            Err(e) => ProbedAttachment::PersistFailed(e.to_string()),
                                        }
                                    }
                                    ClipboardPasteTarget::AgentPrompt {
                                        images_dir: None,
                                        ..
                                    } => ProbedAttachment::Image(pasted),
                                    ClipboardPasteTarget::DashboardDispatch
                                    | ClipboardPasteTarget::DashboardPeek { .. } => {
                                        ProbedAttachment::Image(pasted)
                                    }
                                }
                            }
                            None => ProbedAttachment::NoRaster,
                        };
                        (image, file_urls)
                    });
                    let (image, file_urls) = match tokio::time::timeout(
                            std::time::Duration::from_secs(CLIPBOARD_PROBE_TIMEOUT_SECS),
                            probe,
                        )
                        .await
                    {
                        Ok(Ok(pair)) => pair,
                        Ok(Err(e)) => {
                            tracing::warn!(error = %e, "clipboard attachment probe task failed");
                            (ProbedAttachment::ProbeFailed, None)
                        }
                        Err(_elapsed) => {
                            tracing::warn!("clipboard attachment probe timed out");
                            (ProbedAttachment::ProbeFailed, None)
                        }
                    };
                    TaskResult::ClipboardAttachmentProbed {
                        ctx,
                        image,
                        file_urls,
                    }
                });
        }
        Effect::PreparePromptImagePreview { preparation } => {
            tasks
                .spawn(async move {
                    let preview = preparation.preview();
                    if tokio::task::spawn_blocking(move || preparation.run())
                        .await
                        .is_err()
                    {
                        preview.mark_failed();
                    }
                    TaskResult::PromptImagePreviewPrepared
                });
        }
        Effect::PlanDoctorFix { target, report, terminal, request } => {
            tasks
                .spawn(async move {
                    let result = tokio::task::spawn_blocking(move || match request {
                            crate::slash::command::DoctorRequest::ListFixes => {
                                Ok(
                                    actions::DoctorPlanningOutcome::Listing(
                                        crate::diagnostics::format_applicable_automatic_fixes(
                                            &report,
                                            &terminal,
                                        ),
                                    ),
                                )
                            }
                            crate::slash::command::DoctorRequest::Fix(id) => {
                                match crate::diagnostics::select_fix_plan(
                                    id,
                                    &report,
                                    &terminal,
                                ) {
                                    Ok(Some(plan)) => {
                                        Ok(actions::DoctorPlanningOutcome::Plan(Box::new(plan)))
                                    }
                                    Ok(None) => {
                                        Ok(
                                            actions::DoctorPlanningOutcome::RunLocally(
                                                crate::diagnostics::human_fix_command(id)
                                                    .unwrap_or_else(|| id.to_string()),
                                            ),
                                        )
                                    }
                                    Err(error) => Err(error.to_string()),
                                }
                            }
                            crate::slash::command::DoctorRequest::Report => {
                                unreachable!("report does not enter the planning effect")
                            }
                        })
                        .await
                        .map_err(|error| format!("Could not prepare the fix: {error}"))
                        .and_then(|result| result);
                    TaskResult::DoctorFixPlanned {
                        target,
                        result,
                    }
                });
        }
        Effect::ApplyDoctorFix { target, plan } => {
            tasks
                .spawn(async move {
                    let result = tokio::task::spawn_blocking(move || crate::diagnostics::apply_fix(
                            *plan,
                        ))
                        .await
                        .map_err(|error| format!("Could not apply the fix: {error}"))
                        .and_then(|result| result.map_err(|error| error.to_string()));
                    TaskResult::DoctorFixApplied {
                        target,
                        result,
                    }
                });
        }
        Effect::ExportConversationToFile {
            agent_id,
            path,
            content,
        } => {
            tasks.spawn(async move {
                let (expanded, result) = tokio::task::spawn_blocking(move || {
                    let expanded = std::path::PathBuf::from(
                        shellexpand::tilde(&path.to_string_lossy()).as_ref(),
                    );
                    if let Some(parent) = expanded.parent()
                        && let Err(e) = std::fs::create_dir_all(parent)
                    {
                        return (expanded, Err(format!("Failed to create directory: {e}")));
                    }
                    let res = std::fs::write(&expanded, &content)
                        .map_err(|e| format!("Failed to write file: {e}"));
                    (expanded, res)
                })
                .await
                .unwrap_or_else(|e| {
                    (
                        std::path::PathBuf::new(),
                        Err(format!("Failed to write file: {e}")),
                    )
                });
                TaskResult::ConversationExported {
                    agent_id,
                    path: expanded,
                    result,
                }
            });
        }
        Effect::WriteCopyFile {
            agent_id,
            path,
            text,
            stats,
        } => {
            tasks.spawn(async move {
                let result = tokio::task::spawn_blocking(move || {
                    crate::clipboard::write_text_to_copy_file(&text, &path)
                        .map_err(|e| e.to_string())
                })
                .await
                .unwrap_or_else(|e| Err(e.to_string()));
                TaskResult::CopyFileWritten {
                    agent_id,
                    stats,
                    result,
                }
            });
        }
        Effect::CopyTextToClipboard { target, text } => {
            tasks.spawn(async move {
                let delivery = tokio::task::spawn_blocking(move || {
                    crate::clipboard::copy_text_or_file(&text)
                })
                .await
                .unwrap_or_else(|e| crate::clipboard::CopyDelivery::Failed {
                    clipboard: crate::clipboard::CopyResult {
                        message: "Copy failed",
                        message_lead: "Copy failed",
                        ticks: 60,
                        delivery: crate::clipboard::ClipboardDelivery::Failed,
                    },
                    file_error: std::io::Error::other(format!("copy task failed: {e}")),
                });
                TaskResult::TextCopiedToClipboard { target, delivery }
            });
        }
        Effect::CopyAuthUrlToClipboard { url } => {
            tasks.spawn(async move {
                let delivery = tokio::task::spawn_blocking(move || {
                    crate::clipboard::SystemClipboard::try_set(&url)
                })
                .await
                .unwrap_or(crate::clipboard::ClipboardDelivery::Failed);
                TaskResult::AuthUrlCopiedToClipboard { delivery }
            });
        }
        Effect::WriteTranscriptTempFile { agent_id, content } => {
            tasks.spawn(async move {
                let result = tokio::task::spawn_blocking(move || {
                    let path = std::env::temp_dir()
                        .join(format!("grok-transcript-{}.md", uuid::Uuid::new_v4()));
                    std::fs::write(&path, content)
                        .map(|()| path)
                        .map_err(|e| e.to_string())
                })
                .await
                .unwrap_or_else(|e| Err(e.to_string()));
                TaskResult::TranscriptTempFileWritten { agent_id, result }
            });
        }
        Effect::WriteInputLogDump {
            agent_id,
            session_id,
            entry_count,
            time_span_ms,
            timestamp,
            json,
        } => {
            tasks.spawn(async move {
                let result = tokio::task::spawn_blocking(move || {
                    let grok_home = xai_grok_tools::util::grok_home::grok_home();
                    let logs_dir = grok_home.join("logs");
                    let _ = std::fs::create_dir_all(&logs_dir);
                    let path = logs_dir.join(format!("input-debug-{timestamp}.json"));
                    std::fs::write(&path, json)
                        .map(|()| path)
                        .map_err(|e| e.to_string())
                })
                .await
                .unwrap_or_else(|e| Err(e.to_string()));
                TaskResult::InputLogDumped {
                    agent_id,
                    session_id,
                    entry_count,
                    time_span_ms,
                    result,
                }
            });
        }
        Effect::RequestWrapHostClipboardImage {
            target,
            primary_hint_eligible,
            completion,
        } => {
            tasks.spawn(async move {
                let emitted = tokio::task::spawn_blocking(move || {
                    crate::wrap_clipboard_image::maybe_request_wrap_host_image(None, None, None)
                })
                .await
                .unwrap_or(false);
                TaskResult::WrapHostClipboardImageRequested {
                    target,
                    primary_hint_eligible,
                    completion,
                    emitted,
                }
            });
        }
        Effect::LoadPlanPreview {
            agent_id,
            plan_path,
        } => {
            tasks.spawn(async move {
                let content = tokio::task::spawn_blocking(move || {
                    std::fs::read_to_string(&plan_path)
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                })
                .await
                .ok()
                .flatten();
                TaskResult::PlanPreviewLoaded { agent_id, content }
            });
        }
        Effect::RefreshDiskSettingsSnapshot => {
            tasks.spawn(async move {
                let snapshot = tokio::task::spawn_blocking(
                    crate::app::dispatch::settings::disk_cache::load_disk_settings_snapshot_from_disk,
                )
                .await
                .unwrap_or_default();
                TaskResult::DiskSettingsSnapshotLoaded { snapshot }
            });
        }
        Effect::DiscoverMissions { agent_id } => {
            tasks.spawn(async move {
                let missions = tokio::task::spawn_blocking(
                    xai_grok_tools::mission::discover_all_missions,
                )
                .await
                .unwrap_or_default();
                TaskResult::MissionsDiscovered { agent_id, missions }
            });
        }
        Effect::OpenExternalUrl {
            agent_id,
            url,
            fallback_on_unavailable,
        } => {
            tasks.spawn(async move {
                let url_for_task = url.clone();
                let (result, copied_fallback) = tokio::task::spawn_blocking(move || {
                    use crate::app::link_opener::{OpenUrlResult, try_open_url};
                    use crate::terminal::hyperlinks::SchemeFilter;
                    let result = try_open_url(&url_for_task, SchemeFilter::Standard);
                    let copied = if fallback_on_unavailable
                        && result == OpenUrlResult::BrowserUnavailable
                    {
                        crate::clipboard::SystemClipboard::try_set(&url_for_task).reported_success()
                    } else {
                        false
                    };
                    (result, copied)
                })
                .await
                .unwrap_or((
                    crate::app::link_opener::OpenUrlResult::BrowserUnavailable,
                    false,
                ));
                TaskResult::ExternalUrlOpened {
                    agent_id,
                    url,
                    result,
                    copied_fallback,
                    fallback_on_unavailable,
                }
            });
        }
        Effect::OpenLocalPath { path } => {
            tasks.spawn(async move {
                let opened = tokio::task::spawn_blocking(move || {
                    crate::app::link_opener::open_path(&path)
                })
                .await
                .unwrap_or(false);
                TaskResult::LocalPathOpened { opened }
            });
        }
        Effect::SetMouseCapture { enable } => {
            xai_grok_shell::util::with_locked_stderr(|stderr| {
                let _ = if enable {
                    crossterm::execute!(stderr, crossterm::event::EnableMouseCapture)
                } else {
                    crossterm::execute!(stderr, crossterm::event::DisableMouseCapture)
                };
            });
            // On legacy conhost, DisableMouseCapture restores the *pre-capture* stdin
            // mode, which may itself have QuickEdit off (per-window profile or a
            // stale mode from a crashed run) — assert it so "mouse off" actually
            // hands the terminal native drag-select, the whole point of the toggle.
            #[cfg(windows)]
            if !enable {
                crate::app::win_native_selection::enable_native_selection();
            }
        }
        Effect::FetchChangelog => {
            tasks
                .spawn(async move {
                    let changelog = tokio::task::spawn_blocking(|| {
                            xai_grok_shell::util::changelog::ChangelogManager::new()
                                .fetch()
                        })
                        .await
                        .unwrap_or_else(|e| {
                            tracing::warn!(error = %e, "changelog fetch task failed");
                            xai_grok_shell::util::changelog::Changelog {
                                markdown: None,
                                entries: None,
                            }
                        });
                    TaskResult::ChangelogFetched {
                        markdown: changelog.markdown,
                        entries: changelog.entries.unwrap_or_default(),
                    }
                });
        }
        Effect::PersistAnnouncementsHidden { hidden_ids } => {
            tasks
                .spawn(async move {
                    xai_grok_announcements::write_hidden_announcement_ids(&hidden_ids)
                        .await;
                    TaskResult::AnnouncementsHiddenPersisted {
                        result: Ok(()),
                    }
                });
        }
        Effect::PersistPrivacyBannerAcked { acked_at } => {
            tasks
                .spawn(async move {
                    if let Err(e) = xai_grok_shell::util::config::set_privacy_banner_acked(
                            acked_at,
                        )
                        .await
                    {
                        tracing::warn!(error = %e, "failed to persist privacy_banner_acked");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::PersistMemoryFullscreen { fullscreen } => {
            persist_hint(
                tasks,
                "memory_modal_fullscreen",
                fullscreen,
                "memory fullscreen",
            );
        }
        Effect::PersistDashboard(persisted) => {
            tasks
                .spawn(async move {
                    let result = tokio::task::spawn_blocking(move || {
                            if let Err(e) = crate::views::dashboard::state::write_persisted(
                                &persisted,
                            ) {
                                tracing::warn!(error = %e, "failed to persist dashboard config");
                            }
                        })
                        .await;
                    if let Err(e) = result {
                        tracing::warn!(error = %e, "failed to persist dashboard: join error");
                    }
                    TaskResult::CancelComplete
                });
        }
        Effect::PersistWorktreeMode { mode, config_key } => {
            debug_assert!(
                config_key == "fork_worktree_mode" || config_key == "new_session_worktree_mode",
                "unexpected worktree config_key: {config_key}"
            );
            persist_hint(tasks, config_key, mode.as_config_str(), "worktree mode");
        }
        Effect::PersistPreferredModel { model_id, reasoning_effort } => {
            let model_id_str = model_id.0.to_string();
            tasks
                .spawn(async move {
                    let result = xai_grok_shell::util::config::persist_models_default(
                            Some(model_id_str),
                            reasoning_effort,
                        )
                        .await
                        .map_err(|e| e.to_string());
                    if let Err(ref e) = result {
                        tracing::warn!("failed to save default model preference: {e}");
                    }
                    TaskResult::PreferredModelPersisted {
                        result,
                    }
                });
        }
        Effect::PersistPermissionMode { canonical, session_id, persist } => {
            let tx = acp_tx.clone();
            let (mut ticket, generation) = persist_setting_ticket("permission_mode");
            tasks.spawn(async move {
                ticket.wait_turn().await;
                let _ticket = ticket;
                match persist_permission_mode_and_notify(
                    canonical,
                    session_id,
                    persist,
                    tx,
                )
                .await
                {
                    TaskResult::SettingPersistFailed {
                        key,
                        rollback_value,
                        error,
                        ..
                    } => {
                        if !is_latest_setting_persist_generation(key, generation) {
                            TaskResult::SettingPersistFailedBestEffort { key, error }
                        } else {
                            TaskResult::SettingPersistFailed {
                                key,
                                rollback_value,
                                error,
                                generation,
                            }
                        }
                    }
                    other => other,
                }
            });
        }
        Effect::PersistSetting { key, value, rollback_value } => {
            let (mut ticket, generation) = persist_setting_ticket(key);
            tasks.spawn(async move {
                ticket.wait_turn().await;
                let _ticket = ticket;
                match persist_setting(key, value.clone()).await {
                    Ok(()) => TaskResult::SettingPersisted { key, value },
                    Err(error) => {
                        if !is_latest_setting_persist_generation(key, generation) {
                            TaskResult::SettingPersistFailedBestEffort { key, error }
                        } else {
                            TaskResult::SettingPersistFailed {
                                key,
                                rollback_value,
                                error,
                                generation,
                            }
                        }
                    }
                }
            });
        }
        Effect::PersistFeatureOverride { feature, saved } => {
            tasks
                .spawn(async move {
                    let result = xai_grok_shell::util::config::set_feature_override(
                            feature,
                            saved,
                        )
                        .await
                        .map(|()| saved)
                        .map_err(|e| e.to_string());
                    TaskResult::FeatureOverridePersisted {
                        feature,
                        result,
                    }
                });
        }
        Effect::Authenticate {
            request_seq,
            method_id,
            use_oauth,
            force_interactive,
        } => {
            let tx = acp_tx.clone();
            let abort_handle = tasks
                .spawn(async move {
                    send_authenticate(
                            &tx,
                            request_seq,
                            method_id,
                            use_oauth,
                            force_interactive,
                        )
                        .await
                });
            meta.auth_abort_handle = Some((request_seq, abort_handle));
        }
        Effect::PollAuthUrl { request_seq } => {
            let tx = acp_tx.clone();
            let abort_handle = tasks
                .spawn(async move {
                    let mut auth_url: Option<String> = None;
                    let mut external = false;
                    let mut mode: Option<String> = None;
                    for i in 0..60 {
                        if i > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(50))
                                .await;
                        }
                        let params = serde_json::json!({});
                        let req = acp::ExtRequest::new(
                            "x.ai/auth/get_url",
                            serde_json::value::to_raw_value(&params)
                                .expect("serialize auth_url params")
                                .into(),
                        );
                        if let Ok(resp) = acp_send(req, &tx).await {
                            let v: serde_json::Value = serde_json::from_str(resp.0.get())
                                .unwrap_or_default();
                            external = v
                                .get("external_provider")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            mode = v
                                .get("mode")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string());
                            auth_url = v
                                .get("auth_url")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string());
                        }
                        if auth_url.is_some() {
                            break;
                        }
                    }
                    TaskResult::AuthUrlReady {
                        request_seq,
                        auth_url,
                        external,
                        mode,
                    }
                });
            meta.auth_url_poll_handle = Some((request_seq, abort_handle));
        }
        Effect::SubmitAuthCode { request_seq, code } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({ "code": code });
                    let req = acp::ExtRequest::new(
                        "x.ai/auth/submit_code",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize auth code params")
                            .into(),
                    );
                    match acp_send(req, &tx).await {
                        Ok(_) => {
                            TaskResult::AuthCodeSubmitted {
                                request_seq,
                            }
                        }
                        Err(e) => {
                            let error = e.to_string();
                            ulog::error(
                                "auth failed",
                                None,
                                Some(serde_json::json!({"error": &error})),
                            );
                            TaskResult::AuthFailed {
                                request_seq,
                                error,
                            }
                        }
                    }
                });
        }
        Effect::FetchMcpsList { agent_id, session_id, cache } => {
            let tx = acp_tx.clone();
            let modal_generation =
                crate::app::dispatch::active_extensions_modal_generation(
                    agent_id,
                    &session_id,
                );
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "cache": cache,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/mcp/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize mcp/list params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                crate::views::mcps_modal::McpsListResponse,
                            >(inner.clone())
                                .map(crate::views::mcps_modal::convert_list_response)
                                .map_err(|_| "couldn't load server list".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't load server list: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::McpsListLoaded {
                        agent_id,
                        modal_generation,
                        result,
                    }
                });
        }
        Effect::McpAuthTrigger { agent_id, session_id, server_name } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "session_id": session_id.0.to_string(),
                    "server_name": server_name,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/mcp/auth_trigger",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize mcp/auth_trigger params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let result_obj = wrapper.get("result");
                            let status = result_obj
                                .and_then(|r| r.get("status"))
                                .and_then(|s| s.as_str())
                                .unwrap_or("unknown");
                            if status == "authenticated" {
                                Ok(crate::app::actions::McpAuthTriggerOutcome::Authenticated)
                            } else if status == "setup_required" {
                                let setup = result_obj
                                    .and_then(|result| result.get("setup"))
                                    .cloned()
                                    .and_then(|value| {
                                        serde_json::from_value::<
                                            crate::views::mcps_modal::McpSetupConfig,
                                        >(value)
                                        .ok()
                                    })
                                    .ok_or_else(|| "setup required".to_string());
                                setup.map(
                                    crate::app::actions::McpAuthTriggerOutcome::SetupRequired,
                                )
                            } else {
                                let detail = result_obj
                                    .and_then(|r| r.get("error"))
                                    .and_then(|e| e.as_str())
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| format!("auth status: {status}"));
                                Err(detail)
                            }
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(&format!("authentication failed: {e}")),
                            )
                        }
                    };
                    TaskResult::McpAuthTriggerDone {
                        agent_id,
                        server_name,
                        result,
                    }
                });
        }
        Effect::McpSetupSubmit {
            agent_id,
            session_id,
            server_name,
            values,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "serverName": server_name,
                    "values": values,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/mcp/setup",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize mcp/setup params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value =
                                serde_json::from_str(resp.0.get()).unwrap_or_default();
                            let result_obj = wrapper.get("result");
                            if result_obj
                                .and_then(|result| result.get("ok"))
                                .and_then(|ok| ok.as_bool())
                                .unwrap_or(false)
                            {
                                Ok(())
                            } else {
                                let detail = result_obj
                                    .and_then(|result| result.get("error"))
                                    .and_then(|error| error.as_str())
                                    .map(str::to_owned)
                                    .unwrap_or_else(|| "setup failed".to_string());
                                Err(detail)
                            }
                        }
                        Err(error) => {
                            Err(sanitize_user_error(&format!("setup failed: {error}")))
                        }
                    };
                    TaskResult::McpSetupSubmitDone {
                        agent_id,
                        server_name,
                        result,
                    }
                });
        }
        Effect::FetchHooksList {
            agent_id,
            session_id,
            modal_generation,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/hooks/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize hooks/list params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::HooksListResponse,
                            >(inner.clone())
                                .map_err(|_| "couldn't load hooks".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(&format!("couldn't load hooks: {e}")),
                            )
                        }
                    };
                    TaskResult::HooksListLoaded {
                        agent_id,
                        modal_generation,
                        result,
                    }
                });
        }
        Effect::FetchPluginsList {
            agent_id,
            session_id,
            modal_generation,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/plugins/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize plugins/list params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::PluginsListResponse,
                            >(inner.clone())
                                .map_err(|_| "couldn't load plugins".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(&format!("couldn't load plugins: {e}")),
                            )
                        }
                    };
                    TaskResult::PluginsListLoaded {
                        agent_id,
                        modal_generation,
                        result,
                    }
                });
        }
        Effect::HooksAction { agent_id, session_id, action } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let req_body = xai_hooks_plugins_types::HooksActionRequest {
                        session_id: session_id.0.to_string(),
                        action,
                    };
                    let req = acp::ExtRequest::new(
                        "x.ai/hooks/action",
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize hooks/action params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::ActionOutcome,
                            >(inner.clone())
                                .map_err(|_| "couldn't complete hooks action".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't complete hooks action: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::HooksActionResult {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::PluginsAction { agent_id, session_id, action } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let req_body = xai_hooks_plugins_types::PluginsActionRequest {
                        session_id: session_id.0.to_string(),
                        action,
                    };
                    let req = acp::ExtRequest::new(
                        "x.ai/plugins/action",
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize plugins/action params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::ActionOutcome,
                            >(inner.clone())
                                .map_err(|_| "couldn't complete plugins action".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't complete plugins action: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::PluginsActionResult {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::FetchMarketplaceList {
            agent_id,
            session_id,
            modal_generation,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/marketplace/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize marketplace/list params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::MarketplaceListResponse,
                            >(inner.clone())
                                .map_err(|_| "couldn't load marketplace".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't load marketplace: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::MarketplaceListLoaded {
                        agent_id,
                        modal_generation,
                        result,
                    }
                });
        }
        Effect::FetchPluginCtaCatalog { agent_id, session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/marketplace/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize marketplace/list params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::MarketplaceListResponse,
                            >(inner.clone())
                                .map_err(|_| "couldn't load marketplace".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't load marketplace: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::PluginCtaCatalogLoaded {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::FetchSkillsList { agent_id, session_id, refresh, fetch } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                use xai_grok_shell::extensions::skills::{SKILLS_LIST_METHOD, SkillsListRequest};
                let params = SkillsListRequest { cwd: ".".to_owned(), session_id: Some(session_id.clone()), refresh };
                let req = acp::ExtRequest::new(SKILLS_LIST_METHOD,
                    serde_json::value::to_raw_value(&params).expect("serialize skills/list params").into());
                let result = match acp_send(req, &tx).await {
                    Ok(resp) => crate::acp::skills_listing::parse_reply(resp.0.get()).map_err(|error| {
                        tracing::warn!(%error, "skills list reply did not parse");
                        "couldn't load skills".to_string()
                    }),
                    Err(error) => Err(sanitize_user_error(&format!("couldn't load skills: {error}"))),
                };
                TaskResult::SkillsListLoaded { agent_id, session_id, fetch, result }
            });
        }
        Effect::FetchWorkflowsList { agent_id, session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/workflows/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize workflows/list params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                Vec<crate::views::extensions_modal::WorkflowInfo>,
                            >(inner.get("workflows").cloned().unwrap_or_default())
                                .map_err(|_| "couldn't load workflows".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't load workflows: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::WorkflowsListLoaded {
                        agent_id,
                        session_id,
                        result,
                    }
                });
        }
        Effect::ToggleSkill { agent_id, session_id, fetch, skill_name, enabled } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "name": skill_name,
                    "enabled": enabled,
                    "cwd": ".",
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/skills/toggle",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize skills/toggle params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let parsed = crate::acp::skills_listing::parse_reply(resp.0.get()).map_err(|error| {
                                tracing::warn!(%error, "skills toggle reply did not parse");
                                "couldn't toggle skill".to_string()
                            });
                            if parsed.is_ok() {
                                let refresh = acp::ExtRequest::new(
                                    "x.ai/skills/refresh-baseline",
                                    serde_json::value::to_raw_value(&serde_json::json!({}))
                                        .expect("serialize empty params")
                                        .into(),
                                );
                                let _ = acp_send(refresh, &tx).await;
                            }
                            parsed
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(&format!("couldn't toggle skill: {e}")),
                            )
                        }
                    };
                    TaskResult::SkillsToggleDone {
                        agent_id,
                        session_id,
                        fetch,
                        result,
                    }
                });
        }
        Effect::CheckMarketplaceUpdates { agent_id, session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                });
                    let list_req = acp::ExtRequest::new(
                        "x.ai/marketplace/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize marketplace/list params")
                            .into(),
                    );
                    let outdated = match acp_send(list_req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::MarketplaceListResponse,
                            >(inner.clone())
                                .ok()
                                .map(|r| {
                                    r
                                        .sources
                                        .iter()
                                        .flat_map(|s| {
                                            let source_url = s.source_url_or_path.clone();
                                            s.plugins
                                                .iter()
                                                .filter_map(move |p| {
                                                    if p.install_status == "update_available" {
                                                        Some((
                                                            p.name.clone(),
                                                            p.installed_version.clone().unwrap_or_else(|| "?".into()),
                                                            p.version.clone().unwrap_or_else(|| "?".into()),
                                                            source_url.clone(),
                                                            p.relative_path.clone(),
                                                        ))
                                                    } else {
                                                        None
                                                    }
                                                })
                                        })
                                        .collect::<Vec<_>>()
                                })
                                .unwrap_or_default()
                        }
                        Err(_) => Vec::new(),
                    };
                    if outdated.is_empty() {
                        return TaskResult::MarketplaceUpdatesAvailable {
                            agent_id,
                            updates: Vec::new(),
                        };
                    }
                    let mut succeeded = Vec::new();
                    for (name, old, new, source_url, rel_path) in outdated {
                        let action = xai_hooks_plugins_types::MarketplaceAction::Update {
                            source_url_or_path: source_url.clone(),
                            plugin_relative_path: rel_path.clone(),
                        };
                        let req_body = xai_hooks_plugins_types::MarketplaceActionRequest {
                            session_id: session_id.0.to_string(),
                            action,
                        };
                        let update_req = acp::ExtRequest::new(
                            "x.ai/marketplace/action",
                            serde_json::value::to_raw_value(&req_body)
                                .expect("serialize marketplace/action params")
                                .into(),
                        );
                        let update_succeeded = match acp_send(update_req, &tx).await {
                            Ok(resp) => {
                                let wrapper: serde_json::Value = serde_json::from_str(
                                        resp.0.get(),
                                    )
                                    .unwrap_or_default();
                                let inner = wrapper.get("result").unwrap_or(&wrapper);
                                serde_json::from_value::<
                                    xai_hooks_plugins_types::ActionOutcome,
                                >(inner.clone())
                                    .is_ok_and(|outcome| marketplace_outcome_succeeded(
                                        &outcome,
                                    ))
                            }
                            Err(_) => false,
                        };
                        if update_succeeded {
                            succeeded.push((name, old, new));
                        }
                    }
                    if !succeeded.is_empty() {
                        let notify_params = serde_json::json!({
                        "sessionId": session_id.0.to_string(),
                        "updates": succeeded,
                    });
                        let notify_req = acp::ExtRequest::new(
                            "x.ai/plugins/notify-updates",
                            serde_json::value::to_raw_value(&notify_params)
                                .expect("serialize notify-updates params")
                                .into(),
                        );
                        let _ = acp_send(notify_req, &tx).await;
                    }
                    TaskResult::MarketplaceUpdatesAvailable {
                        agent_id,
                        updates: succeeded,
                    }
                });
        }
        Effect::MarketplaceAction { agent_id, session_id, action } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let req_body = xai_hooks_plugins_types::MarketplaceActionRequest {
                        session_id: session_id.0.to_string(),
                        action,
                    };
                    let req = acp::ExtRequest::new(
                        "x.ai/marketplace/action",
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize marketplace/action params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::ActionOutcome,
                            >(inner.clone())
                                .map_err(|e| {
                                    tracing::debug!("failed to parse marketplace action response: {e}");
                                    "couldn't complete marketplace action".to_string()
                                })
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't complete marketplace action: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::MarketplaceActionResult {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::InstallPluginFromCta {
            agent_id,
            session_id,
            source_url_or_path,
            plugin_relative_path,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let plugin_name = plugin_relative_path
                        .rsplit('/')
                        .next()
                        .unwrap_or(plugin_relative_path.as_str())
                        .to_string();
                    let action = xai_hooks_plugins_types::MarketplaceAction::Install {
                        source_url_or_path,
                        plugin_relative_path,
                    };
                    let req_body = xai_hooks_plugins_types::MarketplaceActionRequest {
                        session_id: session_id.0.to_string(),
                        action,
                    };
                    let req = acp::ExtRequest::new(
                        "x.ai/marketplace/action",
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize marketplace/action params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::ActionOutcome,
                            >(inner.clone())
                                .map_err(|e| {
                                    tracing::debug!("failed to parse marketplace action response: {e}");
                                    "couldn't complete marketplace action".to_string()
                                })
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't complete marketplace action: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::CtaPluginInstallDone {
                        agent_id,
                        plugin_name,
                        result,
                    }
                });
        }
        Effect::ReloadPluginsForCta { agent_id, session_id, plugin_name } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let req_body = xai_hooks_plugins_types::PluginsActionRequest {
                        session_id: session_id.0.to_string(),
                        action: xai_hooks_plugins_types::PluginsAction::Reload,
                    };
                    let req = acp::ExtRequest::new(
                        "x.ai/plugins/action",
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize plugins/action params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            serde_json::from_value::<
                                xai_hooks_plugins_types::ActionOutcome,
                            >(inner.clone())
                                .map_err(|_| "couldn't complete plugins action".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't complete plugins action: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::CtaPluginReloadDone {
                        agent_id,
                        plugin_name,
                        result,
                    }
                });
        }
        Effect::FetchPluginCtaMcps { agent_id, session_id, plugin_name } => {
            let tx = acp_tx.clone();
            tasks.spawn(fetch_plugin_cta_mcps(agent_id, session_id, plugin_name, tx));
        }
        Effect::RetryPluginCtaMcps { agent_id, session_id, plugin_name } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    tokio::time::sleep(
                            std::time::Duration::from_millis(CTA_MCP_RETRY_DELAY_MS),
                        )
                        .await;
                    fetch_plugin_cta_mcps(agent_id, session_id, plugin_name, tx).await
                });
        }
        Effect::DismissCtaInstalled { agent_id, plugin_name } => {
            tasks
                .spawn(async move {
                    tokio::time::sleep(
                            std::time::Duration::from_millis(CTA_INSTALLED_DISMISS_MS),
                        )
                        .await;
                    TaskResult::CtaInstalledDismissTimeout {
                        agent_id,
                        plugin_name,
                    }
                });
        }
        Effect::UpsertMcpServer { agent_id, session_id, name, config } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    #[derive(serde::Serialize)]
                    struct McpUpsertRequest {
                        session_id: String,
                        server_name: String,
                        #[serde(flatten)]
                        config: xai_grok_shell::util::config::McpServerConfig,
                    }
                    let req_body = McpUpsertRequest {
                        session_id: session_id.0.to_string(),
                        server_name: name,
                        config: *config,
                    };
                    let req = acp::ExtRequest::new(
                        "x.ai/mcp/upsert",
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize mcp/upsert params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(_) => Ok(()),
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "couldn't save server config: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::McpToggleDone {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::DeleteMcpServer { agent_id, session_id, server_name } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    #[derive(serde::Serialize)]
                    struct McpDeleteRequest {
                        session_id: String,
                        server_name: String,
                    }
                    let req_body = McpDeleteRequest {
                        session_id: session_id.0.to_string(),
                        server_name,
                    };
                    let req = acp::ExtRequest::new(
                        "x.ai/mcp/delete",
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize mcp/delete params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(_) => Ok(()),
                        Err(e) => {
                            Err(
                                sanitize_user_error(&format!("couldn't delete server: {e}")),
                            )
                        }
                    };
                    TaskResult::McpToggleDone {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::ToggleMcpServer { agent_id, session_id, server_name, enabled } => {
            let tx = acp_tx.clone();
            let is_api_key_auth = session_flags.is_api_key_auth;
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "session_id": session_id.0.to_string(),
                    "server_name": server_name,
                    "enabled": enabled,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/mcp/toggle",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize mcp/toggle params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(_) => Ok(()),
                        Err(e) => Err(format_acp_error(&e, is_api_key_auth)),
                    };
                    TaskResult::McpToggleDone {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::ToggleMcpTool {
            agent_id,
            session_id,
            server_name,
            tool_name,
            enabled,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "session_id": session_id.0.to_string(),
                    "server_name": server_name,
                    "tool_name": tool_name,
                    "enabled": enabled,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/mcp/toggle_tool",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize mcp/toggle_tool params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(_) => Ok(()),
                        Err(e) => {
                            Err(
                                sanitize_user_error(&format!("couldn't toggle tool: {e}")),
                            )
                        }
                    };
                    TaskResult::McpToggleDone {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::ShareSession { agent_id, session_id } => {
            use xai_grok_shell::session::{ShareSessionRequest, ShareSessionResponse};
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let request = acp::ExtRequest::new(
                        "x.ai/share_session",
                        serde_json::value::to_raw_value(
                                &ShareSessionRequest {
                                    session_id: session_id.0.to_string(),
                                },
                            )
                            .expect("serialize share session params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            if let Some(err) = wrapper.get("error") {
                                let msg = err
                                    .as_str()
                                    .map(String::from)
                                    .unwrap_or_else(|| "unknown error".to_string());
                                return TaskResult::ShareSessionFailed {
                                    agent_id,
                                    error: msg,
                                };
                            }
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            match serde_json::from_value::<
                                ShareSessionResponse,
                            >(inner.clone()) {
                                Ok(share_resp) => {
                                    TaskResult::ShareSessionComplete {
                                        agent_id,
                                        share_url: share_resp.share_url,
                                    }
                                }
                                Err(_) => {
                                    TaskResult::ShareSessionFailed {
                                        agent_id,
                                        error: "couldn't share session".to_string(),
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            TaskResult::ShareSessionFailed {
                                agent_id,
                                error: sanitize_user_error(
                                    &format!("couldn't share session: {e}"),
                                ),
                            }
                        }
                    }
                });
        }
        Effect::FetchSessionAgentName { agent_id, session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    match fetch_session_info(&session_id, &tx).await {
                        Ok(info) => {
                            TaskResult::SessionAgentNameResolved {
                                agent_id,
                                agent_name: info.data.agent_name,
                            }
                        }
                        Err(e) => {
                            tracing::debug!("session agent name fetch failed: {e}");
                            TaskResult::SessionAgentNameResolved {
                                agent_id,
                                agent_name: None,
                            }
                        }
                    }
                });
        }
        Effect::ShowSessionInfo { agent_id, session_id, show_resolved_model, nonce } => {
            let is_api_key_auth = session_flags.is_api_key_auth;
            let api_key_env_set = xai_grok_shell::agent::auth_method::has_xai_api_key_env();
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    match fetch_session_info(&session_id, &tx).await {
                        Ok(info) => {
                            let title = lookup_session_title(&session_id).await;
                            let text = format_session_info(
                                &info,
                                title.as_deref(),
                                show_resolved_model,
                                is_api_key_auth,
                                api_key_env_set,
                            );
                            TaskResult::SessionInfoComplete {
                                agent_id,
                                session_id,
                                info: Box::new(info),
                                text,
                                nonce,
                            }
                        }
                        Err(error) => {
                            TaskResult::SessionInfoFailed {
                                agent_id,
                                session_id,
                                error,
                                nonce,
                            }
                        }
                    }
                });
        }
        Effect::RenameSession {
            agent_id,
            session_id,
            title,
            cwd,
            kind,
            generation,
            binding_epoch,
        } => {
            let tx = acp_tx.clone();
            let mut ticket = title_mutation_ticket(&session_id);
            tasks
                .spawn(async move {
                    ticket.wait_turn().await;
                    match session_rename_rpc(
                            &tx,
                            actions::RenameSessionRequest::for_rename(
                                session_id.0.to_string(),
                                title.clone(),
                                cwd.to_string_lossy().to_string(),
                                kind,
                            ),
                        )
                        .await
                    {
                        Ok(()) => {
                            TaskResult::RenameSessionComplete {
                                agent_id,
                                title,
                                generation,
                                binding_epoch,
                            }
                        }
                        Err(error) => {
                            TaskResult::RenameSessionFailed {
                                agent_id,
                                error,
                                generation,
                                binding_epoch,
                            }
                        }
                    }
                });
        }
        Effect::ResetSessionTitle {
            agent_id,
            session_id,
            cwd,
            kind,
            previous_display_name,
            previous_generated_title,
            generation,
            binding_epoch,
        } => {
            let tx = acp_tx.clone();
            let mut ticket = title_mutation_ticket(&session_id);
            tasks
                .spawn(async move {
                    ticket.wait_turn().await;
                    match session_rename_rpc(
                            &tx,
                            actions::RenameSessionRequest::for_reset(
                                session_id.0.to_string(),
                                cwd.to_string_lossy().to_string(),
                                kind,
                            ),
                        )
                        .await
                    {
                        Ok(()) => {
                            TaskResult::ResetSessionTitleComplete {
                                agent_id,
                                generation,
                                binding_epoch,
                            }
                        }
                        Err(error) => {
                            TaskResult::ResetSessionTitleFailed {
                                agent_id,
                                error,
                                previous_display_name,
                                previous_generated_title,
                                generation,
                                binding_epoch,
                            }
                        }
                    }
                });
        }
        Effect::DeleteSession { source, session_id, cwd, after } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    #[derive(serde::Serialize)]
                    #[serde(rename_all = "camelCase")]
                    struct DeleteRequest {
                        session_id: String,
                        cwd: String,
                    }
                    let request = acp::ExtRequest::new(
                        "x.ai/session/delete",
                        serde_json::value::to_raw_value(
                                &DeleteRequest {
                                    session_id: session_id.clone(),
                                    cwd,
                                },
                            )
                            .expect("serialize delete params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            if let Some(err) = wrapper
                                .get("error")
                                .filter(|v| !v.is_null())
                            {
                                let msg = err
                                    .as_str()
                                    .map(String::from)
                                    .unwrap_or_else(|| err.to_string());
                                return TaskResult::DeleteSessionFailed {
                                    source,
                                    session_id,
                                    error: msg,
                                };
                            }
                            TaskResult::DeleteSessionComplete {
                                source,
                                session_id,
                                after,
                            }
                        }
                        Err(e) => {
                            TaskResult::DeleteSessionFailed {
                                source,
                                session_id,
                                error: sanitize_user_error(
                                    &format!("couldn't delete session: {e}"),
                                ),
                            }
                        }
                    }
                });
        }
        Effect::SetCodingDataSharing { agent_id, opted_in, seq } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let request = acp::ExtRequest::new(
                        "x.ai/privacy/setCodingDataRetention",
                        serde_json::value::to_raw_value(
                                &serde_json::json!({ "codingDataRetentionOptOut": !opted_in }),
                            )
                            .expect("serialize params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = match serde_json::from_str(
                                resp.0.get(),
                            ) {
                                Ok(v) => v,
                                Err(e) => {
                                    return TaskResult::CodingDataSharingFailed {
                                        agent_id,
                                        error: format!("malformed response: {e}"),
                                        seq,
                                    };
                                }
                            };
                            if let Some(err) = wrapper
                                .get("error")
                                .filter(|v| !v.is_null())
                            {
                                let msg = err
                                    .as_str()
                                    .map(String::from)
                                    .unwrap_or_else(|| err.to_string());
                                return TaskResult::CodingDataSharingFailed {
                                    agent_id,
                                    error: msg,
                                    seq,
                                };
                            }
                            let confirmed_opted_in = wrapper
                                .get("codingDataRetentionOptOut")
                                .and_then(|v| v.as_bool())
                                .map(|opt_out| !opt_out)
                                .unwrap_or(opted_in);
                            TaskResult::CodingDataSharingUpdated {
                                agent_id,
                                opted_in: confirmed_opted_in,
                                seq,
                            }
                        }
                        Err(e) => {
                            TaskResult::CodingDataSharingFailed {
                                agent_id,
                                error: format!("{e}"),
                                seq,
                            }
                        }
                    }
                });
        }
        Effect::ShowContextInfo { agent_id, session_id, nonce } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    match fetch_session_info(&session_id, &tx).await {
                        Ok(info) => {
                            TaskResult::ContextInfoComplete {
                                agent_id,
                                session_id,
                                info: Box::new(info),
                                nonce,
                            }
                        }
                        Err(error) => {
                            TaskResult::ContextInfoFailed {
                                agent_id,
                                session_id,
                                error,
                                nonce,
                            }
                        }
                    }
                });
        }
        Effect::FetchSessionUsage { agent_id, session_id, nonce } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    match fetch_session_usage(&session_id, &tx).await {
                        Ok(usage) => {
                            TaskResult::SessionUsageComplete {
                                agent_id,
                                session_id,
                                usage: Box::new(usage),
                                nonce,
                            }
                        }
                        Err(error) => {
                            TaskResult::SessionUsageFailed {
                                agent_id,
                                session_id,
                                error,
                                nonce,
                            }
                        }
                    }
                });
        }
        Effect::FetchSessionCache { agent_id, session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    match fetch_session_cache(&session_id, &tx).await {
                        Ok(cache) => {
                            TaskResult::SessionCacheComplete {
                                agent_id,
                                session_id,
                                cache: Box::new(cache),
                            }
                        }
                        Err(error) => {
                            TaskResult::SessionCacheFailed {
                                agent_id,
                                session_id,
                                error,
                            }
                        }
                    }
                });
        }
        Effect::SendFeedback {
            agent_id,
            session_id,
            feedback_text,
            images,
            metadata,
            request_trace_upload_token,
            draft,
            origin,
        } => {
            use xai_grok_shell::session::ClientType;
            use xai_grok_shell::session::acp_types::{
                ClientFeedbackInput, FeedbackDraftEditedBody, FeedbackDraftSendRequest,
            };
            let terminal_info = Some(
                crate::terminal::terminal_context().feedback_info(),
            );
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let image_count = draft
                        .as_ref()
                        .map(|draft| draft.images.len())
                        .unwrap_or_else(|| images.len());
                    let images = if draft.is_some() {
                        Vec::new()
                    } else {
                        match tokio::task::spawn_blocking(move || encode_feedback_images(images)).await {
                            Ok(Ok(images)) => images,
                            Ok(Err(error)) => return TaskResult::FeedbackFailed {
                                agent_id,
                                origin,
                                feedback_text,
                                image_count,
                                error,
                            },
                            Err(_) => return TaskResult::FeedbackFailed {
                                agent_id,
                                origin,
                                feedback_text,
                                image_count,
                                error: "Could not prepare feedback attachments.".to_owned(),
                            },
                        }
                    };
                    let raw_params = if let Some(draft) = draft {
                        serde_json::value::to_raw_value(&FeedbackDraftSendRequest {
                            session_id: session_id.0.to_string(),
                            draft_id: draft.draft_id,
                            request_trace_upload_token,
                            edited_body: FeedbackDraftEditedBody {
                                input: xai_grok_feedback::FeedbackDraftInput {
                                    title: draft.title,
                                    details: draft.details,
                                    area: draft.area,
                                    r#type: draft.r#type,
                                    task_category: draft.task_category,
                                    failure_mode: draft.failure_mode,
                                },
                                images: draft.images,
                                client_version: Some(xai_grok_version::version().to_string()),
                                terminal_info,
                            },
                        })
                    } else {
                        serde_json::value::to_raw_value(&ClientFeedbackInput {
                            session_id: session_id.0.to_string(),
                            client_type: ClientType::Tui,
                            rating_type: None,
                            rating_value: None,
                            feedback_text: Some(feedback_text.clone()),
                            feedback_categories: vec![],
                            images,
                            context_type: None,
                            turn_number: None,
                            request_id: None,
                            client_version: Some(xai_grok_version::version().to_string()),
                            metadata,
                            terminal_info,
                            request_trace_upload_token,
                        })
                    };
                    let raw_params = match raw_params {
                        Ok(v) => v,
                        Err(e) => {
                            return TaskResult::FeedbackFailed {
                                agent_id,
                                origin,
                                feedback_text,
                                image_count,
                                error: sanitize_user_error(
                                    &format!(
                                "couldn't serialize feedback: {e}"
                            ),
                                ),
                            };
                        }
                    };
                    let request = acp::ExtRequest::new(
                        "x.ai/feedback",
                        raw_params.into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(response) => {
                            let parsed = serde_json::from_str::<
                                xai_grok_shell::session::FeedbackResponse,
                            >(response.0.get());
                            TaskResult::FeedbackComplete {
                                agent_id,
                                origin,
                                outcome: parsed
                                    .as_ref()
                                    .ok()
                                    .and_then(|response| response.outcome)
                                    .unwrap_or(xai_grok_shell::session::FeedbackOutcome::Submitted),
                                trace_upload_token: parsed
                                    .ok()
                                    .and_then(|response| response.trace_upload_token),
                            }
                        }
                        Err(e) => {
                            TaskResult::FeedbackFailed {
                                agent_id,
                                origin,
                                feedback_text,
                                image_count,
                                error: sanitize_user_error(
                                    &format!("couldn't send feedback: {e}"),
                                ),
                            }
                        }
                    }
                });
        }
        Effect::FeedbackDraftRequest {
            agent_id,
            session_id,
            request,
        } => {
            let tx = acp_tx.clone();
            const FEEDBACK_DRAFT_ACP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);
            tasks.spawn(async move {
                match request {
                    crate::views::feedback_modal::FeedbackDraftRequest::List {
                        modal_id,
                        generation,
                    } => {
                        let raw_params = match serde_json::value::to_raw_value(&serde_json::json!({
                            "session_id": session_id.0.to_string(),
                        })) {
                            Ok(value) => value,
                            Err(error) => {
                                return TaskResult::FeedbackDraftListComplete {
                                    agent_id,
                                    modal_id,
                                    generation,
                                    result: Err(sanitize_user_error(&format!(
                                        "couldn't serialize feedback draft list: {error}"
                                    ))),
                                };
                            }
                        };
                        let request = acp::ExtRequest::new(
                            "x.ai/feedback/drafts/list",
                            raw_params.into(),
                        );
                        let result = match tokio::time::timeout(
                            FEEDBACK_DRAFT_ACP_TIMEOUT,
                            acp_send(request, &tx),
                        )
                        .await
                        {
                            Ok(send) => send
                                .map_err(|error| sanitize_user_error(&error.to_string()))
                                .and_then(|response| {
                                    #[derive(serde::Deserialize)]
                                    struct DraftListResponse {
                                        drafts: Vec<xai_grok_feedback::FeedbackDraft>,
                                    }
                                    serde_json::from_str::<DraftListResponse>(response.0.get())
                                        .map(|response| response.drafts)
                                        .map_err(|error| sanitize_user_error(&error.to_string()))
                                }),
                            Err(_elapsed) => Err("feedback draft list timed out".to_string()),
                        };
                        TaskResult::FeedbackDraftListComplete {
                            agent_id,
                            modal_id,
                            generation,
                            result,
                        }
                    }
                    crate::views::feedback_modal::FeedbackDraftRequest::Load(load) => {
                        let raw_params = match serde_json::value::to_raw_value(&serde_json::json!({
                            "session_id": session_id.0.to_string(),
                            "draft_id": load.draft_id,
                        })) {
                            Ok(value) => value,
                            Err(error) => {
                                return TaskResult::FeedbackDraftLoadComplete {
                                    agent_id,
                                    load,
                                    result: Err(sanitize_user_error(&format!(
                                        "couldn't serialize feedback draft get: {error}"
                                    ))),
                                };
                            }
                        };
                        let request = acp::ExtRequest::new(
                            "x.ai/feedback/drafts/get",
                            raw_params.into(),
                        );
                        let result = match tokio::time::timeout(
                            FEEDBACK_DRAFT_ACP_TIMEOUT,
                            acp_send(request, &tx),
                        )
                        .await
                        {
                            Ok(send) => send
                                .map_err(|error| sanitize_user_error(&error.to_string()))
                                .and_then(|response| {
                                    #[derive(serde::Deserialize)]
                                    struct DraftGetResponse {
                                        draft: xai_grok_feedback::FeedbackDraft,
                                    }
                                    serde_json::from_str::<DraftGetResponse>(response.0.get())
                                        .map(|response| response.draft)
                                        .map_err(|error| sanitize_user_error(&error.to_string()))
                                }),
                            Err(_elapsed) => Err("feedback draft load timed out".to_string()),
                        };
                        TaskResult::FeedbackDraftLoadComplete {
                            agent_id,
                            load,
                            result,
                        }
                    }
                    crate::views::feedback_modal::FeedbackDraftRequest::Delete(delete) => {
                        let raw_params = match serde_json::value::to_raw_value(&serde_json::json!({
                            "session_id": session_id.0.to_string(),
                            "draft_id": delete.draft_id,
                        })) {
                            Ok(value) => value,
                            Err(error) => {
                                return TaskResult::FeedbackDraftDeleteComplete {
                                    agent_id,
                                    delete,
                                    result: Err(sanitize_user_error(&format!(
                                        "couldn't serialize feedback draft delete: {error}"
                                    ))),
                                };
                            }
                        };
                        let request = acp::ExtRequest::new(
                            "x.ai/feedback/drafts/delete",
                            raw_params.into(),
                        );
                        let result = match tokio::time::timeout(
                            FEEDBACK_DRAFT_ACP_TIMEOUT,
                            acp_send(request, &tx),
                        )
                        .await
                        {
                            Ok(send) => send
                                .map(|_| ())
                                .map_err(|error| sanitize_user_error(&error.to_string())),
                            Err(_elapsed) => Err("feedback draft delete timed out".to_string()),
                        };
                        TaskResult::FeedbackDraftDeleteComplete {
                            agent_id,
                            delete,
                            result,
                        }
                    }
                    crate::views::feedback_modal::FeedbackDraftRequest::Update(update) => {
                        let raw_params = match serde_json::value::to_raw_value(
                            &xai_grok_shell::session::FeedbackDraftUpdateRequest {
                                session_id: session_id.0.to_string(),
                                draft_id: update.draft_id.clone(),
                                input: xai_grok_feedback::FeedbackDraftInput {
                                    title: update.title.clone(),
                                    details: update.details.clone(),
                                    area: update.area.clone(),
                                    r#type: update.r#type,
                                    task_category: update.task_category,
                                    failure_mode: update.failure_mode,
                                },
                            },
                        ) {
                            Ok(value) => value,
                            Err(error) => {
                                return TaskResult::FeedbackDraftUpdateComplete {
                                    agent_id,
                                    update,
                                    result: Err(sanitize_user_error(&format!(
                                        "couldn't serialize feedback draft update: {error}"
                                    ))),
                                };
                            }
                        };
                        let request = acp::ExtRequest::new(
                            "x.ai/feedback/drafts/update",
                            raw_params.into(),
                        );
                        let result = match tokio::time::timeout(
                            FEEDBACK_DRAFT_ACP_TIMEOUT,
                            acp_send(request, &tx),
                        )
                        .await
                        {
                            Ok(send) => send
                                .map(|_| ())
                                .map_err(|error| sanitize_user_error(&error.to_string())),
                            Err(_elapsed) => Err("feedback draft update timed out".to_string()),
                        };
                        TaskResult::FeedbackDraftUpdateComplete {
                            agent_id,
                            update,
                            result,
                        }
                    }
                }
            });
        }
        Effect::RehydrateFeedbackImage {
            agent_id,
            modal_id,
            image_identity,
            path,
        } => {
            tasks.spawn(async move {
                let result = tokio::task::spawn_blocking(move || {
                    xai_grok_feedback::read_regular_capped(&path, 16 * 1024 * 1024)
                        .map_err(|error| error.to_string())
                })
                .await
                .unwrap_or_else(|_| Err("Could not restore a feedback image.".to_owned()));
                TaskResult::FeedbackImageRehydrated {
                    agent_id,
                    modal_id,
                    image_identity,
                    result,
                }
            });
        }
        Effect::FetchMemoryList { agent_id, session_id } => {
            use xai_grok_shell::extensions::memory::{
                MEMORY_LIST_METHOD, MemoryListRequest, MemoryListing,
            };
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let req_body = MemoryListRequest {
                        session_id: session_id.0.to_string(),
                    };
                    let req = acp::ExtRequest::new(
                        MEMORY_LIST_METHOD,
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize memory/list params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            serde_json::from_str::<MemoryListing>(resp.0.get())
                                .map_err(|_| "Couldn't read the shell's reply.".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(&format!(
                        "Couldn't load memory: {e}"
                    )),
                            )
                        }
                    };
                    TaskResult::MemoryListLoaded {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::MemoryToggle { agent_id, session_id, enabled } => {
            use xai_grok_shell::extensions::memory::{
                MEMORY_TOGGLE_METHOD, MemoryToggleRequest, MemoryToggleResponse,
            };
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let req_body = MemoryToggleRequest {
                        session_id: session_id.0.to_string(),
                        enabled,
                    };
                    let req = acp::ExtRequest::new(
                        MEMORY_TOGGLE_METHOD,
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize memory/toggle params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            serde_json::from_str::<MemoryToggleResponse>(resp.0.get())
                                .map_err(|_| "Couldn't read the shell's reply.".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "Couldn't change memory state: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::MemoryToggleResult {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::MemoryFlush { agent_id, session_id } => {
            use xai_grok_shell::extensions::memory::{
                MEMORY_FLUSH_METHOD, MemoryFlushResponse,
            };
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let result = memory_command_request::<
                        MemoryFlushResponse,
                    >(MEMORY_FLUSH_METHOD, &session_id, &tx)
                        .await;
                    TaskResult::MemoryFlushComplete {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::MemoryDream { agent_id, session_id } => {
            use xai_grok_shell::extensions::memory::{
                MEMORY_DREAM_METHOD, MemoryDreamResponse,
            };
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let result = memory_command_request::<
                        MemoryDreamResponse,
                    >(MEMORY_DREAM_METHOD, &session_id, &tx)
                        .await;
                    TaskResult::MemoryDreamComplete {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::MemoryForget { agent_id, session_id, path, expected_content_hash } => {
            use xai_grok_shell::extensions::memory::{
                MEMORY_FORGET_METHOD, MemoryForgetRequest, MemoryForgetResponse,
            };
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let req_body = MemoryForgetRequest {
                        session_id: session_id.0.to_string(),
                        path: path.clone(),
                        expected_content_hash,
                    };
                    let req = acp::ExtRequest::new(
                        MEMORY_FORGET_METHOD,
                        serde_json::value::to_raw_value(&req_body)
                            .expect("serialize memory/forget params")
                            .into(),
                    );
                    let result = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            serde_json::from_str::<MemoryForgetResponse>(resp.0.get())
                                .map_err(|_| "Couldn't read the shell's reply.".to_string())
                        }
                        Err(e) => {
                            Err(
                                sanitize_user_error(
                                    &format!(
                        "Couldn't delete the note: {e}"
                    ),
                                ),
                            )
                        }
                    };
                    TaskResult::MemoryForgetResult {
                        agent_id,
                        path,
                        result,
                    }
                });
        }
        Effect::RewriteMemoryNote {
            agent_id,
            session_id,
            raw_text,
            context_summary,
            nonce,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    use xai_grok_shell::extensions::memory::{
                        MEMORY_REWRITE_METHOD, MemoryRewriteRequest,
                    };
                    let request = acp::ExtRequest::new(
                        MEMORY_REWRITE_METHOD,
                        serde_json::value::to_raw_value(
                                &MemoryRewriteRequest {
                                    session_id: session_id.0.to_string(),
                                    raw_text: raw_text.clone(),
                                    context_summary,
                                },
                            )
                            .expect("serialize memory/rewrite params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let parsed: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let text = parsed
                                .get("result")
                                .and_then(|r| r.get("rewritten"))
                                .or_else(|| parsed.get("rewritten"))
                                .and_then(|v| v.as_str())
                                .map(String::from)
                                .unwrap_or(raw_text);
                            TaskResult::MemoryNoteRewritten {
                                agent_id,
                                result: Ok(text),
                                nonce,
                            }
                        }
                        Err(_) => {
                            TaskResult::MemoryNoteRewritten {
                                agent_id,
                                result: Ok(raw_text),
                                nonce,
                            }
                        }
                    }
                });
        }
        Effect::SaveMemoryNote { agent_id, text, cwd } => {
            tasks
                .spawn(async move {
                    let result = tokio::task::spawn_blocking(move || {
                            let storage = xai_grok_shell::session::memory::MemoryStorage::new(
                                &cwd,
                                None,
                            );
                            storage
                                .append_to_memory(
                                    xai_grok_shell::session::memory::MemoryScope::Global,
                                    &text,
                                )
                        })
                        .await
                        .map_err(|e| format!("task join error: {e}"))
                        .and_then(|r| r.map_err(|e| format!("{e}")));
                    TaskResult::MemoryNoteSaved {
                        agent_id,
                        result,
                    }
                });
        }
        Effect::SendBtw {
            agent_id,
            session_id,
            question,
            minimal_request_id,
            fullscreen_request_id,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let request = acp::ExtRequest::new(
                        "x.ai/btw",
                        serde_json::value::to_raw_value(
                                &serde_json::json!({
                        "sessionId": session_id.0.to_string(),
                        "question": question,
                    }),
                            )
                            .expect("serialize btw params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let parsed: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let answer = parsed
                                .get("result")
                                .and_then(|r| r.get("answer"))
                                .and_then(|a| a.as_str())
                                .unwrap_or("No response")
                                .to_string();
                            TaskResult::BtwResponse {
                                agent_id,
                                result: Ok(answer),
                                minimal_request_id,
                                fullscreen_request_id,
                                skipped_image_numbers: Vec::new(),
                            }
                        }
                        Err(e) => {
                            TaskResult::BtwResponse {
                                agent_id,
                                result: Err(
                                    sanitize_user_error(&format!("side question failed: {e}")),
                                ),
                                minimal_request_id,
                                fullscreen_request_id,
                                skipped_image_numbers: Vec::new(),
                            }
                        }
                    }
                });
        }
        Effect::SendRecap { session_id, auto } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let request = acp::ExtRequest::new(
                        "x.ai/recap",
                        serde_json::value::to_raw_value(
                                &serde_json::json!({
                        "sessionId": session_id.0.to_string(),
                        "auto": auto,
                    }),
                            )
                            .expect("serialize recap params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(_) => {
                            TaskResult::RecapRequested {
                                session_id,
                                auto,
                                error: None,
                            }
                        }
                        Err(e) => {
                            TaskResult::RecapRequested {
                                session_id,
                                auto,
                                error: Some(format!("recap request failed: {e}")),
                            }
                        }
                    }
                });
        }
        Effect::SendInterject {
            agent_id,
            session_id,
            text,
            interjection_id,
            blocks,
        } => {
            spawn_ordered_interjects(
                tasks,
                acp_tx,
                agent_id,
                session_id,
                vec![(text, interjection_id, blocks)],
            );
        }
        Effect::SendWorkingDirectoryMutation {
            agent_id,
            session_id,
            path,
            remove,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let method = if remove {
                    "x.ai/session/remove_working_directory"
                } else {
                    "x.ai/session/add_working_directory"
                };
                let params = serde_json::json!({
                    "sessionId": session_id.0.to_string(),
                    "path": path,
                });
                let request = acp::ExtRequest::new(
                    method,
                    serde_json::value::to_raw_value(&params)
                        .expect("serialize working-directory params")
                        .into(),
                );
                let outcome = match acp_send(request, &tx).await {
                    Ok(resp) => {
                        let wrapper: serde_json::Value =
                            serde_json::from_str(resp.0.get()).unwrap_or_default();
                        if let Some(err) = wrapper.get("error").filter(|v| !v.is_null()) {
                            let msg = err
                                .as_str()
                                .map(String::from)
                                .unwrap_or_else(|| err.to_string());
                            Err(msg)
                        } else {
                            let result = wrapper.get("result").unwrap_or(&wrapper);
                            let changed = result
                                .get("changed")
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(true);
                            let directories = result
                                .get("directories")
                                .and_then(serde_json::Value::as_array)
                                .map(|items| {
                                    items
                                        .iter()
                                        .filter_map(|v| v.as_str().map(str::to_owned))
                                        .collect::<Vec<_>>()
                                })
                                .unwrap_or_default();
                            Ok((changed, directories))
                        }
                    }
                    Err(e) => Err(sanitize_user_error(&e.to_string())),
                };
                match outcome {
                    Ok((changed, directories)) => TaskResult::WorkingDirectoryMutated {
                        agent_id,
                        remove,
                        changed,
                        directories,
                        error: None,
                    },
                    Err(error) => TaskResult::WorkingDirectoryMutated {
                        agent_id,
                        remove,
                        changed: false,
                        directories: Vec::new(),
                        error: Some(error),
                    },
                }
            });
        }
        Effect::FetchCatalogEntry { kind, name } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({ "kind": kind, "name": name });
                    let request = acp::ExtRequest::new(
                        "x.ai/bundle/entry/get",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize bundle/entry/get params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            if let Some(err) = wrapper.get("error") {
                                let msg = err
                                    .as_str()
                                    .map(String::from)
                                    .unwrap_or_else(|| "unknown error".to_string());
                                return TaskResult::CatalogEntryFailed {
                                    error: msg,
                                };
                            }
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            match serde_json::from_value::<
                                super::bundle::EntryGetResult,
                            >(inner.clone()) {
                                Ok(r) => {
                                    TaskResult::CatalogEntryReady {
                                        kind: r.kind,
                                        name: r.name,
                                        content: r.content,
                                    }
                                }
                                Err(e) => {
                                    tracing::debug!("failed to parse catalog entry response: {e}");
                                    TaskResult::CatalogEntryFailed {
                                        error: "couldn't load entry".to_string(),
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            TaskResult::CatalogEntryFailed {
                                error: sanitize_user_error(
                                    &format!("couldn't load entry: {e}"),
                                ),
                            }
                        }
                    }
                });
        }
        Effect::FetchBundleStatus => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let request = acp::ExtRequest::new(
                        "x.ai/bundle/status",
                        serde_json::value::to_raw_value(&serde_json::json!({}))
                            .expect("serialize bundle/status params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            if let Some(err) = wrapper.get("error") {
                                let msg = err
                                    .as_str()
                                    .map(String::from)
                                    .unwrap_or_else(|| "unknown error".to_string());
                                return TaskResult::BundleStatusFailed {
                                    error: msg,
                                };
                            }
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            match serde_json::from_value::<
                                super::bundle::BundleStatusResult,
                            >(inner.clone()) {
                                Ok(r) => {
                                    TaskResult::BundleStatusReady {
                                        has_cache: r.has_cache,
                                        version: r.version,
                                        personas: r.personas,
                                        roles: r.roles,
                                        agents: r.agents,
                                        skills: r.skills,
                                        persona_details: r.persona_details,
                                        role_details: r.role_details,
                                    }
                                }
                                Err(_) => {
                                    TaskResult::BundleStatusFailed {
                                        error: "couldn't fetch bundle status".to_string(),
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            TaskResult::BundleStatusFailed {
                                error: sanitize_user_error(
                                    &format!("couldn't fetch bundle status: {e}"),
                                ),
                            }
                        }
                    }
                });
        }
        Effect::RefreshAvailableCommands { agent_id, session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({ "sessionId": session_id });
                    let req = acp::ExtRequest::new(
                        "x.ai/commands/list",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize commands/list params")
                            .into(),
                    );
                    match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let inner = wrapper.get("result").unwrap_or(&wrapper);
                            let commands: Vec<acp::AvailableCommand> = inner
                                .get("commands")
                                .and_then(|v| serde_json::from_value(v.clone()).ok())
                                .unwrap_or_default();
                            TaskResult::AvailableCommandsRefreshed {
                                agent_id,
                                commands,
                            }
                        }
                        Err(e) => {
                            tracing::warn!("commands/list refresh failed: {e}");
                            TaskResult::AvailableCommandsRefreshed {
                                agent_id,
                                commands: vec![],
                            }
                        }
                    }
                });
        }
        Effect::FetchRewindPoints {
            agent_id,
            session_id,
            request_id,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                rewind_order::fetch(&tx, agent_id, session_id, request_id).await
            });
        }
        Effect::CancelTurnThenFetchRewindPoints {
            agent_id,
            session_id,
            request_id,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                rewind_order::cancel_then_fetch(&tx, agent_id, session_id, request_id).await
            });
        }
        Effect::RewindExecute {
            agent_id,
            session_id,
            target_prompt_index,
            request_id,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let request = acp::ExtRequest::new(
                        "x.ai/rewind/execute",
                        serde_json::value::to_raw_value(
                                &rewind_execute_params(
                                    session_id.0.as_ref(),
                                    target_prompt_index,
                                ),
                            )
                            .expect("serialize rewind/execute params")
                            .into(),
                    );
                    match acp_send(request, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let result_val = wrapper
                                .get("result")
                                .cloned()
                                .unwrap_or(wrapper.clone());
                            match serde_json::from_value::<
                                crate::views::rewind::RewindResponse,
                            >(result_val) {
                                Ok(r) => {
                                    TaskResult::RewindExecuteComplete {
                                        agent_id,
                                        request_id,
                                        response: r,
                                    }
                                }
                                Err(e) => {
                                    TaskResult::RewindExecuteFailed {
                                        agent_id,
                                        request_id,
                                        error: format!("invalid response: {e}"),
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            TaskResult::RewindExecuteFailed {
                                agent_id,
                                request_id,
                                error: sanitize_user_error(&e.to_string()),
                            }
                        }
                    }
                });
        }
        Effect::DeepSearchSessions { host, generation, query, seq, headless_policy } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let deadline = tokio::time::Instant::now()
                        + std::time::Duration::from_secs(30);
                    let retry_interval = std::time::Duration::from_secs(3);
                    let mut results = Vec::new();
                    loop {
                        let params = serde_json::json!({
                        "query": query,
                        "limit": 20,
                        "includeContent": true,
                        "headless": headless_policy.as_wire_str(),
                    });
                        let request = acp::ExtRequest::new(
                            "x.ai/session/search",
                            serde_json::value::to_raw_value(&params)
                                .expect("serialize deep search params")
                                .into(),
                        );
                        let remaining = deadline
                            .saturating_duration_since(tokio::time::Instant::now());
                        if remaining.is_zero() {
                            break;
                        }
                        let result = tokio::time::timeout(
                                remaining,
                                acp_send(request, &tx),
                            )
                            .await;
                        match result {
                            Ok(Ok(resp)) => {
                                let wrapper: serde_json::Value = serde_json::from_str(
                                        resp.0.get(),
                                    )
                                    .unwrap_or_default();
                                let payload = wrapper.get("result").unwrap_or(&wrapper);
                                if let Some(hits) = payload.get("results") {
                                    results = serde_json::from_value::<
                                        Vec<
                                            xai_grok_shell::extensions::session_search::SearchSessionHit,
                                        >,
                                    >(hits.clone())
                                        .unwrap_or_default();
                                }
                                let bootstrapping = payload
                                    .get("bootstrapping")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                if !bootstrapping {
                                    break;
                                }
                            }
                            Ok(Err(e)) => {
                                tracing::warn!("deep search failed: {e}");
                                break;
                            }
                            Err(_) => {
                                tracing::warn!("deep search timed out");
                                break;
                            }
                        }
                        tokio::time::sleep(retry_interval).await;
                    }
                    TaskResult::DeepSearchResults {
                        host,
                        generation,
                        results,
                        seq,
                    }
                });
        }
        Effect::ForkSession {
            agent_id,
            parent_session_id,
            parent_cwd,
            parent_is_worktree,
            new_session_id,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let sid_str = parent_session_id.0.to_string();
                    let parent_cwd_str = parent_cwd.to_string_lossy().into_owned();
                    if let Some(ref nid) = new_session_id
                        && let Err(e) = crate::app::session_startup::ensure_session_id_available(
                            nid,
                            &parent_cwd_str,
                        )
                    {
                        return TaskResult::ForkSessionFailed {
                            agent_id,
                            error: sanitize_user_error(&e.to_string()),
                        };
                    }
                    let payload = crate::app::session_startup::fork_session_params(
                        &sid_str,
                        &parent_cwd,
                        new_session_id.as_deref(),
                        parent_is_worktree,
                    );
                    let req = acp::ExtRequest::new(
                        "x.ai/session/fork",
                        serde_json::value::to_raw_value(&payload)
                            .expect("serialize fork params")
                            .into(),
                    );
                    match acp_send(req, &tx).await {
                        Ok(resp) => {
                            if let Some(err) = crate::app::session_startup::fork_response_error(
                                resp.0.get(),
                            ) {
                                let msg = err.trim_matches('"').to_string();
                                return TaskResult::ForkSessionFailed {
                                    agent_id,
                                    error: sanitize_user_error(&format!("fork failed: {msg}")),
                                };
                            }
                            match crate::app::session_startup::fork_response_new_session_id(
                                resp.0.get(),
                            ) {
                                Some(sid) => {
                                    TaskResult::ForkSessionReady {
                                        agent_id,
                                        new_session_id: acp::SessionId::new(sid),
                                        cwd: parent_cwd,
                                        parent_session_id,
                                    }
                                }
                                None => {
                                    TaskResult::ForkSessionFailed {
                                        agent_id,
                                        error: "fork response missing newSessionId".into(),
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            TaskResult::ForkSessionFailed {
                                agent_id,
                                error: sanitize_user_error(&format!("fork failed: {e}")),
                            }
                        }
                    }
                });
        }
        Effect::HydrateSessionMetaFromDisk {
            agent_id,
            session_id,
            cwd,
            last_turn_summary_gen,
        } => {
            tasks
                .spawn(async move {
                    let info = xai_grok_shell::session::info::Info {
                        id: session_id,
                        cwd: cwd.to_string_lossy().to_string(),
                    };
                    let path = xai_grok_shell::session::persistence::session_dir(&info)
                        .join("summary.json");
                    type DiskTitle = (Option<(String, bool)>, Option<String>);
                    let (title, last_turn_summary) = tokio::task::spawn_blocking(move || -> Option<
                            DiskTitle,
                        > {
                            let raw = std::fs::read_to_string(path).ok()?;
                            let summary: xai_grok_shell::session::persistence::Summary = serde_json::from_str(
                                    &raw,
                                )
                                .ok()?;
                            let manual = summary.manual_title_opt();
                            let is_manual = manual.is_some();
                            let title = manual
                                .or_else(|| summary.display_title_opt())
                                .map(|t| (t, is_manual));
                            Some((title, summary.last_turn_summary))
                        })
                        .await
                        .ok()
                        .flatten()
                        .unwrap_or((None, None));
                    TaskResult::SessionMetaFromDisk {
                        agent_id,
                        title,
                        last_turn_summary,
                        last_turn_summary_gen,
                    }
                });
        }
        Effect::FetchBilling {
            agent_id,
            silent,
            nonce,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                match fetch_xai_usage(&tx).await {
                    Ok(actions::XaiUsageSnapshot {
                        balance,
                        subscription_tier,
                        autotopup,
                    }) => TaskResult::BillingFetched {
                        agent_id,
                        balance,
                        silent,
                        subscription_tier,
                        autotopup,
                        nonce,
                    },
                    Err(error) => TaskResult::BillingError {
                        agent_id,
                        error,
                        silent,
                        nonce,
                    },
                }
            });
        }
        Effect::FetchUsage {
            agent_id,
            include_xai,
            xai_redirect_url,
        } => {
            let tx = acp_tx.clone();
            tasks.spawn(async move {
                let xai_usage = async {
                    if !include_xai {
                        return Err("Usage is not available for this xAI account.".to_string());
                    }
                    match xai_redirect_url {
                        Some(url) => Err(format!("View current usage at {url}.")),
                        None => fetch_xai_usage(&tx).await,
                    }
                };
                let (xai, codex) = tokio::join!(
                    xai_usage,
                    xai_grok_shell::codex_auth::fetch_usage()
                );
                TaskResult::UsageFetched {
                    agent_id,
                    xai,
                    codex: codex
                        .map_err(|error| sanitize_user_error(&format!("{error:#}"))),
                }
            });
        }
        Effect::RefreshGate => {
            tasks
                .spawn(async move {
                    let settings = tokio::task::spawn_blocking(|| {
                            if !xai_grok_shell::util::config::resolve_remote_fetch_enabled() {
                                return None;
                            }
                            let grok_home = xai_grok_shell::util::grok_home::grok_home();
                            let store = xai_grok_shell::auth::read_auth_json(
                                    &grok_home.join("auth.json"),
                                )
                                .ok()?;
                            let scope = xai_grok_shell::auth::GrokComConfig::default()
                                .auth_scope();
                            let auth = xai_grok_shell::auth::lookup_auth(
                                &store,
                                &scope,
                            )?;
                            let proxy_base = std::env::var(
                                    "GROK_CLI_CHAT_PROXY_BASE_URL",
                                )
                                .unwrap_or_else(|_| {
                                    xai_grok_shell::agent::config::CLI_CHAT_PROXY_BASE_URL_DEFAULT
                                        .to_owned()
                                });
                            xai_grok_shell::remote::fetch_settings_blocking(
                                &proxy_base,
                                &auth,
                                None,
                            )
                            .into_option()
                        })
                        .await
                        .ok()
                        .flatten();
                    TaskResult::GateRefreshed {
                        settings,
                    }
                });
        }
        Effect::FetchAppBilling => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    use xai_grok_shell::extensions::billing::BillingConfigResponse;
                    let req = acp::ExtRequest::new(
                        "x.ai/billing",
                        serde_json::value::to_raw_value(&serde_json::json!({}))
                            .expect("serialize billing params")
                            .into(),
                    );
                    match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let result = wrapper.get("result").unwrap_or(&wrapper);
                            match serde_json::from_value::<
                                BillingConfigResponse,
                            >(result.clone()) {
                                Ok(billing) => {
                                    let balance = billing
                                        .config
                                        .map(|c| crate::views::credit_bar::CreditBalance {
                                            period_end_display: None,
                                            ..credit_balance_from_config(c)
                                        });
                                    let autotopup = if has_prepaid_credits(balance.as_ref()) {
                                        fetch_auto_topup_info(&tx).await
                                    } else {
                                        crate::views::credit_bar::AutoTopupFetch::Cleared
                                    };
                                    TaskResult::AppBillingFetched {
                                        balance,
                                        autotopup,
                                    }
                                }
                                Err(_) => {
                                    TaskResult::AppBillingFetched {
                                        balance: None,
                                        autotopup: crate::views::credit_bar::AutoTopupFetch::Unchanged,
                                    }
                                }
                            }
                        }
                        Err(_) => {
                            TaskResult::AppBillingFetched {
                                balance: None,
                                autotopup: crate::views::credit_bar::AutoTopupFetch::Unchanged,
                            }
                        }
                    }
                });
        }
        Effect::DebounceSuggestions { agent_id, generation } => {
            tasks
                .spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    TaskResult::SuggestionDebounceExpired {
                        agent_id,
                        generation,
                    }
                });
        }
        Effect::DebouncePluginCta { agent_id, generation } => {
            tasks
                .spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                    TaskResult::PluginCtaDebounceExpired {
                        agent_id,
                        generation,
                    }
                });
        }
        Effect::FetchShellSuggestions {
            agent_id,
            text,
            cursor,
            cwd,
            generation,
            limit,
            include_ai,
            ai_model,
            session_id,
            token_only,
        } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    // By reference: echoed back below as `request_text`.
                    "text": &text,
                    "cursor": cursor,
                    "cwd": cwd,
                    "includeAi": include_ai,
                    "aiModel": ai_model,
                    "sessionId": session_id,
                    "limit": limit,
                    "generation": generation,
                    "tokenOnly": token_only,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/suggest",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize suggest params")
                            .into(),
                    );
                    match acp_send(req, &tx).await {
                        Ok(resp) => {
                            let wrapper: serde_json::Value = serde_json::from_str(
                                    resp.0.get(),
                                )
                                .unwrap_or_default();
                            let parsed = crate::views::suggestion_controller::SuggestResponseParsed::from_json(
                                &wrapper,
                            );
                            match parsed {
                                Some(response) => {
                                    TaskResult::ShellSuggestionsLoaded {
                                        agent_id,
                                        response,
                                        request_text: text,
                                        request_cursor: cursor,
                                    }
                                }
                                None => TaskResult::CancelComplete,
                            }
                        }
                        Err(_) => TaskResult::CancelComplete,
                    }
                });
        }
        Effect::FetchPromptSuggestion { agent_id, generation, model, session_id } => {
            let tx = acp_tx.clone();
            tasks
                .spawn(async move {
                    let params = serde_json::json!({
                    "generation": generation,
                    "model": model,
                    "sessionId": session_id,
                });
                    let req = acp::ExtRequest::new(
                        "x.ai/suggestPrompt",
                        serde_json::value::to_raw_value(&params)
                            .expect("serialize suggestPrompt params")
                            .into(),
                    );
                    let suggestion = match acp_send(req, &tx).await {
                        Ok(resp) => {
                            serde_json::from_str::<serde_json::Value>(resp.0.get())
                                .ok()
                                .as_ref()
                                .map(|v| v.get("result").unwrap_or(v))
                                .and_then(|r| r.get("suggestion"))
                                .and_then(|s| s.as_str())
                                .map(str::to_owned)
                        }
                        Err(_) => None,
                    };
                    TaskResult::PromptSuggestionLoaded {
                        agent_id,
                        suggestion,
                        generation,
                    }
                });
        }
    }
    (false, meta)
}
/// Fetch session info from ACP via `x.ai/session/info`.
async fn fetch_session_info(
    session_id: &acp::SessionId,
    tx: &AcpAgentTx,
) -> Result<SessionInfoResponse, String> {
    let request = acp::ExtRequest::new(
        "x.ai/session/info",
        serde_json::value::to_raw_value(
                &serde_json::json!({
            "sessionId": session_id.0.to_string()
        }),
            )
            .expect("serialize session/info params")
            .into(),
    );
    let resp = acp_send(request, tx)
        .await
        .map_err(|e| sanitize_user_error(&format!("couldn't fetch session info: {e}")))?;
    let envelope: ExtMethodResult<SessionInfoResponse> = serde_json::from_str(
            resp.0.get(),
        )
        .map_err(|e| {
            tracing::debug!("typed session info deser failed: {e}");
            "invalid session info response".to_string()
        })?;
    if let Some(err) = envelope.error {
        let msg = err.as_str().map(String::from).unwrap_or_else(|| err.to_string());
        return Err(msg);
    }
    envelope.result.ok_or_else(|| "session info response missing result".to_string())
}
/// `x.ai/session/usage` → [`PromptUsage`] (bare response, no envelope).
async fn fetch_session_usage(
    session_id: &acp::SessionId,
    tx: &AcpAgentTx,
) -> Result<xai_grok_shell::extensions::notification::PromptUsage, String> {
    let request = acp::ExtRequest::new(
        "x.ai/session/usage",
        serde_json::value::to_raw_value(
                &serde_json::json!({
            "sessionId": session_id.0.to_string()
        }),
            )
            .expect("serialize session/usage params")
            .into(),
    );
    let resp = acp_send(request, tx)
        .await
        .map_err(|e| {
            if i32::from(e.code) == i32::from(acp::Error::method_not_found().code) {
                "not supported by this agent version".to_string()
            } else {
                sanitize_user_error(&e.to_string())
            }
        })?;
    let parsed: xai_grok_shell::extensions::usage::SessionUsageResponse = serde_json::from_str(
            resp.0.get(),
        )
        .map_err(|e| {
            tracing::debug!("session usage deser failed: {e}");
            "invalid session usage response".to_string()
        })?;
    Ok(parsed.usage)
}
/// `x.ai/session/cache` → [`SessionCacheResponse`].
async fn fetch_session_cache(
    session_id: &acp::SessionId,
    tx: &AcpAgentTx,
) -> Result<xai_grok_shell::extensions::cache::SessionCacheResponse, String> {
    let request = acp::ExtRequest::new(
        "x.ai/session/cache",
        serde_json::value::to_raw_value(&serde_json::json!({
            "sessionId": session_id.0.to_string()
        }))
        .expect("serialize session/cache params")
        .into(),
    );
    let resp = acp_send(request, tx)
        .await
        .map_err(|e| {
            if i32::from(e.code) == i32::from(acp::Error::method_not_found().code) {
                "not supported by this agent version".to_string()
            } else {
                sanitize_user_error(&e.to_string())
            }
        })?;
    let parsed: xai_grok_shell::extensions::cache::SessionCacheResponse = serde_json::from_str(
        resp.0.get(),
    )
    .map_err(|e| {
        tracing::debug!("session cache deser failed: {e}");
        "invalid session cache response".to_string()
    })?;
    Ok(parsed)
}
/// Shared `x.ai/session/rename` RPC for rename and `/rename --auto`.
async fn session_rename_rpc(
    tx: &AcpAgentTx,
    request: actions::RenameSessionRequest,
) -> Result<(), String> {
    let verb = if request.reset_to_auto {
        "reset session title"
    } else {
        "rename session"
    };
    let ext = acp::ExtRequest::new(
        "x.ai/session/rename",
        serde_json::value::to_raw_value(&request)
            .expect("serialize rename params")
            .into(),
    );
    match acp_send(ext, tx).await {
        Ok(resp) => {
            let wrapper: serde_json::Value = serde_json::from_str(resp.0.get())
                .unwrap_or_default();
            if let Some(err) = wrapper.get("error").filter(|v| !v.is_null()) {
                let msg = err
                    .as_str()
                    .map(String::from)
                    .unwrap_or_else(|| err.to_string());
                return Err(msg);
            }
            Ok(())
        }
        Err(e) => Err(sanitize_user_error(&format!("couldn't {verb}: {e}"))),
    }
}
/// Look up the session title/summary from local persistence.
async fn lookup_session_title(session_id: &acp::SessionId) -> Option<String> {
    let summaries = xai_grok_shell::session::persistence::list_summaries(None)
        .await
        .ok()?;
    summaries
        .into_iter()
        .find(|s| s.info.id == *session_id)
        .and_then(|s| s.display_title_opt())
}
/// Format session info into a human-readable string.
///
/// Mirrors the TUI's `render_session_info` for pager display.
fn format_session_info(
    info: &SessionInfoResponse,
    title: Option<&str>,
    show_resolved_model: bool,
    is_api_key_auth: bool,
    api_key_env_set: bool,
) -> String {
    let session_id = &info.session_id;
    let cwd = &info.cwd;
    let model = info.data.model.as_deref().unwrap_or("unknown");
    let model_display = xai_grok_shell::session::model_display_name(
        info.data.model_display_name.as_deref(),
        model,
        info.data.resolved_model_id.as_deref(),
        show_resolved_model,
    );
    let ctx = &info.data.context;
    let used = ctx.used;
    let total = ctx.total;
    let pct = ctx.usage_pct;
    let title_line = match title {
        Some(t) => format!("  Title: {t}\n"),
        None => String::new(),
    };
    let model_hash_line = if xai_grok_shell::session::should_show_model_fingerprint(
        info.data.show_model_fingerprint,
        model,
    ) {
        info.data
            .model_fingerprint
            .as_deref()
            .map(|fp| format!("\n  Model Hash: {fp}"))
            .unwrap_or_default()
    } else {
        String::new()
    };
    let backend_line = info
        .data
        .api_backend
        .as_deref()
        .map(|b| format!("\n  API Backend: {b}"))
        .unwrap_or_default();
    let sandbox_line = match xai_grok_sandbox::profile_name() {
        Some(profile) => {
            let net = if xai_grok_sandbox::should_restrict_child_network() {
                " (network: restricted)"
            } else {
                ""
            };
            format!("\n  Sandbox: {profile}{net}")
        }
        None => String::new(),
    };
    let turn_line = format!("\n  Turn: {}", info.data.turn_index);
    let conversation_line = info
        .data
        .conversation_id
        .as_deref()
        .filter(|id| !id.is_empty())
        .map(|id| format!("\n  Conversation ID: {id}"))
        .unwrap_or_default();
    let version_display = xai_grok_version::display_version("");
    let auth_lines = format_auth_lines(is_api_key_auth, api_key_env_set);
    format!(
        "{title_line}  Shell version: {version_display}\n{auth_lines}  Session ID: {session_id}{conversation_line}\n  Working directory: {cwd}\n  Model: {model_display}{model_hash_line}{backend_line}{sandbox_line}{turn_line}\n  Context: {used} / {total} tokens ({pct}%)"
    )
}
/// Auth section for `/session-info` — active login method.
///
/// This reflects the process login / ACP auth method, not per-model sampling
/// credentials (a model `api_key`/`env_key` can still own the turn).
fn format_auth_lines(is_api_key_auth: bool, api_key_env_set: bool) -> String {
    if is_api_key_auth {
        let method = if api_key_env_set {
            "  Auth method: API key (XAI_API_KEY)\n"
        } else {
            "  Auth method: API key\n"
        };
        return format!(
            "{method}  Run `open-grok login` to use your SuperGrok subscription instead.\n"
        );
    }
    String::from("  Auth method: OAuth\n")
}
/// Build the single text content block for a plain `Effect::SendPrompt`.
///
/// Non-empty `skill_token_ranges` are stamped into the block `_meta` as
/// `skillTokenRanges: [[start, end], …]` so session replay restyles the echo
/// exactly like the composer highlighted it at submit time. Contract: the
/// offsets index this block's `text`, which is displayed verbatim — this
/// producer never combines them with a `displayText` override, and the
/// tracker ignores them when one is present. Empty ranges keep `meta: None`
/// — the legacy wire shape stays byte-identical. Extracted from the spawn
/// for testability.
fn plain_prompt_content_block(
    text: String,
    skill_token_ranges: &[std::ops::Range<usize>],
) -> acp::ContentBlock {
    let meta = if skill_token_ranges.is_empty() {
        None
    } else {
        let ranges: Vec<serde_json::Value> = skill_token_ranges
            .iter()
            .map(|r| serde_json::json!([r.start, r.end]))
            .collect();
        let mut map = acp::Meta::new();
        map.insert(
            crate::acp::meta::user_prompt_meta::SKILL_TOKEN_RANGES.into(),
            serde_json::Value::Array(ranges),
        );
        Some(map)
    };
    acp::ContentBlock::Text(acp::TextContent::new(text).meta(meta))
}
/// Build the `PromptRequest._meta` payload: `promptId` for notification /
/// response correlation, plus `screenMode` (`fullscreen` | `inline` |
/// `minimal`; headless stamps `"headless"` in its own path) so the shell can
/// attribute `prompt_submitted` telemetry to minimal vs. regular usage.
/// `screen_mode` is `None` only under `SessionFlags::default()` (tests); the
/// key is omitted then, keeping the legacy wire shape byte-identical.
/// Extracted from the spawns for testability.
fn prompt_request_meta(
    prompt_id: &str,
    screen_mode: Option<&'static str>,
) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    map.insert("promptId".into(), serde_json::Value::String(prompt_id.into()));
    if let Some(mode) = screen_mode {
        map.insert("screenMode".into(), serde_json::Value::String(mode.into()));
    }
    serde_json::Value::Object(map)
}
pub(crate) const REWIND_MODE_WIRE: &str = "conversation_only";
pub(crate) fn rewind_execute_params(
    session_id: &str,
    target_prompt_index: usize,
) -> serde_json::Value {
    serde_json::json!({
        "sessionId": session_id,
        "targetPromptIndex": target_prompt_index,
        "force": true,
        "mode": REWIND_MODE_WIRE,
    })
}
/// Send interjections oldest-first in one task so ACP order matches the effect vector.
pub(crate) fn spawn_ordered_interjects(
    tasks: &mut JoinSet<TaskResult>,
    acp_tx: &AcpAgentTx,
    agent_id: crate::app::agent::AgentId,
    session_id: acp::SessionId,
    items: Vec<(String, String, Option<Vec<acp::ContentBlock>>)>,
) {
    let tx = acp_tx.clone();
    tasks
        .spawn(async move {
            let mut pending: std::collections::VecDeque<_> = items.into();
            while let Some((text, interjection_id, blocks)) = pending.pop_front() {
                let params = build_interject_params(
                    &session_id,
                    &text,
                    &interjection_id,
                    blocks.as_deref(),
                );
                let request = acp::ExtRequest::new(
                    "x.ai/interject",
                    serde_json::value::to_raw_value(&params)
                        .expect("serialize interject params")
                        .into(),
                );
                if let Err(e) = acp_send(request, &tx).await {
                    let mut leftover = vec![(text, interjection_id, blocks)];
                    leftover.extend(pending);
                    return TaskResult::InterjectFailed {
                        agent_id,
                        error: sanitize_user_error(
                            &format!("couldn't send interjection: {e}"),
                        ),
                        remaining: leftover,
                    };
                }
            }
            TaskResult::InterjectQueued {
                agent_id,
            }
        });
}
/// Consume a leading `SendInterject` plus consecutive same-session ones; spawn them in order.
/// Returns `Some(effect)` when `first` was not an interject.
pub(crate) fn take_coalesced_interjects(
    first: Effect,
    rest: &mut std::iter::Peekable<impl Iterator<Item = Effect>>,
    tasks: &mut JoinSet<TaskResult>,
    acp_tx: &AcpAgentTx,
) -> Option<Effect> {
    let Effect::SendInterject { agent_id, session_id, text, interjection_id, blocks } = first
    else {
        return Some(first);
    };
    let mut items = vec![(text, interjection_id, blocks)];
    while let Some(
        Effect::SendInterject { agent_id: next_agent, session_id: next_session, .. },
    ) = rest.peek()
    {
        if *next_agent != agent_id || *next_session != session_id {
            break;
        }
        let Some(Effect::SendInterject { text, interjection_id, blocks, .. }) = rest
            .next() else {
            break;
        };
        items.push((text, interjection_id, blocks));
    }
    spawn_ordered_interjects(tasks, acp_tx, agent_id, session_id, items);
    None
}
/// Build the `x.ai/interject` params. The optional structured `content`
/// (text + images) is omitted ENTIRELY when `None` so the legacy wire
/// shape stays byte-identical. Extracted from the spawn for testability.
fn build_interject_params(
    session_id: &acp::SessionId,
    text: &str,
    interjection_id: &str,
    blocks: Option<&[acp::ContentBlock]>,
) -> serde_json::Value {
    let mut params = serde_json::json!({
        "sessionId": session_id.0.to_string(),
        "text": text,
        "interjectionId": interjection_id,
    });
    if let Some(blocks) = blocks {
        params["content"] = serde_json::to_value(blocks)
            .expect("serialize interject content");
    }
    params
}
#[cfg(test)]
mod kimi_serialization_invariant_tests {
    use super::{KimiMutationQueue, kimi_key_apply_owned_at_lock};

    #[tokio::test]
    async fn title_mutation_tickets_order_per_session_without_blocking_others() {
        let sid = agent_client_protocol::SessionId::new("title-ordered-test");
        let other = agent_client_protocol::SessionId::new("title-other-test");
        let mut first = super::title_mutation_ticket(&sid);
        let mut second = super::title_mutation_ticket(&sid);
        let mut independent = super::title_mutation_ticket(&other);
        first.wait_turn().await;
        independent.wait_turn().await;
        let (started_tx, mut started_rx) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            second.wait_turn().await;
            let _ = started_tx.send(());
        });
        assert!(tokio::time::timeout(std::time::Duration::from_millis(20), &mut started_rx).await.is_err());
        drop(first);
        tokio::time::timeout(std::time::Duration::from_secs(1), started_rx).await.unwrap().unwrap();
        task.await.unwrap();
    }

    #[tokio::test]
    async fn fifo_ticket_preserves_enqueue_order_when_successor_runs_first() {
        let queue = KimiMutationQueue::new();
        let mut first = queue.enqueue();
        let mut second = queue.enqueue();
        let (second_started_tx, second_started_rx) = tokio::sync::oneshot::channel();
        let (order_tx, mut order_rx) = tokio::sync::mpsc::unbounded_channel();
        let second_order_tx = order_tx.clone();
        let second_task = tokio::spawn(async move {
            let _ = second_started_tx.send(());
            second.wait_turn().await;
            second_order_tx.send(2).expect("order receiver alive");
        });

        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            second_started_rx,
        )
        .await
        .expect("successor task scheduled")
        .expect("successor start sender alive");
        tokio::task::yield_now().await;
        assert!(matches!(
            order_rx.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));

        let first_task = tokio::spawn(async move {
            first.wait_turn().await;
            order_tx.send(1).expect("order receiver alive");
        });
        assert_eq!(
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                order_rx.recv(),
            )
            .await
            .expect("first ticket completed"),
            Some(1),
        );
        assert_eq!(
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                order_rx.recv(),
            )
            .await
            .expect("second ticket completed"),
            Some(2),
        );
        first_task.await.expect("first task joined");
        second_task.await.expect("second task joined");
    }

    #[tokio::test]
    async fn aborted_middle_ticket_neither_bypasses_head_nor_wedges_successor() {
        let queue = KimiMutationQueue::new();
        let mut first = queue.enqueue();
        let mut second = queue.enqueue();
        let mut third = queue.enqueue();
        let (first_started_tx, first_started_rx) = tokio::sync::oneshot::channel();
        let (release_first_tx, release_first_rx) = tokio::sync::oneshot::channel();
        let first_task = tokio::spawn(async move {
            first.wait_turn().await;
            let _ = first_started_tx.send(());
            let _ = release_first_rx.await;
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            first_started_rx,
        )
        .await
        .expect("head ticket started")
        .expect("head start sender alive");

        let (second_scheduled_tx, second_scheduled_rx) = tokio::sync::oneshot::channel();
        let second_task = tokio::spawn(async move {
            let _ = second_scheduled_tx.send(());
            second.wait_turn().await;
            std::future::pending::<()>().await;
        });
        let (third_scheduled_tx, third_scheduled_rx) = tokio::sync::oneshot::channel();
        let (third_completed_tx, mut third_completed_rx) =
            tokio::sync::mpsc::unbounded_channel();
        let third_task = tokio::spawn(async move {
            let _ = third_scheduled_tx.send(());
            third.wait_turn().await;
            third_completed_tx.send(()).expect("completion receiver alive");
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            async {
                second_scheduled_rx.await.expect("second task alive");
                third_scheduled_rx.await.expect("third task alive");
            },
        )
        .await
        .expect("waiting tasks scheduled");

        second_task.abort();
        assert!(second_task.await.expect_err("second task aborted").is_cancelled());
        tokio::task::yield_now().await;
        assert!(matches!(
            third_completed_rx.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));

        let _ = release_first_tx.send(());
        first_task.await.expect("head task joined");
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            third_completed_rx.recv(),
        )
        .await
        .expect("successor did not wedge")
        .expect("successor completion sender alive");
        third_task.await.expect("successor task joined");
    }

    #[test]
    fn reverse_lock_acquisition_does_not_restore_a_stale_active_key_profile() {
        // A newer endpoint operation owns the global active-apply token and
        // can acquire/finish the lock before this older key task. The older
        // task still owns its service-local key token, but must not rewrite
        // the selector or runtime profile after storing that independent key.
        assert!(!kimi_key_apply_owned_at_lock(true, true, false));
    }

    #[test]
    fn started_active_key_apply_keeps_ownership_snapshot_until_completion() {
        assert!(kimi_key_apply_owned_at_lock(true, true, true));
        // Inactive credential writes never participate in the global active
        // apply channel.
        assert!(kimi_key_apply_owned_at_lock(false, true, false));
    }
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod active_registry_warning_tests {
    use super::*;

    #[test]
    fn corrupt_registry_registration_creates_visible_warning() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("active_sessions.json"), b"bad registry").unwrap();
        let registration = xai_grok_shell::active_sessions::register_reporting_in(
            root.path(),
            xai_grok_shell::active_sessions::ActiveSession {
                session_id: "warning-test".into(),
                pid: std::process::id(),
                cwd: "/tmp".into(),
                opened_at: chrono::Utc::now(),
            },
        );
        let warning = active_session_registration_warning(registration).unwrap();
        assert!(warning.contains("corrupted"));
        assert!(warning.contains("active_sessions.json.corrupt"));
        assert_eq!(std::fs::read(root.path().join("active_sessions.json.corrupt")).unwrap(), b"bad registry");
        assert!(active_session_registration_warning(Ok(None)).is_none());
    }
}
