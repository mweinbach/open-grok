use super::*;

pub(super) struct TurnSubagentScopeGuard {
    current_prompt_id: std::sync::Arc<std::sync::Mutex<Option<String>>>,
    prompt_id: String,
}

impl TurnSubagentScopeGuard {
    pub(super) fn new(
        current_prompt_id: std::sync::Arc<std::sync::Mutex<Option<String>>>,
        prompt_id: String,
    ) -> Self {
        Self {
            current_prompt_id,
            prompt_id,
        }
    }
}

impl Drop for TurnSubagentScopeGuard {
    fn drop(&mut self) {
        let mut current_prompt_id = self
            .current_prompt_id
            .lock()
            .expect("current_prompt_id mutex poisoned");
        if current_prompt_id.as_deref() == Some(self.prompt_id.as_str()) {
            *current_prompt_id = None;
        }
    }
}

pub(super) struct TurnActiveGuard(Option<Arc<std::sync::atomic::AtomicBool>>);

impl TurnActiveGuard {
    pub(super) fn activate(flag: Option<&Arc<std::sync::atomic::AtomicBool>>) -> Self {
        if let Some(flag) = flag {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Self(flag.cloned())
    }
}

impl Drop for TurnActiveGuard {
    fn drop(&mut self) {
        if let Some(flag) = &self.0 {
            flag.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

pub(crate) struct TurnInputRequest {
    pub(crate) prompt_id: String,
    pub(crate) input_origin: InputOrigin,
    pub(crate) prompt_blocks: Vec<ContentBlock>,
    pub(crate) prompt_mode: PromptMode,
    pub(crate) trace_gcs_config: Option<crate::session::repo_changes::TraceExportConfig>,
    pub(crate) artifact_tracker: Option<crate::upload::manifest::ArtifactTracker>,
    pub(crate) client_identifier: Option<String>,
    pub(crate) screen_mode: Option<String>,
    pub(crate) verbatim: bool,
    pub(crate) send_now: bool,
    pub(crate) json_schema: Option<serde_json::Value>,
    pub(crate) persist_ack: Option<oneshot::Sender<()>>,
    pub(crate) parsed_prompt_tx: Option<oneshot::Sender<ParsedPromptInfo>>,
    pub(crate) traceparent: Option<String>,
}

pub(super) type TaskIdentity = std::rc::Rc<()>;

pub(crate) struct TurnCompletionMsg {
    pub(crate) prompt_id: String,
    pub(crate) epoch: TurnEpoch,
    pub(super) task_identity: TaskIdentity,
    pub(crate) result: PromptTurnResult,
    pub(crate) elapsed_ms: Option<u64>,
    #[cfg(test)]
    pub(crate) processed: Option<tokio::sync::oneshot::Sender<()>>,
}

#[derive(Debug)]
pub(super) enum FinalizationBinding {
    Task {
        prompt_id: String,
        epoch: TurnEpoch,
        task_identity: TaskIdentity,
    },
    NoTask(Option<String>),
}

impl FinalizationBinding {
    pub(super) fn epoch(&self) -> Option<TurnEpoch> {
        match self {
            Self::Task { epoch, .. } => Some(*epoch),
            Self::NoTask(_) => None,
        }
    }

    fn matches_task(&self, task: &AgentTask) -> bool {
        matches!(self, Self::Task { prompt_id, epoch, task_identity }
            if task.prompt_id == *prompt_id && task.epoch == *epoch
                && TaskIdentity::ptr_eq(&task.identity, task_identity))
    }
}

pub(in crate::session) struct FinalizationGate {
    next_token: u64,
    /// `0` means inactive; any non-zero value is the active lease token.
    /// Shared via `Arc<AtomicU64>` so `FinalizationLease::drop` can release
    /// an abandoned lease lock-free without ever clearing a newer lease.
    active: Arc<std::sync::atomic::AtomicU64>,
}

impl Default for FinalizationGate {
    fn default() -> Self {
        Self {
            next_token: 0,
            active: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }
}

#[cfg(test)]
mod finalization_tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn abort_cancels_only_the_live_turns_code_mode_owner() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let first = super::super::support::running_task_stub("first");
                let next = super::super::support::running_task_stub("next");
                first.abort();
                assert!(first.code_mode_owner.is_cancelled());
                assert!(!next.code_mode_owner.is_cancelled());

                let finished = tokio::task::spawn_local(async {});
                let completed = AgentTask::new("completed", finished.abort_handle());
                finished.await.unwrap();
                completed.abort();
                assert!(!completed.code_mode_owner.is_cancelled());
                next.abort();
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stale_spawn_identity_cannot_finalize_reused_prompt_and_epoch() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, _) = super::super::support::build_actor().await;
                let mut state = actor.state.lock().await;
                state
                    .pending_inputs
                    .push_back(super::super::support::user_item("same", "owner"));
                let old = super::super::support::running_task_stub("same");
                let old_identity = old.identity.clone();
                let epoch = old.epoch;
                state.running_task = Some(super::super::support::running_task_stub("same"));
                assert!(
                    state
                        .claim_task_finalization("same", epoch, &old_identity)
                        .is_none()
                );
                assert!(!state.finalization_gate.is_active());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn completion_and_cancel_share_one_exclusive_finalization_lease() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, _) = super::super::support::build_actor().await;
                let mut state = actor.state.lock().await;
                state
                    .pending_inputs
                    .push_back(super::super::support::user_item("turn", "owner"));
                let task = super::super::support::running_task_stub("turn");
                let identity = task.identity.clone();
                let epoch = task.epoch;
                state.running_task = Some(task);
                let mut lease = state
                    .claim_task_finalization("turn", epoch, &identity)
                    .unwrap();
                assert!(state.claim_cancel_finalization().is_none());
                assert!(state.finalization_binding_is_current(&lease));
                assert!(!state.finish_finalization(&mut lease));
                assert!(state.release_finalizing_task(&lease));
                state.pending_inputs.pop_front();
                assert!(state.finish_finalization(&mut lease));
                assert!(!state.finalization_gate.is_active());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn finalization_cannot_release_a_replacement_task() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, _) = super::super::support::build_actor().await;
                let mut state = actor.state.lock().await;
                state
                    .pending_inputs
                    .push_back(super::super::support::user_item("turn", "owner"));
                state.running_task = Some(super::super::support::running_task_stub("turn"));
                let mut lease = state.claim_cancel_finalization().unwrap();
                let original = state.running_task.take();
                state.running_task = Some(super::super::support::running_task_stub("turn"));
                assert!(!state.finalization_binding_is_current(&lease));
                assert!(!state.release_finalizing_task(&lease));
                assert!(state.running_task.is_some());
                state.running_task = original;
                assert!(state.release_finalizing_task(&lease));
                assert!(state.finish_finalization(&mut lease));
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropping_unfinished_finalization_lease_releases_gate_without_clearing_successor() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, _) = super::super::support::build_actor().await;
                let mut state = actor.state.lock().await;
                let lease1 = state.claim_cancel_finalization().unwrap();
                assert!(state.finalization_gate.is_active());
                drop(lease1);
                assert!(
                    !state.finalization_gate.is_active(),
                    "dropping an unfinished FinalizationLease must release the gate"
                );
                let mut lease2 = state.claim_cancel_finalization().unwrap();
                assert!(state.finalization_gate.is_active());
                assert!(state.finish_finalization(&mut lease2));
                assert!(!state.finalization_gate.is_active());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn finish_finalization_lease_releases_gate_on_replacement_task_mismatch() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, _) = super::super::support::build_actor().await;
                let mut lease = {
                    let mut state = actor.state.lock().await;
                    state
                        .pending_inputs
                        .push_back(super::super::support::user_item("turn", "owner"));
                    state.running_task = Some(super::super::support::running_task_stub("turn"));
                    let lease = state.claim_cancel_finalization().unwrap();
                    // Swap in a replacement task so release_finalizing_task fails.
                    state.running_task = Some(super::super::support::running_task_stub("turn"));
                    lease
                };
                assert!(!actor.finish_finalization_lease(&mut lease).await);
                assert!(
                    !actor.state.lock().await.finalization_gate.is_active(),
                    "gate must be released on binding mismatch without touching replacement task"
                );
                assert!(actor.state.lock().await.running_task.is_some());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancel_binding_mismatch_releases_finalization_gate() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (actor, _) = super::super::support::build_actor().await;
                let mut state = actor.state.lock().await;
                // Idle cancel claims NoTask(None).
                let mut lease = state.claim_cancel_finalization().unwrap();
                // A prompt arrives concurrently, invalidating NoTask(None).
                state
                    .pending_inputs
                    .push_back(super::super::support::user_item("late-prompt", "owner"));
                assert!(!state.finalization_binding_is_current(&lease));
                assert!(state.release_finalization_gate(&mut lease));
                assert!(!state.finalization_gate.is_active());
                let mut next = state.claim_cancel_finalization().unwrap();
                assert!(state.finish_finalization(&mut next));
            })
            .await;
    }
}

impl FinalizationGate {
    fn claim(&mut self, binding: FinalizationBinding) -> Option<FinalizationLease> {
        if self.is_active() {
            return None;
        }
        self.next_token = self.next_token.wrapping_add(1);
        if self.next_token == 0 {
            self.next_token = 1;
        }
        let token = self.next_token;
        self.active
            .store(token, std::sync::atomic::Ordering::Release);
        Some(FinalizationLease {
            token,
            binding,
            active: Arc::clone(&self.active),
            is_finished: false,
        })
    }

    fn release_token(&self, token: u64) -> bool {
        self.active
            .compare_exchange(
                token,
                0,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
    }

    pub(super) fn is_active(&self) -> bool {
        self.active.load(std::sync::atomic::Ordering::Acquire) != 0
    }
}

impl State {
    fn front_prompt_id(&self) -> Option<&str> {
        self.pending_inputs
            .front()
            .map(|item| item.prompt_id.as_str())
    }

    pub(super) fn claim_task_finalization(
        &mut self,
        prompt_id: &str,
        epoch: TurnEpoch,
        task_identity: &TaskIdentity,
    ) -> Option<FinalizationLease> {
        let binding = FinalizationBinding::Task {
            prompt_id: prompt_id.to_owned(),
            epoch,
            task_identity: task_identity.clone(),
        };
        if self.front_prompt_id() != Some(prompt_id)
            || !self
                .running_task
                .as_ref()
                .is_some_and(|task| binding.matches_task(task))
        {
            return None;
        }
        self.finalization_gate.claim(binding)
    }

    pub(super) fn claim_cancel_finalization(&mut self) -> Option<FinalizationLease> {
        let binding = match self.running_task.as_ref() {
            Some(task) => {
                if self.front_prompt_id() != Some(task.prompt_id.as_str()) {
                    return None;
                }
                FinalizationBinding::Task {
                    prompt_id: task.prompt_id.clone(),
                    epoch: task.epoch,
                    task_identity: task.identity.clone(),
                }
            }
            None => FinalizationBinding::NoTask(self.front_prompt_id().map(str::to_owned)),
        };
        self.finalization_gate.claim(binding)
    }

    fn finalization_matches(&self, lease: &FinalizationLease) -> bool {
        self.finalization_gate
            .active
            .load(std::sync::atomic::Ordering::Acquire)
            == lease.token
    }

    pub(super) fn finalization_binding_is_current(&self, lease: &FinalizationLease) -> bool {
        self.finalization_matches(lease)
            && match &lease.binding {
                FinalizationBinding::Task { prompt_id, .. } => {
                    self.front_prompt_id() == Some(prompt_id.as_str())
                        && self
                            .running_task
                            .as_ref()
                            .is_some_and(|task| lease.binding.matches_task(task))
                }
                FinalizationBinding::NoTask(prompt_id) => {
                    self.running_task.is_none() && self.front_prompt_id() == prompt_id.as_deref()
                }
            }
    }

    pub(super) fn release_finalizing_task(&mut self, lease: &FinalizationLease) -> bool {
        if !self.finalization_matches(lease) {
            return false;
        }
        self.running_task
            .take_if(|task| lease.binding.matches_task(task))
            .is_some()
    }

    pub(super) fn release_finalization_gate(&mut self, lease: &mut FinalizationLease) -> bool {
        if self.finalization_gate.release_token(lease.token) {
            lease.is_finished = true;
            true
        } else {
            false
        }
    }

    pub(super) fn finish_finalization(&mut self, lease: &mut FinalizationLease) -> bool {
        if !self.finalization_matches(lease) || self.running_task.is_some() {
            return false;
        }
        self.release_finalization_gate(lease)
    }
}

#[must_use = "a committed finalization lease must be finished"]
pub(super) struct FinalizationLease {
    token: u64,
    pub(super) binding: FinalizationBinding,
    active: Arc<std::sync::atomic::AtomicU64>,
    is_finished: bool,
}

impl Drop for FinalizationLease {
    fn drop(&mut self) {
        if !self.is_finished {
            let released = self
                .active
                .compare_exchange(
                    self.token,
                    0,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok();
            tracing::error!(
                token = self.token,
                binding = ?self.binding,
                released,
                "committed turn finalization dropped before exact release"
            );
        }
    }
}

pub(crate) struct AgentTask {
    pub(crate) prompt_id: String,
    pub(super) epoch: TurnEpoch,
    pub(super) identity: TaskIdentity,
    /// Chat timeline boundary before this task is allowed to run.
    pub(super) prompt_index_at_start: usize,
    code_mode_owner: tokio_util::sync::CancellationToken,
    pub(crate) handle: tokio::task::AbortHandle,
    pub(crate) started_at: std::time::Instant,
    delivery_scope: Option<xai_grok_tools::notification::BackgroundDeliveryScope>,
}

pub(crate) fn elapsed_ms_saturating(start: std::time::Instant, now: std::time::Instant) -> u64 {
    u64::try_from(now.saturating_duration_since(start).as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod elapsed_ms_tests {
    use super::elapsed_ms_saturating;

    #[test]
    fn elapsed_ms_saturating_uses_injected_instants() {
        let start = std::time::Instant::now();
        let later = start + std::time::Duration::from_millis(42);
        assert_eq!(elapsed_ms_saturating(start, later), 42);
        assert_eq!(elapsed_ms_saturating(later, start), 0);
    }
}

impl SessionActor {
    /// Bind nested Code Mode work to the exact live turn that receives it.
    pub(crate) async fn current_code_mode_turn_owner(
        &self,
    ) -> Option<tokio_util::sync::CancellationToken> {
        self.state
            .lock()
            .await
            .running_task
            .as_ref()
            .filter(|task| !task.handle.is_finished())
            .map(|task| task.code_mode_owner.clone())
    }

    pub(super) async fn clear_pinned_prompt_if_current(&self, prompt_id: &str) {
        let cleared = {
            let mut current = self
                .current_prompt_id
                .lock()
                .expect("current_prompt_id mutex poisoned");
            if current.as_deref() == Some(prompt_id) {
                *current = None;
                true
            } else {
                false
            }
        };
        if !cleared {
            return;
        }
        let prompt_id = prompt_id.to_owned();
        self.agent
            .borrow()
            .tool_bridge()
            .update_resources_with(move |resources| {
                use xai_grok_tools::implementations::grok_build::task::types::CurrentPromptIdResource;
                if resources
                    .get::<CurrentPromptIdResource>()
                    .is_some_and(|current| current.0 == prompt_id)
                {
                    resources.insert(CurrentPromptIdResource(String::new()));
                }
            })
            .await;
    }

    pub(super) async fn clear_exact_turn_resources(&self, prompt_id: &str) {
        {
            let mut current = self
                .current_prompt_id
                .lock()
                .expect("current_prompt_id mutex poisoned");
            if current.as_deref() == Some(prompt_id) {
                *current = None;
            }
        }
        self.tool_context
            .goal_loop_active_gate
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let prompt_id = prompt_id.to_owned();
        self.agent
            .borrow()
            .tool_bridge()
            .update_resources_with(move |resources| {
                use xai_grok_tools::implementations::grok_build::task::types::{
                    CurrentPromptIdResource, GoalLoopActive,
                };
                if resources
                    .get::<CurrentPromptIdResource>()
                    .is_some_and(|current| current.0 == prompt_id)
                {
                    resources.insert(CurrentPromptIdResource(String::new()));
                }
                resources.insert(GoalLoopActive(false));
            })
            .await;
    }

    pub(super) async fn finish_finalization_lease(&self, lease: &mut FinalizationLease) -> bool {
        if matches!(lease.binding, FinalizationBinding::Task { .. }) {
            let mut state = self.state.lock().await;
            if !state.release_finalizing_task(lease) {
                state.release_finalization_gate(lease);
                return false;
            }
        }
        if let FinalizationBinding::Task { prompt_id, .. } = &lease.binding {
            self.clear_exact_turn_resources(prompt_id).await;
        } else if let FinalizationBinding::NoTask(Some(prompt_id)) = &lease.binding {
            self.clear_pinned_prompt_if_current(prompt_id).await;
        }
        let mut state = self.state.lock().await;
        if state.finish_finalization(lease) {
            true
        } else {
            state.release_finalization_gate(lease);
            false
        }
    }
}

impl AgentTask {
    #[cfg(test)]
    pub(crate) fn new(prompt_id: &str, handle: tokio::task::AbortHandle) -> Self {
        Self::new_at_epoch(prompt_id, TurnEpoch::default(), handle)
    }

    #[cfg(test)]
    pub(super) fn new_at_epoch(
        prompt_id: &str,
        epoch: TurnEpoch,
        handle: tokio::task::AbortHandle,
    ) -> Self {
        Self {
            prompt_id: prompt_id.to_string(),
            epoch,
            identity: TaskIdentity::new(()),
            prompt_index_at_start: 0,
            code_mode_owner: tokio_util::sync::CancellationToken::new(),
            handle,
            started_at: std::time::Instant::now(),
            delivery_scope: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_test_delivery_scope(
        mut self,
        scope: xai_grok_tools::notification::BackgroundDeliveryScope,
    ) -> Self {
        self.delivery_scope = Some(scope);
        self
    }

    pub(super) fn new_prompt(
        session: Arc<SessionActor>,
        request: TurnInputRequest,
        epoch: TurnEpoch,
        prompt_index_at_start: usize,
        completion_tx: mpsc::UnboundedSender<TurnCompletionMsg>,
    ) -> Self {
        let started_at = std::time::Instant::now();
        let identity = TaskIdentity::new(());
        let code_mode_owner = tokio_util::sync::CancellationToken::new();
        let delivery_guard = session
            .rebuild_spec
            .tools_notification_handle
            .begin_turn_delivery_for_mode(request.screen_mode.as_deref() == Some("headless"));
        let delivery_scope = delivery_guard.scope();
        Self {
            prompt_id: request.prompt_id.clone(),
            epoch,
            identity: identity.clone(),
            prompt_index_at_start,
            code_mode_owner: code_mode_owner.clone(),
            handle: xai_grok_telemetry::session_ctx::spawn_local_in_session_ctx(
                crate::session::code_mode::CODE_MODE_TURN_OWNER.scope(
                    code_mode_owner,
                    run_task(
                        session,
                        request,
                        epoch,
                        identity,
                        completion_tx,
                        started_at,
                        delivery_guard,
                    ),
                ),
            )
            .abort_handle(),
            started_at,
            delivery_scope: Some(delivery_scope),
        }
    }

    pub(super) fn abort(&self) {
        if let Some(scope) = &self.delivery_scope {
            scope.revoke();
        }
        if !self.handle.is_finished() {
            self.code_mode_owner.cancel();
            self.handle.abort();
        }
    }
}

pub(crate) struct TaskSlot<Output> {
    handle: std::cell::Cell<Option<tokio::task::JoinHandle<Output>>>,
}

impl<Output> TaskSlot<Output> {
    pub(crate) fn new() -> Self {
        Self {
            handle: std::cell::Cell::new(None),
        }
    }

    pub(crate) fn arm(&self, handle: tokio::task::JoinHandle<Output>) {
        if let Some(old) = self.handle.take() {
            old.abort();
        }
        self.handle.set(Some(handle));
    }

    pub(crate) fn take(&self) -> Option<tokio::task::JoinHandle<Output>> {
        self.handle.take()
    }

    pub(crate) fn cancel(&self) {
        if let Some(old) = self.handle.take() {
            old.abort();
        }
    }
}

async fn run_task(
    session: Arc<SessionActor>,
    request: TurnInputRequest,
    epoch: TurnEpoch,
    task_identity: TaskIdentity,
    completion_tx: mpsc::UnboundedSender<TurnCompletionMsg>,
    started_at: std::time::Instant,
    delivery_guard: xai_grok_tools::notification::BackgroundDeliveryGuard,
) {
    let prompt_id = request.prompt_id.clone();
    let headless = request.screen_mode.as_deref() == Some("headless");
    let delivery_scope = delivery_guard.scope();
    let mut result = session.handle_turn_input(request).await;
    if headless {
        // The headless client can start its configured timeout only once the
        // model is done, even if a lifecycle receipt itself never arrives.
        if let Ok(params) =
            serde_json::value::to_raw_value(&serde_json::json!({ "prompt_id": &prompt_id }))
        {
            session
                .notifications
                .gateway
                .forward_fire_and_forget(acp::ExtNotification::new(
                    "x.ai/background_delivery_waiting",
                    params.into(),
                ));
        }
    }
    // A yielded cell can wait for the next active turn before it even
    // invokes a tool. Headless has no next user turn, so fail and stop it
    // rather than deadlock this turn's delivery barrier.
    let unfinished_cell = headless
        && session
            .rebuild_spec
            .code_mode_runtime
            .current()
            .has_live_cells();
    if unfinished_cell {
        if result.is_ok() {
            result = Err(acp::Error::internal_error().data(
                "Code Mode still has a yielded cell; wait for it to finish before ending a headless turn".to_owned(),
            ));
        }
        match tokio::time::timeout(
            std::time::Duration::from_secs(2),
            session.rebuild_spec.code_mode_runtime.reset(),
        )
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::warn!(%error, "failed to reset unfinished headless Code Mode cell")
            }
            Err(_) => tracing::warn!("timed out resetting unfinished headless Code Mode cell"),
        }
    } else if let Err(error) = delivery_scope
        .wait_bounded(std::time::Duration::from_secs(30))
        .await
    {
        tracing::warn!(%error, "background lifecycle delivery failed before turn completion");
        if result.is_ok() {
            result = Err(acp::Error::internal_error()
                .data(format!("background lifecycle delivery failed: {error}")));
        }
    }
    let elapsed_ms = elapsed_ms_saturating(started_at, std::time::Instant::now());
    let _ = completion_tx.send(TurnCompletionMsg {
        prompt_id,
        epoch,
        task_identity,
        result,
        elapsed_ms: Some(elapsed_ms),
        #[cfg(test)]
        processed: None,
    });
}

#[cfg(test)]
mod task_slot_tests {
    use super::TaskSlot;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    fn arm_counter(slot: &TaskSlot<()>, fired: &Arc<AtomicUsize>, by: usize) {
        let flag = Arc::clone(fired);
        slot.arm(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(60)).await;
            flag.fetch_add(by, Ordering::SeqCst);
        }));
    }

    #[tokio::test(start_paused = true)]
    async fn armed_task_fires_after_delay() {
        let fired = Arc::new(AtomicUsize::new(0));
        let slot: TaskSlot<()> = TaskSlot::new();
        arm_counter(&slot, &fired, 1);

        let task = slot.take().expect("task armed");
        tokio::time::advance(Duration::from_secs(61)).await;
        let _ = task.await;

        assert_eq!(fired.load(Ordering::SeqCst), 1, "armed task must fire");
    }

    #[tokio::test(start_paused = true)]
    async fn cancel_aborts_pending_task() {
        let fired = Arc::new(AtomicUsize::new(0));
        let slot: TaskSlot<()> = TaskSlot::new();
        arm_counter(&slot, &fired, 1);

        tokio::time::advance(Duration::from_secs(30)).await;
        slot.cancel();
        assert!(slot.take().is_none(), "cancel must clear the slot");
        tokio::time::advance(Duration::from_secs(120)).await;
        tokio::task::yield_now().await;

        assert_eq!(
            fired.load(Ordering::SeqCst),
            0,
            "cancelled task must not fire"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn rearm_aborts_previous_task() {
        let fired = Arc::new(AtomicUsize::new(0));
        let slot: TaskSlot<()> = TaskSlot::new();
        arm_counter(&slot, &fired, 1);
        arm_counter(&slot, &fired, 10);

        let task = slot.take().expect("task armed");
        tokio::time::advance(Duration::from_secs(61)).await;
        let _ = task.await;
        tokio::task::yield_now().await;

        assert_eq!(
            fired.load(Ordering::SeqCst),
            10,
            "only the re-armed task fires"
        );
    }
}
