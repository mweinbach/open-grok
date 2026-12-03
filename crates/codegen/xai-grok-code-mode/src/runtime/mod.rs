mod callbacks;
mod value;

use std::collections::HashMap;
use std::collections::VecDeque;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc as std_mpsc;
use std::task::Context;
use std::task::Poll;
use std::task::Wake;
use std::task::Waker;
use std::thread;

use psychoscript::Clock;
use psychoscript::HostValue;
use psychoscript::Limits;
use psychoscript::ProgramOptions;
use psychoscript::RunOutcome;
use psychoscript::Runtime;
use serde_json::Value as JsonValue;
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use xai_grok_code_mode_protocol::CodeModeToolKind;
use xai_grok_code_mode_protocol::EnabledToolMetadata;
use xai_grok_code_mode_protocol::ExecuteRequest;
use xai_grok_code_mode_protocol::FunctionCallOutputContentItem;
use xai_grok_code_mode_protocol::NestedToolProgress;
use xai_grok_code_mode_protocol::ToolName;
use xai_grok_code_mode_protocol::enabled_tool_metadata;

use crate::TaskFailureHandler;

/// Maximum reachable PsychoScript VM heap per cell (256 MiB).
const MAX_CELL_HEAP_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum retained output bytes inside the PsychoScript VM per cell (16 MiB).
const MAX_CELL_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum total thread CPU time per cell across resumes (2 minutes; also caps
/// cumulative wall-clock wait backstop at 10x = 20 minutes under `Clock::ThreadCpu`).
pub(crate) const MAX_CELL_CPU_TIMEOUT_MS: u64 = 120_000;
/// Maximum continuous thread CPU compute slice without awaiting the host (30 seconds).
pub(crate) const MAX_CELL_CPU_SLICE_MS: u64 = 30_000;
/// Maximum concurrent active `setTimeout` timers per cell.
pub(crate) const MAX_ACTIVE_TIMEOUTS_PER_CELL: usize = 256;
/// Maximum clamped `setTimeout` delay (24 hours).
pub(crate) const MAX_TIMEOUT_DELAY_MS: u64 = 24 * 60 * 60 * 1000;
/// Maximum stored entries in session storage.
pub(crate) const MAX_STORED_ENTRIES: usize = 256;
/// Maximum total serialized bytes in session storage (4 MiB).
pub(crate) const MAX_STORED_TOTAL_BYTES: usize = 4 * 1024 * 1024;
/// Maximum single `image()` / `generatedImage()` data URI byte length (8 MiB).
pub(crate) const MAX_IMAGE_ITEM_BYTES: usize = 8 * 1024 * 1024;
/// Maximum image output items emitted per cell.
pub(crate) const MAX_IMAGE_ITEMS_PER_CELL: usize = 16;
/// Maximum total image output bytes emitted per cell (32 MiB).
pub(crate) const MAX_TOTAL_IMAGE_BYTES_PER_CELL: usize = 32 * 1024 * 1024;
/// Maximum single `notify()` payload byte length (64 KiB).
pub(crate) const MAX_NOTIFY_TEXT_BYTES: usize = 64 * 1024;
/// Maximum `notify()` calls per cell.
pub(crate) const MAX_NOTIFICATIONS_PER_CELL: usize = 64;
/// Maximum total `notify()` payload bytes per cell (256 KiB).
pub(crate) const MAX_TOTAL_NOTIFY_BYTES_PER_CELL: usize = 256 * 1024;
/// Maximum total `text()` output bytes per cell (16 MiB).
pub(crate) const MAX_TEXT_OUTPUT_BYTES_PER_CELL: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub(crate) struct RuntimeCpuLimits {
    pub(crate) timeout_ms: u64,
    pub(crate) slice_ms: u64,
}

impl Default for RuntimeCpuLimits {
    fn default() -> Self {
        Self {
            timeout_ms: MAX_CELL_CPU_TIMEOUT_MS,
            slice_ms: MAX_CELL_CPU_SLICE_MS,
        }
    }
}

pub(crate) fn stored_entry_bytes(key: &str, value: &JsonValue) -> usize {
    key.len()
        .saturating_add(serde_json::to_vec(value).map_or(0, |bytes| bytes.len()))
}

pub(crate) fn stored_map_total_bytes(values: &HashMap<String, JsonValue>) -> usize {
    values.iter().fold(0usize, |acc, (key, value)| {
        acc.saturating_add(stored_entry_bytes(key, value))
    })
}

pub(crate) fn stored_writes_fit(
    existing: &HashMap<String, JsonValue>,
    writes: &HashMap<String, JsonValue>,
) -> bool {
    let mut entry_count = existing.len();
    let mut total_bytes = stored_map_total_bytes(existing);
    for (key, value) in writes {
        let new_bytes = stored_entry_bytes(key, value);
        if let Some(previous) = existing.get(key) {
            total_bytes = total_bytes
                .saturating_sub(stored_entry_bytes(key, previous))
                .saturating_add(new_bytes);
        } else {
            entry_count = entry_count.saturating_add(1);
            total_bytes = total_bytes.saturating_add(new_bytes);
        }
        if entry_count > MAX_STORED_ENTRIES || total_bytes > MAX_STORED_TOTAL_BYTES {
            return false;
        }
    }
    entry_count <= MAX_STORED_ENTRIES && total_bytes <= MAX_STORED_TOTAL_BYTES
}

/// Prelude evaluated before user code inside an isolated IIFE.
///
/// The one-shot `__cm_bootstrap()` host global is consumed immediately and
/// closed over inside the prelude so user code cannot reach internal host hooks.
/// User source runs inside a nested `async` IIFE so top-level `await`, `return`,
/// and lexical declarations work without colliding with the outer helpers.
const PRELUDE_PREFIX: &str = r#"const {
  tools,
  ALL_TOOLS,
  setTimeout,
  clearTimeout,
  text,
  image,
  generatedImage,
  store,
  load,
  notify,
  yield_control,
  exit,
  Intl,
  globalThis,
} = (() => {
  const __cm = __cm_bootstrap();
  __cm.keepAlive();
  const __serializeText = (value) => {
    const t = typeof value;
    if (
      value === null ||
      t === "undefined" ||
      t === "boolean" ||
      t === "number" ||
      t === "bigint" ||
      t === "string"
    ) {
      return String(value);
    }
    const json = JSON.stringify(value);
    return json === undefined ? String(value) : json;
  };
  const tools = Object.create(null);
  const toolNames = __cm.toolNames;
  for (let i = 0; i < toolNames.length; i++) {
    const index = i;
    tools[toolNames[index]] = function (input) {
      let encoded;
      if (arguments.length > 0) {
        const json = JSON.stringify(input);
        encoded = json === undefined ? undefined : json;
      }
      const callId = __cm.toolStart(index, encoded);
      const promise = __cm.toolWait(callId);
      let activeHandler = null;
      let pumping = false;
      return {
        then(onFulfilled, onRejected) {
          return promise.then(onFulfilled, onRejected);
        },
        catch(onRejected) {
          return promise.catch(onRejected);
        },
        finally(onFinally) {
          return promise.finally(onFinally);
        },
        onProgress(handler) {
          if (typeof handler !== "function") {
            throw new TypeError("onProgress expects a handler function");
          }
          activeHandler = handler;
          const buffered = __cm.registerProgress(callId);
          for (let j = 0; j < buffered.length; j++) {
            try {
              activeHandler(buffered[j]);
            } catch (_) {}
          }
          if (!pumping) {
            pumping = true;
            (async () => {
              while (true) {
                const chunk = await __cm.nextProgress(callId);
                if (chunk === null) {
                  break;
                }
                const fn = activeHandler;
                if (fn) {
                  try {
                    fn(chunk);
                  } catch (_) {}
                }
                __cm.ackProgress(callId);
              }
            })();
          }
        },
      };
    };
  }
  const ALL_TOOLS = __cm.allTools;
  const setTimeout = function setTimeout(callback, delay) {
    if (typeof callback !== "function") {
      throw new TypeError("setTimeout expects a function callback");
    }
    const numericDelay = arguments.length > 1 ? Number(delay) : 0;
    const id = __cm.scheduleTimeout(numericDelay);
    __cm.waitTimeout(id).then((fired) => {
      if (fired) {
        try {
          callback();
        } catch (err) {
          const msg =
            err && typeof err === "object" && typeof err.stack === "string"
              ? err.stack
              : String(err);
          __cm.fatal(msg);
        }
      }
    });
    return id;
  };
  const clearTimeout = function clearTimeout(id) {
    __cm.clearTimeout(id);
  };
  const text = function text(value) {
    __cm.text(__serializeText(value));
  };
  const image = function image(value, detail) {
    if (arguments.length < 2) {
      __cm.image(value);
    } else {
      __cm.image(value, detail);
    }
  };
  const generatedImage = function generatedImage(value) {
    __cm.generatedImage(value);
  };
  const store = function store(key, value) {
    const keyStr = String(key);
    const json = JSON.stringify(value);
    if (json === undefined) {
      throw new TypeError(
        `Unable to store ${JSON.stringify(keyStr)}. Only plain serializable objects can be stored.`
      );
    }
    __cm.store(keyStr, json);
  };
  const load = function load(key) {
    return __cm.load(String(key));
  };
  const notify = function notify(value) {
    __cm.notify(__serializeText(value));
  };
  const yield_control = function yield_control() {
    __cm.yieldControl();
  };
  const exit = function exit() {
    __cm.exit();
  };
  class DateTimeFormat {
    constructor(locales, options) {
      this._locales = locales;
      this._options = options;
    }
    format(date) {
      const d =
        date instanceof Date
          ? date
          : new Date(date === undefined ? Date.now() : date);
      return d.toLocaleString(this._locales, this._options);
    }
  }
  class NumberFormat {
    constructor(locales, options) {
      this._locales = locales;
      this._options = options;
    }
    format(value) {
      return Number(value).toLocaleString(this._locales, this._options);
    }
  }
  const Intl = { DateTimeFormat, NumberFormat };
  const globalThis = {
    tools,
    ALL_TOOLS,
    setTimeout,
    clearTimeout,
    text,
    image,
    generatedImage,
    store,
    load,
    notify,
    yield_control,
    exit,
    Intl,
  };
  return {
    tools,
    ALL_TOOLS,
    setTimeout,
    clearTimeout,
    text,
    image,
    generatedImage,
    store,
    load,
    notify,
    yield_control,
    exit,
    Intl,
    globalThis,
  };
})();
return await (async () => {
"#;

const PRELUDE_SUFFIX: &str = "\n})();\n";

#[derive(Debug)]
pub(crate) enum RuntimeCommand {
    ToolResponse {
        id: String,
        result: JsonValue,
    },
    ToolError {
        id: String,
        error_text: String,
    },
    ToolProgress {
        id: String,
        progress: NestedToolProgress,
        acknowledgement: oneshot::Sender<()>,
    },
    TimeoutFired {
        id: u64,
    },
    ObservePendingFrontier,
    Terminate,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PendingRuntimeMode {
    #[cfg(test)]
    Continue,
    PauseUntilResumed,
}

#[derive(Debug)]
pub(crate) enum RuntimeControlCommand {
    Continue,
    Resume,
    Terminate,
}

#[derive(Debug)]
pub(crate) enum RuntimeEvent {
    Started,
    Pending,
    ContentItem(FunctionCallOutputContentItem),
    YieldRequested,
    ToolCall {
        id: String,
        name: ToolName,
        kind: CodeModeToolKind,
        input: Option<JsonValue>,
    },
    Notify {
        call_id: String,
        text: String,
    },
    Result {
        stored_value_writes: HashMap<String, JsonValue>,
        error_text: Option<String>,
    },
    ThreadPanicked,
}

/// Thread-safe handle used by `CellActor` (and tests) to interrupt a running
/// or CPU-bound PsychoScript cell immediately.
#[derive(Clone)]
pub(crate) struct RuntimeTerminateHandle {
    terminated: Arc<AtomicBool>,
    timer_cancel: CancellationToken,
    #[cfg_attr(not(test), allow(dead_code))]
    active_timer_tasks: Arc<AtomicUsize>,
    worker_signal: Arc<WorkerSignal>,
    command_tx: std_mpsc::Sender<RuntimeCommand>,
    control_tx: std_mpsc::Sender<RuntimeControlCommand>,
}

impl RuntimeTerminateHandle {
    pub(crate) fn terminate_execution(&self) -> bool {
        self.terminated.store(true, Ordering::Release);
        self.timer_cancel.cancel();
        self.worker_signal.notify();
        let _ = self.command_tx.send(RuntimeCommand::Terminate);
        let _ = self.control_tx.send(RuntimeControlCommand::Terminate);
        true
    }

    #[cfg(test)]
    pub(crate) fn active_timer_tasks(&self) -> usize {
        self.active_timer_tasks.load(Ordering::Acquire)
    }
}

struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

struct WorkerSignal {
    notified: Mutex<bool>,
    condvar: Condvar,
}

impl WorkerSignal {
    fn new() -> Self {
        Self {
            notified: Mutex::new(false),
            condvar: Condvar::new(),
        }
    }

    fn notify(&self) {
        let mut notified = self.notified.lock().unwrap_or_else(|e| e.into_inner());
        *notified = true;
        self.condvar.notify_all();
    }

    fn wait_until_notified(&self, terminated: &AtomicBool) {
        let mut notified = self.notified.lock().unwrap_or_else(|e| e.into_inner());
        while !*notified && !terminated.load(Ordering::Acquire) {
            notified = self
                .condvar
                .wait(notified)
                .unwrap_or_else(|e| e.into_inner());
        }
        *notified = false;
    }
}

struct PollWaker {
    signal: Arc<WorkerSignal>,
}

impl Wake for PollWaker {
    fn wake(self: Arc<Self>) {
        self.signal.notify();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.signal.notify();
    }
}

pub(crate) fn spawn_runtime(
    stored_values: HashMap<String, JsonValue>,
    request: ExecuteRequest,
    event_tx: mpsc::UnboundedSender<RuntimeEvent>,
    pending_mode: PendingRuntimeMode,
    task_failure_handler: Option<TaskFailureHandler>,
) -> Result<
    (
        std_mpsc::Sender<RuntimeCommand>,
        std_mpsc::Sender<RuntimeControlCommand>,
        RuntimeTerminateHandle,
    ),
    String,
> {
    spawn_runtime_with_limits(
        stored_values,
        request,
        event_tx,
        pending_mode,
        task_failure_handler,
        RuntimeCpuLimits::default(),
    )
}

pub(crate) fn spawn_runtime_with_limits(
    stored_values: HashMap<String, JsonValue>,
    request: ExecuteRequest,
    event_tx: mpsc::UnboundedSender<RuntimeEvent>,
    pending_mode: PendingRuntimeMode,
    task_failure_handler: Option<TaskFailureHandler>,
    cpu_limits: RuntimeCpuLimits,
) -> Result<
    (
        std_mpsc::Sender<RuntimeCommand>,
        std_mpsc::Sender<RuntimeControlCommand>,
        RuntimeTerminateHandle,
    ),
    String,
> {
    let (command_tx, command_rx) = std_mpsc::channel();
    let (control_tx, control_rx) = std_mpsc::channel();
    let runtime_command_tx = command_tx.clone();
    let terminated = Arc::new(AtomicBool::new(false));
    let timer_cancel = CancellationToken::new();
    let active_timer_tasks = Arc::new(AtomicUsize::new(0));
    let worker_signal = Arc::new(WorkerSignal::new());
    let tokio_handle = tokio::runtime::Handle::try_current().ok();
    let terminate_handle = RuntimeTerminateHandle {
        terminated: Arc::clone(&terminated),
        timer_cancel: timer_cancel.clone(),
        active_timer_tasks: Arc::clone(&active_timer_tasks),
        worker_signal: Arc::clone(&worker_signal),
        command_tx: command_tx.clone(),
        control_tx: control_tx.clone(),
    };
    let enabled_tools = request
        .enabled_tools
        .iter()
        .map(enabled_tool_metadata)
        .collect::<Vec<_>>();
    let config = RuntimeConfig {
        tool_call_id: request.tool_call_id,
        enabled_tools,
        source: request.source,
        stored_values,
        cpu_limits,
    };

    spawn_supervised_runtime_thread(event_tx.clone(), task_failure_handler, move || {
        run_runtime(
            config,
            event_tx,
            command_rx,
            control_rx,
            pending_mode,
            runtime_command_tx,
            terminated,
            timer_cancel,
            active_timer_tasks,
            tokio_handle,
            worker_signal,
        );
    });

    Ok((command_tx, control_tx, terminate_handle))
}

fn spawn_supervised_runtime_thread(
    event_tx: mpsc::UnboundedSender<RuntimeEvent>,
    task_failure_handler: Option<TaskFailureHandler>,
    runtime: impl FnOnce() + Send + 'static,
) {
    thread::spawn(move || {
        if catch_unwind(AssertUnwindSafe(runtime)).is_err() {
            if let Some(task_failure_handler) = task_failure_handler {
                task_failure_handler("code-mode runtime thread panicked".to_string());
            }
            let _ = event_tx.send(RuntimeEvent::ThreadPanicked);
        }
    });
}

#[derive(Clone)]
struct RuntimeConfig {
    tool_call_id: String,
    enabled_tools: Vec<EnabledToolMetadata>,
    source: String,
    stored_values: HashMap<String, JsonValue>,
    cpu_limits: RuntimeCpuLimits,
}

pub(super) struct PendingToolCall {
    pub(super) result_tx: Option<oneshot::Sender<Result<JsonValue, String>>>,
    pub(super) result_rx: Option<oneshot::Receiver<Result<JsonValue, String>>>,
    pub(super) handler_registered: bool,
    pub(super) progress_queue: VecDeque<NestedToolProgress>,
    pub(super) progress_waiter: Option<oneshot::Sender<Option<NestedToolProgress>>>,
    pub(super) in_flight_progress_ack: Option<oneshot::Sender<()>>,
}

pub(super) struct ScheduledTimeout {
    pub(super) tx: Option<oneshot::Sender<bool>>,
    pub(super) rx: Option<oneshot::Receiver<bool>>,
    pub(super) cancel_token: CancellationToken,
}

struct RuntimeState {
    event_tx: mpsc::UnboundedSender<RuntimeEvent>,
    pending_tool_calls: HashMap<String, PendingToolCall>,
    pending_timeouts: HashMap<u64, ScheduledTimeout>,
    stored_values: HashMap<String, JsonValue>,
    stored_value_writes: HashMap<String, JsonValue>,
    stored_total_bytes: usize,
    enabled_tools: Vec<EnabledToolMetadata>,
    next_tool_call_id: u64,
    next_timeout_id: u64,
    tool_call_id: String,
    runtime_command_tx: std_mpsc::Sender<RuntimeCommand>,
    timer_cancel: CancellationToken,
    active_timer_tasks: Arc<AtomicUsize>,
    tokio_handle: Option<tokio::runtime::Handle>,
    fallback_timer: Option<Arc<callbacks::FallbackTimerWheel>>,
    text_output_bytes: usize,
    image_item_count: usize,
    image_output_bytes: usize,
    notify_count: usize,
    notify_output_bytes: usize,
    exit_requested: bool,
    fatal_error: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn run_runtime(
    config: RuntimeConfig,
    event_tx: mpsc::UnboundedSender<RuntimeEvent>,
    command_rx: std_mpsc::Receiver<RuntimeCommand>,
    control_rx: std_mpsc::Receiver<RuntimeControlCommand>,
    pending_mode: PendingRuntimeMode,
    runtime_command_tx: std_mpsc::Sender<RuntimeCommand>,
    terminated: Arc<AtomicBool>,
    timer_cancel: CancellationToken,
    active_timer_tasks: Arc<AtomicUsize>,
    tokio_handle: Option<tokio::runtime::Handle>,
    worker_signal: Arc<WorkerSignal>,
) {
    let _cancel_timers_on_exit = CancelOnDrop(timer_cancel.clone());
    let stored_total_bytes = stored_map_total_bytes(&config.stored_values);
    let state = Arc::new(Mutex::new(RuntimeState {
        event_tx: event_tx.clone(),
        pending_tool_calls: HashMap::new(),
        pending_timeouts: HashMap::new(),
        stored_values: config.stored_values,
        stored_value_writes: HashMap::new(),
        stored_total_bytes,
        enabled_tools: config.enabled_tools,
        next_tool_call_id: 1,
        next_timeout_id: 1,
        tool_call_id: config.tool_call_id,
        runtime_command_tx,
        timer_cancel,
        active_timer_tasks,
        tokio_handle,
        fallback_timer: None,
        text_output_bytes: 0,
        image_item_count: 0,
        image_output_bytes: 0,
        notify_count: 0,
        notify_output_bytes: 0,
        exit_requested: false,
        fatal_error: None,
    }));

    let prelude_lines = PRELUDE_PREFIX.lines().count() as u32;
    let user_lines = config.source.lines().count().max(1) as u32;
    let wrapped_source = format!("{PRELUDE_PREFIX}{}{PRELUDE_SUFFIX}", config.source);

    let globals_state = Arc::clone(&state);
    let runtime = Runtime::make()
        .limits(Limits {
            max_heap_bytes: Some(MAX_CELL_HEAP_BYTES),
            max_output_bytes: Some(MAX_CELL_OUTPUT_BYTES),
            timeout_ms: Some(config.cpu_limits.timeout_ms),
            slice_ms: Some(config.cpu_limits.slice_ms),
            clock: Clock::ThreadCpu,
            ..Default::default()
        })
        .program_lines(prelude_lines + 1, prelude_lines + user_lines)
        .globals(move |_run| {
            let bootstrap = callbacks::build_bootstrap_global(Arc::clone(&globals_state));
            [
                ("__cm_bootstrap", HostValue::from(bootstrap)),
                ("console", HostValue::Undefined),
            ]
        });

    let _ = event_tx.send(RuntimeEvent::Started);

    let program = runtime.program(&wrapped_source, &ProgramOptions::default());
    // Calling `suspender()` marks the program's shared state as watched so
    // quiescent `Poll::Pending` registers our waker on both `tasks` and `shared`
    // (2 clones), distinguishing quiescence from worker-thread compute offload
    // (`State::Away`, which stores only 1 clone on the worker).
    let _suspender = program.suspender();
    let mut program_fut = Box::pin(program.run_resumable_async());

    loop {
        if terminated.load(Ordering::Acquire) {
            drop(program_fut);
            capture_state_send_result(&state, &event_tx, Some("execution terminated".to_string()));
            return;
        }

        let poll_waker = Arc::new(PollWaker {
            signal: Arc::clone(&worker_signal),
        });
        let waker = Waker::from(Arc::clone(&poll_waker));
        let mut cx = Context::from_waker(&waker);

        match program_fut.as_mut().poll(&mut cx) {
            Poll::Ready(outcome) => {
                let error_text = interpret_program_outcome(&state, outcome);
                capture_state_send_result(&state, &event_tx, error_text);
                return;
            }
            Poll::Pending => {
                // Drop our local `Waker` wrapper so `Arc::strong_count` reflects
                // only `poll_waker` + whatever slots `Program::poll_run` registered.
                drop(waker);
                let clones_held = Arc::strong_count(&poll_waker).saturating_sub(1);
                if clones_held < 2 {
                    // Actively computing on PsychoScript's worker thread (`State::Away`).
                    // Wait for either the worker to wake us or an external termination.
                    worker_signal.wait_until_notified(&terminated);
                    continue;
                }
            }
        }

        // The VM drained all microtasks and is quiescent at the pending frontier.
        loop {
            if terminated.load(Ordering::Acquire) {
                drop(program_fut);
                capture_state_send_result(
                    &state,
                    &event_tx,
                    Some("execution terminated".to_string()),
                );
                return;
            }

            let Some(command) =
                next_runtime_command(&event_tx, &command_rx, &control_rx, pending_mode)
            else {
                return;
            };

            match command {
                RuntimeCommand::Terminate => {
                    drop(program_fut);
                    capture_state_send_result(
                        &state,
                        &event_tx,
                        Some("execution terminated".to_string()),
                    );
                    return;
                }
                RuntimeCommand::ToolResponse { id, result } => {
                    if let Err(error_text) =
                        callbacks::resolve_tool_response(&state, &id, Ok(result))
                    {
                        capture_state_send_result(&state, &event_tx, Some(error_text));
                        return;
                    }
                    break;
                }
                RuntimeCommand::ToolError { id, error_text } => {
                    if let Err(runtime_error) =
                        callbacks::resolve_tool_response(&state, &id, Err(error_text))
                    {
                        capture_state_send_result(&state, &event_tx, Some(runtime_error));
                        return;
                    }
                    break;
                }
                RuntimeCommand::ToolProgress {
                    id,
                    progress,
                    acknowledgement,
                } => {
                    if callbacks::deliver_tool_progress(&state, &id, progress, acknowledgement) {
                        // A registered handler is awaiting this chunk: re-poll the VM
                        // so it delivers the chunk and fires the acknowledgement.
                        break;
                    }
                    // Stale call or pre-handler buffered chunk was acknowledged
                    // immediately; stay at the quiescent frontier so the loop
                    // re-arms `RuntimeEvent::Pending`.
                }
                RuntimeCommand::TimeoutFired { id } => {
                    if callbacks::fire_timeout(&state, id) {
                        break;
                    }
                }
                RuntimeCommand::ObservePendingFrontier => {}
            }
        }
    }
}

fn interpret_program_outcome(
    state: &Arc<Mutex<RuntimeState>>,
    outcome: Result<RunOutcome, psychoscript::Interrupted>,
) -> Option<String> {
    let (exit_requested, fatal_error) = {
        let guard = state.lock().unwrap_or_else(|e| e.into_inner());
        (guard.exit_requested, guard.fatal_error.clone())
    };
    if exit_requested {
        return None;
    }
    if let Some(fatal_error) = fatal_error {
        return Some(fatal_error);
    }
    match outcome {
        Ok(RunOutcome::Done(outcome)) => match outcome.result {
            Ok(_) => None,
            Err(diagnostic) => Some(diagnostic.message_lossy()),
        },
        Ok(RunOutcome::Suspended(_)) | Err(psychoscript::Interrupted) => {
            Some("execution terminated".to_string())
        }
    }
}

fn next_runtime_command(
    event_tx: &mpsc::UnboundedSender<RuntimeEvent>,
    command_rx: &std_mpsc::Receiver<RuntimeCommand>,
    control_rx: &std_mpsc::Receiver<RuntimeControlCommand>,
    pending_mode: PendingRuntimeMode,
) -> Option<RuntimeCommand> {
    match command_rx.try_recv() {
        Ok(command) => return Some(command),
        Err(std_mpsc::TryRecvError::Disconnected) => return None,
        Err(std_mpsc::TryRecvError::Empty) => {}
    }

    let _ = event_tx.send(RuntimeEvent::Pending);
    match pending_mode {
        #[cfg(test)]
        PendingRuntimeMode::Continue => command_rx.recv().ok(),
        PendingRuntimeMode::PauseUntilResumed => match control_rx.recv().ok()? {
            RuntimeControlCommand::Continue | RuntimeControlCommand::Resume => {
                command_rx.recv().ok()
            }
            RuntimeControlCommand::Terminate => Some(RuntimeCommand::Terminate),
        },
    }
}

/// Commits `stored_value_writes` transactionally ONLY on clean completion
/// (`error_text.is_none()`). Uncaught JS exceptions and terminations roll back
/// all writes made during this cell.
fn capture_state_send_result(
    state: &Arc<Mutex<RuntimeState>>,
    event_tx: &mpsc::UnboundedSender<RuntimeEvent>,
    error_text: Option<String>,
) {
    let stored_value_writes = if error_text.is_none() {
        state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stored_value_writes
            .clone()
    } else {
        HashMap::new()
    };
    send_result(event_tx, stored_value_writes, error_text);
}

fn send_result(
    event_tx: &mpsc::UnboundedSender<RuntimeEvent>,
    stored_value_writes: HashMap<String, JsonValue>,
    error_text: Option<String>,
) {
    let _ = event_tx.send(RuntimeEvent::Result {
        stored_value_writes,
        error_text,
    });
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use tokio::sync::mpsc;

    use super::ExecuteRequest;
    use super::NestedToolProgress;
    use super::PendingRuntimeMode;
    use super::RuntimeCommand;
    use super::RuntimeControlCommand;
    use super::RuntimeEvent;
    use super::spawn_runtime;
    use super::spawn_supervised_runtime_thread;
    use crate::CodeModeToolKind;
    use crate::FunctionCallOutputContentItem;
    use crate::ToolDefinition;
    use xai_grok_code_mode_protocol::NESTED_TOOL_PROGRESS_CAPACITY;
    use xai_grok_code_mode_protocol::ToolName;

    fn execute_request(source: &str) -> ExecuteRequest {
        ExecuteRequest {
            tool_call_id: "call_1".to_string(),
            enabled_tools: Vec::new(),
            source: source.to_string(),
            yield_time_ms: Some(1),
            max_output_tokens: None,
        }
    }

    #[tokio::test]
    async fn runtime_thread_panic_before_initialization_is_reported_directly() {
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        drop(event_rx);
        let (failure_tx, mut failure_rx) = mpsc::unbounded_channel();
        spawn_supervised_runtime_thread(
            event_tx,
            Some(std::sync::Arc::new(move |reason| {
                let _ = failure_tx.send(reason);
            })),
            || panic!("runtime thread panic probe"),
        );

        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), failure_rx.recv())
                .await
                .expect("runtime failure timeout")
                .expect("runtime failure"),
            "code-mode runtime thread panicked"
        );
    }

    #[tokio::test]
    async fn runtime_thread_panic_is_forwarded_without_owner_supervision() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        spawn_supervised_runtime_thread(
            event_tx,
            /*task_failure_handler*/ None,
            || panic!("runtime thread panic probe"),
        );

        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
                .await
                .expect("runtime panic event timeout"),
            Some(RuntimeEvent::ThreadPanicked)
        ));
    }

    #[tokio::test]
    async fn terminate_execution_stops_cpu_bound_module() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let (_runtime_tx, _runtime_control_tx, runtime_terminate_handle) = spawn_runtime(
            HashMap::new(),
            execute_request("while (true) {}"),
            event_tx,
            PendingRuntimeMode::Continue,
            /*task_failure_handler*/ None,
        )
        .unwrap();

        let started_event = tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(started_event, RuntimeEvent::Started));

        assert!(runtime_terminate_handle.terminate_execution());

        let result_event = tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
            .await
            .unwrap()
            .unwrap();
        let RuntimeEvent::Result { error_text, .. } = result_event else {
            panic!("expected runtime result after termination");
        };
        assert!(error_text.is_some());

        assert!(
            tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn stale_progress_commands_fail_closed_without_events() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let (runtime_tx, runtime_control_tx, _runtime_terminate_handle) = spawn_runtime(
            HashMap::new(),
            execute_request("await new Promise(() => {})"),
            event_tx,
            PendingRuntimeMode::Continue,
            /*task_failure_handler*/ None,
        )
        .unwrap();

        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
                .await
                .unwrap()
                .unwrap(),
            RuntimeEvent::Started
        ));
        // The command loop announces its wait with a Pending event.
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
                .await
                .unwrap()
                .unwrap(),
            RuntimeEvent::Pending
        ));

        // Progress for an unknown (already resolved or never issued) call id
        // must be dropped silently: no error event, no completion.
        let (acknowledgement_tx, acknowledgement_rx) = tokio::sync::oneshot::channel();
        runtime_tx
            .send(RuntimeCommand::ToolProgress {
                id: "tool-404".to_string(),
                progress: NestedToolProgress::text("stale"),
                acknowledgement: acknowledgement_tx,
            })
            .unwrap();
        acknowledgement_rx.await.unwrap();
        // Processing the dropped chunk re-arms the command loop, which
        // announces its next wait with a Pending event.
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
                .await
                .unwrap()
                .unwrap(),
            RuntimeEvent::Pending
        ));
        // No error or completion event may follow the dropped chunk.
        assert!(
            tokio::time::timeout(Duration::from_millis(100), event_rx.recv())
                .await
                .is_err(),
            "stale progress must not produce runtime events"
        );

        runtime_control_tx
            .send(RuntimeControlCommand::Terminate)
            .unwrap();
    }

    #[tokio::test]
    async fn progress_before_handler_registration_is_buffered_and_replayed() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let mut request = execute_request(
            r#"
const chunks = [];
const pending = tools.echo({role: "stream"});
await tools.echo({role: "barrier"});
pending.onProgress((chunk) => chunks.push(chunk.text));
await pending;
text(JSON.stringify(chunks));
"#,
        );
        request.enabled_tools.push(ToolDefinition {
            name: "echo".to_string(),
            tool_name: ToolName::plain("echo"),
            description: String::new(),
            kind: CodeModeToolKind::Function,
            input_schema: None,
            output_schema: None,
        });
        let (runtime_tx, _runtime_control_tx, _runtime_terminate_handle) = spawn_runtime(
            HashMap::new(),
            request,
            event_tx,
            PendingRuntimeMode::Continue,
            /*task_failure_handler*/ None,
        )
        .unwrap();

        let mut call_ids = Vec::new();
        while call_ids.len() < 2 {
            if let RuntimeEvent::ToolCall { id, .. } = event_rx.recv().await.unwrap() {
                call_ids.push(id);
            }
        }

        for index in 0..=NESTED_TOOL_PROGRESS_CAPACITY {
            let (acknowledgement_tx, acknowledgement_rx) = tokio::sync::oneshot::channel();
            runtime_tx
                .send(RuntimeCommand::ToolProgress {
                    id: call_ids[0].clone(),
                    progress: NestedToolProgress::text(format!("early-{index}")),
                    acknowledgement: acknowledgement_tx,
                })
                .unwrap();
            acknowledgement_rx.await.unwrap();
        }

        for id in [call_ids[1].clone(), call_ids[0].clone()] {
            runtime_tx
                .send(RuntimeCommand::ToolResponse {
                    id,
                    result: serde_json::Value::Null,
                })
                .unwrap();
        }

        let mut output = None;
        loop {
            match event_rx.recv().await.unwrap() {
                RuntimeEvent::ContentItem(FunctionCallOutputContentItem::InputText { text }) => {
                    output = Some(text);
                }
                RuntimeEvent::Result { error_text, .. } => {
                    assert_eq!(error_text, None);
                    break;
                }
                _ => {}
            }
        }

        let expected = serde_json::to_string(
            &(1..=NESTED_TOOL_PROGRESS_CAPACITY)
                .map(|index| format!("early-{index}"))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(output.as_deref(), Some(expected.as_str()));
    }

    #[tokio::test]
    async fn pending_mode_freezes_runtime_commands_until_resume() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let (runtime_tx, runtime_control_tx, _runtime_terminate_handle) = spawn_runtime(
            HashMap::new(),
            execute_request(
                r#"
await new Promise((resolve) => setTimeout(resolve, 60_000));
text("after");
await new Promise(() => {});
"#,
            ),
            event_tx,
            PendingRuntimeMode::PauseUntilResumed,
            /*task_failure_handler*/ None,
        )
        .unwrap();

        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
                .await
                .unwrap()
                .unwrap(),
            RuntimeEvent::Started
        ));
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
                .await
                .unwrap()
                .unwrap(),
            RuntimeEvent::Pending
        ));

        runtime_tx
            .send(RuntimeCommand::TimeoutFired { id: 1 })
            .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
                .await
                .is_err()
        );

        runtime_control_tx
            .send(RuntimeControlCommand::Resume)
            .unwrap();

        let content_event = tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
            .await
            .unwrap()
            .unwrap();
        let RuntimeEvent::ContentItem(FunctionCallOutputContentItem::InputText { text }) =
            content_event
        else {
            panic!("expected resumed runtime output");
        };
        assert_eq!(text, "after");
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), event_rx.recv())
                .await
                .unwrap()
                .unwrap(),
            RuntimeEvent::Pending
        ));

        runtime_control_tx
            .send(RuntimeControlCommand::Terminate)
            .unwrap();
    }

    #[tokio::test]
    async fn cpu_slice_limit_stops_infinite_loop() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let (_runtime_tx, _runtime_control_tx, _runtime_terminate_handle) =
            super::spawn_runtime_with_limits(
                HashMap::new(),
                execute_request("while (true) {}"),
                event_tx,
                PendingRuntimeMode::Continue,
                /*task_failure_handler*/ None,
                super::RuntimeCpuLimits {
                    timeout_ms: 1_000,
                    slice_ms: 100,
                },
            )
            .unwrap();

        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(2), event_rx.recv())
                .await
                .unwrap()
                .unwrap(),
            RuntimeEvent::Started
        ));

        let result = tokio::time::timeout(Duration::from_secs(3), event_rx.recv())
            .await
            .expect("infinite loop must stop under slice_ms/timeout_ms")
            .expect("runtime result event");
        let RuntimeEvent::Result {
            stored_value_writes,
            error_text,
        } = result
        else {
            panic!("expected RuntimeEvent::Result, got {result:?}");
        };
        assert!(stored_value_writes.is_empty());
        assert!(
            error_text.is_some(),
            "expected CPU limit error text on infinite loop"
        );
    }

    #[tokio::test]
    async fn long_timers_cancel_promptly_on_clear_and_termination() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let (_runtime_tx, _runtime_control_tx, terminate_handle) = spawn_runtime(
            HashMap::new(),
            execute_request(
                r#"
const cleared = setTimeout(() => {}, 1_000_000_000);
clearTimeout(cleared);
setTimeout(() => {}, 1e15);
await new Promise(() => {});
"#,
            ),
            event_tx,
            PendingRuntimeMode::Continue,
            /*task_failure_handler*/ None,
        )
        .unwrap();

        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(2), event_rx.recv())
                .await
                .unwrap()
                .unwrap(),
            RuntimeEvent::Started
        ));
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(2), event_rx.recv())
                .await
                .unwrap()
                .unwrap(),
            RuntimeEvent::Pending
        ));

        assert!(terminate_handle.terminate_execution());
        let result = tokio::time::timeout(Duration::from_secs(2), event_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(result, RuntimeEvent::Result { .. }));
        // Wait briefly for cancelled Tokio timer tasks for THIS runtime to drop their guards.
        tokio::time::timeout(Duration::from_secs(1), async {
            while terminate_handle.active_timer_tasks() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled timers must exit promptly");
    }
}
