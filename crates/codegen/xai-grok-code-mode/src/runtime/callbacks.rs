use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use psychoscript::Failure;
use psychoscript::HostFunction;
use psychoscript::HostResult;
use psychoscript::HostValue;
use psychoscript::Returned;
use serde_json::Value as JsonValue;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use xai_grok_code_mode_protocol::FunctionCallOutputContentItem;
use xai_grok_code_mode_protocol::NESTED_TOOL_PROGRESS_CAPACITY;
use xai_grok_code_mode_protocol::NestedToolProgress;

use super::MAX_ACTIVE_TIMEOUTS_PER_CELL;
use super::MAX_IMAGE_ITEM_BYTES;
use super::MAX_IMAGE_ITEMS_PER_CELL;
use super::MAX_NOTIFICATIONS_PER_CELL;
use super::MAX_NOTIFY_TEXT_BYTES;
use super::MAX_STORED_ENTRIES;
use super::MAX_STORED_TOTAL_BYTES;
use super::MAX_TEXT_OUTPUT_BYTES_PER_CELL;
use super::MAX_TIMEOUT_DELAY_MS;
use super::MAX_TOTAL_IMAGE_BYTES_PER_CELL;
use super::MAX_TOTAL_NOTIFY_BYTES_PER_CELL;
use super::PendingToolCall;
use super::RuntimeCommand;
use super::RuntimeEvent;
use super::RuntimeState;
use super::stored_entry_bytes;
use super::value::generated_image_output_hint;
use super::value::normalize_output_image;
use super::value::parse_image_detail_arg;

/// Single-thread condvar timer wheel used only when `spawn_runtime` is invoked
/// outside a Tokio runtime. Cancelled timers and cell shutdown wake the thread
/// immediately so no sleeping OS threads can leak.
pub(super) struct FallbackTimerWheel {
    state: Mutex<FallbackTimerState>,
    condvar: Condvar,
}

struct FallbackTimerState {
    heap: BinaryHeap<Reverse<(Instant, u64)>>,
    shutdown: bool,
}

impl FallbackTimerWheel {
    fn start(
        runtime_command_tx: std_mpsc::Sender<RuntimeCommand>,
        cell_cancel: CancellationToken,
    ) -> Arc<Self> {
        let wheel = Arc::new(Self {
            state: Mutex::new(FallbackTimerState {
                heap: BinaryHeap::new(),
                shutdown: false,
            }),
            condvar: Condvar::new(),
        });
        let worker_wheel = Arc::clone(&wheel);
        let _ = thread::Builder::new()
            .name("code-mode-fallback-timer".to_string())
            .spawn(move || {
                let mut state = worker_wheel.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if state.shutdown || cell_cancel.is_cancelled() {
                        break;
                    }
                    let Some(&Reverse((deadline, timeout_id))) = state.heap.peek() else {
                        state = worker_wheel
                            .condvar
                            .wait(state)
                            .unwrap_or_else(|e| e.into_inner());
                        continue;
                    };
                    let now = Instant::now();
                    if deadline <= now {
                        state.heap.pop();
                        drop(state);
                        let _ = runtime_command_tx
                            .send(RuntimeCommand::TimeoutFired { id: timeout_id });
                        state = worker_wheel.state.lock().unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                    let wait_for = deadline
                        .saturating_duration_since(now)
                        .min(Duration::from_millis(50));
                    let (guard, _) = worker_wheel
                        .condvar
                        .wait_timeout(state, wait_for)
                        .unwrap_or_else(|e| e.into_inner());
                    state = guard;
                }
            });
        wheel
    }

    fn schedule(&self, timeout_id: u64, delay_ms: u64) {
        let deadline = Instant::now() + Duration::from_millis(delay_ms);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.heap.push(Reverse((deadline, timeout_id)));
        self.condvar.notify_all();
    }

    fn shutdown(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.shutdown = true;
        state.heap.clear();
        self.condvar.notify_all();
    }
}

impl Drop for FallbackTimerWheel {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ActiveTimerGuard(Arc<AtomicUsize>);

impl ActiveTimerGuard {
    fn enter(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for ActiveTimerGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn host_fail(message: impl Into<String>) -> HostValue {
    Failure::new("ExecutionFailure", message.into()).into()
}

pub(super) fn build_bootstrap_global(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    let consumed = Arc::new(AtomicBool::new(false));
    HostFunction::new(move |_args, _call| {
        if consumed.swap(true, Ordering::AcqRel) {
            return Returned::from(HostValue::Undefined);
        }
        Returned::from(build_bootstrap_object(Arc::clone(&state)))
    })
    .named("__cm_bootstrap")
}

fn build_bootstrap_object(state: Arc<Mutex<RuntimeState>>) -> HostValue {
    let (tool_names, all_tools) = {
        let guard = state.lock().unwrap_or_else(|e| e.into_inner());
        let tool_names = HostValue::array(
            guard
                .enabled_tools
                .iter()
                .map(|tool| HostValue::from(tool.global_name.as_str())),
        );
        let all_tools = HostValue::array(guard.enabled_tools.iter().map(|tool| {
            HostValue::object([
                ("name", HostValue::from(tool.global_name.as_str())),
                ("description", HostValue::from(tool.description.as_str())),
            ])
        }));
        (tool_names, all_tools)
    };

    HostValue::object([
        ("toolNames", tool_names),
        ("allTools", all_tools),
        (
            "toolStart",
            HostValue::from(make_tool_start_fn(Arc::clone(&state))),
        ),
        (
            "toolWait",
            HostValue::from(make_tool_wait_fn(Arc::clone(&state))),
        ),
        (
            "registerProgress",
            HostValue::from(make_register_progress_fn(Arc::clone(&state))),
        ),
        (
            "nextProgress",
            HostValue::from(make_next_progress_fn(Arc::clone(&state))),
        ),
        (
            "ackProgress",
            HostValue::from(make_ack_progress_fn(Arc::clone(&state))),
        ),
        (
            "scheduleTimeout",
            HostValue::from(make_schedule_timeout_fn(Arc::clone(&state))),
        ),
        (
            "waitTimeout",
            HostValue::from(make_wait_timeout_fn(Arc::clone(&state))),
        ),
        (
            "clearTimeout",
            HostValue::from(make_clear_timeout_fn(Arc::clone(&state))),
        ),
        ("text", HostValue::from(make_text_fn(Arc::clone(&state)))),
        ("image", HostValue::from(make_image_fn(Arc::clone(&state)))),
        (
            "generatedImage",
            HostValue::from(make_generated_image_fn(Arc::clone(&state))),
        ),
        ("store", HostValue::from(make_store_fn(Arc::clone(&state)))),
        ("load", HostValue::from(make_load_fn(Arc::clone(&state)))),
        (
            "notify",
            HostValue::from(make_notify_fn(Arc::clone(&state))),
        ),
        (
            "yieldControl",
            HostValue::from(make_yield_control_fn(Arc::clone(&state))),
        ),
        ("exit", HostValue::from(make_exit_fn(Arc::clone(&state)))),
        ("keepAlive", HostValue::from(make_keep_alive_fn())),
        ("fatal", HostValue::from(make_fatal_fn(state))),
    ])
}

fn make_tool_start_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let Some(tool_index) = args.first().and_then(HostValue::as_f64) else {
            return Err(host_fail("invalid tool callback data"));
        };
        if !tool_index.is_finite() || tool_index < 0.0 {
            return Err(host_fail("invalid tool callback data"));
        }
        let tool_index = tool_index as usize;

        let input = match args.get(1) {
            None | Some(HostValue::Undefined) => None,
            Some(HostValue::String(json_text)) => {
                let raw = json_text.to_string_lossy();
                let parsed: JsonValue = serde_json::from_str(&raw).map_err(|err| {
                    host_fail(format!("failed to serialize JavaScript value: {err}"))
                })?;
                Some(parsed)
            }
            Some(other) => other.to_json(),
        };

        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tool) = guard.enabled_tools.get(tool_index).cloned() else {
            return Err(host_fail("tool callback data is out of range"));
        };
        let id = format!("tool-{}", guard.next_tool_call_id);
        guard.next_tool_call_id = guard.next_tool_call_id.saturating_add(1);
        let (result_tx, result_rx) = oneshot::channel();
        guard.pending_tool_calls.insert(
            id.clone(),
            PendingToolCall {
                result_tx: Some(result_tx),
                result_rx: Some(result_rx),
                handler_registered: false,
                progress_queue: std::collections::VecDeque::new(),
                progress_waiter: None,
                in_flight_progress_ack: None,
            },
        );
        let event_tx = guard.event_tx.clone();
        drop(guard);

        let _ = event_tx.send(RuntimeEvent::ToolCall {
            id: id.clone(),
            name: tool.tool_name,
            kind: tool.kind,
            input,
        });
        Ok(HostValue::from(id))
    })
}

fn make_tool_wait_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new_async(move |args, _call| {
        let state = Arc::clone(&state);
        async move {
            let Some(call_id) = args.first().and_then(HostValue::as_str).map(str::to_owned) else {
                return Err(host_fail("unknown tool call"));
            };
            let result_rx = {
                let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .pending_tool_calls
                    .get_mut(&call_id)
                    .and_then(|pending| pending.result_rx.take())
            };
            let Some(result_rx) = result_rx else {
                return Err(host_fail(format!("unknown tool call `{call_id}`")));
            };
            match result_rx.await {
                Ok(Ok(value)) => Ok(HostValue::from_json(&value)),
                Ok(Err(error_text)) => Err(host_fail(error_text)),
                Err(_) => Err(host_fail("tool call cancelled")),
            }
        }
    })
}

fn make_register_progress_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let Some(call_id) = args.first().and_then(HostValue::as_str) else {
            return Ok(HostValue::array(std::iter::empty()));
        };
        let buffered: Vec<NestedToolProgress> = {
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pending) = guard.pending_tool_calls.get_mut(call_id) {
                pending.handler_registered = true;
                pending.progress_queue.drain(..).collect()
            } else {
                Vec::new()
            }
        };
        let items = buffered
            .into_iter()
            .filter_map(|progress| serde_json::to_value(&progress).ok())
            .map(|value| HostValue::from_json(&value));
        Ok(HostValue::array(items))
    })
}

fn make_next_progress_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new_async(move |args, _call| {
        let state = Arc::clone(&state);
        async move {
            let Some(call_id) = args.first().and_then(HostValue::as_str).map(str::to_owned) else {
                return Ok(HostValue::Null);
            };
            let next = {
                let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
                let Some(pending) = guard.pending_tool_calls.get_mut(&call_id) else {
                    return Ok(HostValue::Null);
                };
                if let Some(buffered) = pending.progress_queue.pop_front() {
                    Ok(Some(buffered))
                } else {
                    let (tx, rx) = oneshot::channel();
                    pending.progress_waiter = Some(tx);
                    Err(rx)
                }
            };
            let progress = match next {
                Ok(progress) => progress,
                Err(rx) => rx.await.ok().flatten(),
            };
            match progress {
                Some(progress) => match serde_json::to_value(&progress) {
                    Ok(value) => Ok(HostValue::from_json(&value)),
                    Err(_) => Ok(HostValue::Null),
                },
                None => Ok(HostValue::Null),
            }
        }
    })
}

fn make_ack_progress_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        if let Some(call_id) = args.first().and_then(HostValue::as_str) {
            let ack = {
                let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .pending_tool_calls
                    .get_mut(call_id)
                    .and_then(|pending| pending.in_flight_progress_ack.take())
            };
            if let Some(ack) = ack {
                let _ = ack.send(());
            }
        }
        Ok(HostValue::Undefined)
    })
}

fn make_schedule_timeout_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let delay_ms = args
            .first()
            .and_then(HostValue::as_f64)
            .map(normalize_delay_ms)
            .unwrap_or(0);
        let (
            timeout_id,
            runtime_command_tx,
            timer_cancel,
            active_timer_tasks,
            tokio_handle,
            fallback_timer,
        ) = {
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.pending_timeouts.len() >= MAX_ACTIVE_TIMEOUTS_PER_CELL {
                return Err(host_fail(format!(
                    "too many active timeouts (limit {MAX_ACTIVE_TIMEOUTS_PER_CELL})"
                )));
            }
            let timeout_id = guard.next_timeout_id;
            guard.next_timeout_id = guard.next_timeout_id.saturating_add(1);
            let (tx, rx) = oneshot::channel();
            let cancel_token = guard.timer_cancel.child_token();
            guard.pending_timeouts.insert(
                timeout_id,
                super::ScheduledTimeout {
                    tx: Some(tx),
                    rx: Some(rx),
                    cancel_token: cancel_token.clone(),
                },
            );
            let tokio_handle = guard.tokio_handle.clone();
            let runtime_command_tx = guard.runtime_command_tx.clone();
            let active_timer_tasks = Arc::clone(&guard.active_timer_tasks);
            let fallback_timer = if tokio_handle.is_none() {
                let fallback_cmd_tx = runtime_command_tx.clone();
                let cell_cancel = guard.timer_cancel.clone();
                let wheel = guard
                    .fallback_timer
                    .get_or_insert_with(|| FallbackTimerWheel::start(fallback_cmd_tx, cell_cancel))
                    .clone();
                Some(wheel)
            } else {
                None
            };
            (
                timeout_id,
                runtime_command_tx,
                cancel_token,
                active_timer_tasks,
                tokio_handle,
                fallback_timer,
            )
        };
        if let Some(handle) = tokio_handle {
            let active_guard = ActiveTimerGuard::enter(active_timer_tasks);
            handle.spawn(async move {
                let _active_guard = active_guard;
                tokio::select! {
                    biased;
                    _ = timer_cancel.cancelled() => {}
                    _ = tokio::time::sleep(Duration::from_millis(delay_ms)) => {
                        let _ = runtime_command_tx.send(RuntimeCommand::TimeoutFired { id: timeout_id });
                    }
                }
            });
        } else if let Some(wheel) = fallback_timer {
            wheel.schedule(timeout_id, delay_ms);
        }
        Ok(HostValue::Number(timeout_id as f64))
    })
}

fn make_wait_timeout_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new_async(move |args, _call| {
        let state = Arc::clone(&state);
        async move {
            let Some(timeout_id) = args
                .first()
                .and_then(HostValue::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v.trunc().min(u64::MAX as f64) as u64)
            else {
                return Ok(HostValue::Bool(false));
            };
            let rx = {
                let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .pending_timeouts
                    .get_mut(&timeout_id)
                    .and_then(|timeout| timeout.rx.take())
            };
            let Some(rx) = rx else {
                return Ok(HostValue::Bool(false));
            };
            let fired = rx.await.unwrap_or(false);
            Ok(HostValue::Bool(fired))
        }
    })
}

fn make_clear_timeout_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let Some(timeout_id) = timeout_id_from_arg(args.first()).map_err(host_fail)? else {
            return Ok(HostValue::Undefined);
        };
        let removed = {
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            guard.pending_timeouts.remove(&timeout_id)
        };
        if let Some(mut timeout) = removed {
            timeout.cancel_token.cancel();
            if let Some(tx) = timeout.tx.take() {
                let _ = tx.send(false);
            }
        }
        Ok(HostValue::Undefined)
    })
}

fn make_text_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let text = args
            .first()
            .and_then(HostValue::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| {
                args.first()
                    .map(|v| match v {
                        HostValue::String(s) => s.to_string_lossy().into_owned(),
                        HostValue::Undefined => "undefined".to_owned(),
                        HostValue::Null => "null".to_owned(),
                        other => other
                            .to_json()
                            .and_then(|j| serde_json::to_string(&j).ok())
                            .unwrap_or_default(),
                    })
                    .unwrap_or_else(|| "undefined".to_owned())
            });
        let event_tx = {
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            let next_bytes = guard.text_output_bytes.saturating_add(text.len());
            if next_bytes > MAX_TEXT_OUTPUT_BYTES_PER_CELL {
                return Err(host_fail(format!(
                    "text output limit exceeded (max {MAX_TEXT_OUTPUT_BYTES_PER_CELL} bytes per cell)"
                )));
            }
            guard.text_output_bytes = next_bytes;
            guard.event_tx.clone()
        };
        let _ = event_tx.send(RuntimeEvent::ContentItem(
            FunctionCallOutputContentItem::InputText { text },
        ));
        Ok(HostValue::Undefined)
    })
}

fn check_and_account_image(
    guard: &mut RuntimeState,
    image_item: &FunctionCallOutputContentItem,
) -> Result<(), HostValue> {
    let image_bytes = match image_item {
        FunctionCallOutputContentItem::InputImage { image_url, .. } => image_url.len(),
        FunctionCallOutputContentItem::InputText { text } => text.len(),
    };
    if image_bytes > MAX_IMAGE_ITEM_BYTES {
        return Err(host_fail(format!(
            "image payload limit exceeded (max {MAX_IMAGE_ITEM_BYTES} bytes per image)"
        )));
    }
    let next_count = guard.image_item_count.saturating_add(1);
    if next_count > MAX_IMAGE_ITEMS_PER_CELL {
        return Err(host_fail(format!(
            "image count limit exceeded (max {MAX_IMAGE_ITEMS_PER_CELL} images per cell)"
        )));
    }
    let next_bytes = guard.image_output_bytes.saturating_add(image_bytes);
    if next_bytes > MAX_TOTAL_IMAGE_BYTES_PER_CELL {
        return Err(host_fail(format!(
            "total image output limit exceeded (max {MAX_TOTAL_IMAGE_BYTES_PER_CELL} bytes per cell)"
        )));
    }
    guard.image_item_count = next_count;
    guard.image_output_bytes = next_bytes;
    Ok(())
}

fn make_image_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let value = args.first().unwrap_or(&HostValue::Undefined);
        let detail_override = parse_image_detail_arg(args.get(1)).map_err(host_fail)?;
        let image_item = normalize_output_image(value, detail_override).map_err(host_fail)?;
        let event_tx = {
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            check_and_account_image(&mut guard, &image_item)?;
            guard.event_tx.clone()
        };
        let _ = event_tx.send(RuntimeEvent::ContentItem(image_item));
        Ok(HostValue::Undefined)
    })
}

fn make_generated_image_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let value = args.first().unwrap_or(&HostValue::Undefined);
        let output_hint = generated_image_output_hint(value).map_err(host_fail)?;
        let image_item = normalize_output_image(value, None).map_err(host_fail)?;
        let event_tx = {
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hint) = output_hint.as_ref() {
                let next_text = guard.text_output_bytes.saturating_add(hint.len());
                if next_text > MAX_TEXT_OUTPUT_BYTES_PER_CELL {
                    return Err(host_fail(format!(
                        "text output limit exceeded (max {MAX_TEXT_OUTPUT_BYTES_PER_CELL} bytes per cell)"
                    )));
                }
            }
            check_and_account_image(&mut guard, &image_item)?;
            if let Some(hint) = output_hint.as_ref() {
                guard.text_output_bytes = guard.text_output_bytes.saturating_add(hint.len());
            }
            guard.event_tx.clone()
        };
        let _ = event_tx.send(RuntimeEvent::ContentItem(image_item));
        if let Some(text) = output_hint {
            let _ = event_tx.send(RuntimeEvent::ContentItem(
                FunctionCallOutputContentItem::InputText { text },
            ));
        }
        Ok(HostValue::Undefined)
    })
}

fn make_store_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let key = match args.first() {
            Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
            _ => return Err(host_fail("store key must be a string")),
        };
        let (serialized, serialized_len) = match args.get(1) {
            Some(HostValue::String(json_text)) => {
                let raw = json_text.to_string_lossy();
                let value = serde_json::from_str::<JsonValue>(&raw).map_err(|err| {
                    host_fail(format!("failed to serialize JavaScript value: {err}"))
                })?;
                let len = key.len().saturating_add(raw.len());
                (value, len)
            }
            _ => {
                return Err(host_fail(format!(
                    "Unable to store {key:?}. Only plain serializable objects can be stored."
                )));
            }
        };
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        let previous_bytes = guard
            .stored_values
            .get(&key)
            .map(|prev| stored_entry_bytes(&key, prev));
        let next_entries = if previous_bytes.is_some() {
            guard.stored_values.len()
        } else {
            guard.stored_values.len().saturating_add(1)
        };
        if next_entries > MAX_STORED_ENTRIES {
            return Err(host_fail(format!(
                "store entry limit exceeded (max {MAX_STORED_ENTRIES} entries)"
            )));
        }
        let next_total_bytes = guard
            .stored_total_bytes
            .saturating_sub(previous_bytes.unwrap_or(0))
            .saturating_add(serialized_len);
        if next_total_bytes > MAX_STORED_TOTAL_BYTES {
            return Err(host_fail(format!(
                "store size limit exceeded (max {MAX_STORED_TOTAL_BYTES} bytes)"
            )));
        }
        guard.stored_total_bytes = next_total_bytes;
        guard.stored_values.insert(key.clone(), serialized.clone());
        guard.stored_value_writes.insert(key, serialized);
        Ok(HostValue::Undefined)
    })
}

fn make_load_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let key = match args.first() {
            Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
            _ => return Err(host_fail("load key must be a string")),
        };
        let value = state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stored_values
            .get(&key)
            .cloned();
        Ok(match value {
            Some(value) => HostValue::from_json(&value),
            None => HostValue::Undefined,
        })
    })
}

fn make_notify_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let text = match args.first() {
            Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
            _ => String::new(),
        };
        if text.trim().is_empty() {
            return Err(host_fail("notify expects non-empty text"));
        }
        if text.len() > MAX_NOTIFY_TEXT_BYTES {
            return Err(host_fail(format!(
                "notify payload limit exceeded (max {MAX_NOTIFY_TEXT_BYTES} bytes per notification)"
            )));
        }
        let (event_tx, call_id) = {
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            let next_count = guard.notify_count.saturating_add(1);
            if next_count > MAX_NOTIFICATIONS_PER_CELL {
                return Err(host_fail(format!(
                    "notify count limit exceeded (max {MAX_NOTIFICATIONS_PER_CELL} notifications per cell)"
                )));
            }
            let next_bytes = guard.notify_output_bytes.saturating_add(text.len());
            if next_bytes > MAX_TOTAL_NOTIFY_BYTES_PER_CELL {
                return Err(host_fail(format!(
                    "total notify output limit exceeded (max {MAX_TOTAL_NOTIFY_BYTES_PER_CELL} bytes per cell)"
                )));
            }
            guard.notify_count = next_count;
            guard.notify_output_bytes = next_bytes;
            (guard.event_tx.clone(), guard.tool_call_id.clone())
        };
        let _ = event_tx.send(RuntimeEvent::Notify { call_id, text });
        Ok(HostValue::Undefined)
    })
}

fn make_yield_control_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |_args, _call| -> HostResult {
        let event_tx = state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .event_tx
            .clone();
        let _ = event_tx.send(RuntimeEvent::YieldRequested);
        Ok(HostValue::Undefined)
    })
}

fn make_exit_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |_args, _call| -> HostResult {
        state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exit_requested = true;
        Err(HostValue::Interrupt)
    })
}

fn make_keep_alive_fn() -> HostFunction {
    HostFunction::new_async(move |_args, _call| async move {
        std::future::pending::<HostResult>().await
    })
}

fn make_fatal_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let message = match args.first() {
            Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
            _ => "unknown code mode exception".to_owned(),
        };
        state.lock().unwrap_or_else(|e| e.into_inner()).fatal_error = Some(message);
        Err(HostValue::Interrupt)
    })
}

pub(super) fn deliver_tool_progress(
    state: &Arc<Mutex<RuntimeState>>,
    call_id: &str,
    progress: NestedToolProgress,
    acknowledgement: oneshot::Sender<()>,
) -> bool {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pending) = guard.pending_tool_calls.get_mut(call_id) else {
        // Stale or already-resolved tool call: fail closed immediately.
        drop(guard);
        let _ = acknowledgement.send(());
        return false;
    };
    if !pending.handler_registered {
        if pending.progress_queue.len() >= NESTED_TOOL_PROGRESS_CAPACITY {
            pending.progress_queue.pop_front();
        }
        pending.progress_queue.push_back(progress);
        drop(guard);
        let _ = acknowledgement.send(());
        return false;
    }
    if let Some(prev_ack) = pending.in_flight_progress_ack.replace(acknowledgement) {
        let _ = prev_ack.send(());
    }
    if let Some(waiter) = pending.progress_waiter.take() {
        let _ = waiter.send(Some(progress));
    } else {
        if pending.progress_queue.len() >= NESTED_TOOL_PROGRESS_CAPACITY {
            pending.progress_queue.pop_front();
        }
        pending.progress_queue.push_back(progress);
    }
    true
}

pub(super) fn resolve_tool_response(
    state: &Arc<Mutex<RuntimeState>>,
    call_id: &str,
    response: Result<JsonValue, String>,
) -> Result<(), String> {
    let pending = state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pending_tool_calls
        .remove(call_id)
        .ok_or_else(|| format!("unknown tool call `{call_id}`"))?;

    if let Some(ack) = pending.in_flight_progress_ack {
        let _ = ack.send(());
    }
    if let Some(waiter) = pending.progress_waiter {
        let _ = waiter.send(None);
    }
    if let Some(result_tx) = pending.result_tx {
        let _ = result_tx.send(response);
    }
    Ok(())
}

pub(super) fn fire_timeout(state: &Arc<Mutex<RuntimeState>>, timeout_id: u64) -> bool {
    let removed = state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pending_timeouts
        .remove(&timeout_id);
    if let Some(mut timeout) = removed {
        timeout.cancel_token.cancel();
        if let Some(tx) = timeout.tx.take() {
            let _ = tx.send(true);
            return true;
        }
    }
    false
}

fn timeout_id_from_arg(value: Option<&HostValue>) -> Result<Option<u64>, String> {
    match value {
        None | Some(HostValue::Null) | Some(HostValue::Undefined) => Ok(None),
        Some(HostValue::Number(timeout_id)) => {
            if !timeout_id.is_finite() || *timeout_id <= 0.0 {
                Ok(None)
            } else {
                Ok(Some(timeout_id.trunc().min(u64::MAX as f64) as u64))
            }
        }
        Some(_) => Err("clearTimeout expects a numeric timeout id".to_string()),
    }
}

fn normalize_delay_ms(delay_ms: f64) -> u64 {
    if !delay_ms.is_finite() || delay_ms <= 0.0 {
        0
    } else {
        delay_ms.trunc().min(MAX_TIMEOUT_DELAY_MS as f64) as u64
    }
}
