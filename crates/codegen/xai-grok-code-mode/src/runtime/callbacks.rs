use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use psychoscript::Failure;
use psychoscript::HostFunction;
use psychoscript::HostResult;
use psychoscript::HostValue;
use psychoscript::Returned;
use serde_json::Value as JsonValue;
use tokio::sync::oneshot;
use xai_grok_code_mode_protocol::FunctionCallOutputContentItem;
use xai_grok_code_mode_protocol::NESTED_TOOL_PROGRESS_CAPACITY;
use xai_grok_code_mode_protocol::NestedToolProgress;

use super::PendingToolCall;
use super::RuntimeCommand;
use super::RuntimeEvent;
use super::RuntimeState;
use super::value::generated_image_output_hint;
use super::value::normalize_output_image;
use super::value::parse_image_detail_arg;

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
        let (timeout_id, runtime_command_tx) = {
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            let timeout_id = guard.next_timeout_id;
            guard.next_timeout_id = guard.next_timeout_id.saturating_add(1);
            let (tx, rx) = oneshot::channel();
            guard.pending_timeouts.insert(
                timeout_id,
                super::ScheduledTimeout {
                    tx: Some(tx),
                    rx: Some(rx),
                },
            );
            (timeout_id, guard.runtime_command_tx.clone())
        };
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(delay_ms));
            let _ = runtime_command_tx.send(RuntimeCommand::TimeoutFired { id: timeout_id });
        });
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
        if let Some(mut timeout) = removed
            && let Some(tx) = timeout.tx.take()
        {
            let _ = tx.send(false);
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
        let event_tx = state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .event_tx
            .clone();
        let _ = event_tx.send(RuntimeEvent::ContentItem(
            FunctionCallOutputContentItem::InputText { text },
        ));
        Ok(HostValue::Undefined)
    })
}

fn make_image_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let value = args.first().unwrap_or(&HostValue::Undefined);
        let detail_override = parse_image_detail_arg(args.get(1)).map_err(host_fail)?;
        let image_item = normalize_output_image(value, detail_override).map_err(host_fail)?;
        let event_tx = state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .event_tx
            .clone();
        let _ = event_tx.send(RuntimeEvent::ContentItem(image_item));
        Ok(HostValue::Undefined)
    })
}

fn make_generated_image_fn(state: Arc<Mutex<RuntimeState>>) -> HostFunction {
    HostFunction::new(move |args, _call| -> HostResult {
        let value = args.first().unwrap_or(&HostValue::Undefined);
        let output_hint = generated_image_output_hint(value).map_err(host_fail)?;
        let image_item = normalize_output_image(value, None).map_err(host_fail)?;
        let event_tx = state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .event_tx
            .clone();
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
        let serialized = match args.get(1) {
            Some(HostValue::String(json_text)) => {
                let raw = json_text.to_string_lossy();
                serde_json::from_str::<JsonValue>(&raw).map_err(|err| {
                    host_fail(format!("failed to serialize JavaScript value: {err}"))
                })?
            }
            _ => {
                return Err(host_fail(format!(
                    "Unable to store {key:?}. Only plain serializable objects can be stored."
                )));
            }
        };
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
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
        let (event_tx, call_id) = {
            let guard = state.lock().unwrap_or_else(|e| e.into_inner());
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
    if let Some(mut timeout) = removed
        && let Some(tx) = timeout.tx.take()
    {
        let _ = tx.send(true);
        return true;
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
        delay_ms.trunc().min(u64::MAX as f64) as u64
    }
}
