//! Capture tracing events for the pager's tracing pane.

use std::io;
use tokio::sync::mpsc;
use tracing_subscriber::fmt::MakeWriter;
pub use xai_grok_pager_widgets::tracing::{PushResult, TracingEntry, TracingModel};

/// Target for the full ACP update payload dump (plain JSON, no ANSI).
///
/// Off by default in release builds: serializing every update at streaming
/// rate (bash `raw_output` byte arrays reach hundreds of KB per line) plus
/// retention in the log channel was the 50-60GB OOM class. Payload fields on
/// this target must be wrapped in [`LazyJson`] so serialization only happens
/// inside a recording subscriber: the dev pane filter (dev builds) or the
/// firehose (`GROK_DEBUG_LOG` / `GROK_LOG_FILE`).
pub use xai_grok_telemetry::debug_log::ACP_UPDATE_PAYLOAD_TARGET;
/// Target for the always-on compact ACP update summary line (kind, ids,
/// status, payload sizes). Cheap to format at streaming rate.
///
/// Defined in `xai-grok-telemetry` so the firehose directives and the pager
/// filter share one constant (re-exported here for callsites).
pub use xai_grok_telemetry::debug_log::ACP_UPDATE_TARGET;
/// Lazily JSON-serializes a value inside `Display::fmt`.
///
/// Use as a `%`-captured event field so `serde_json::to_string` runs only
/// when a layer whose filter passed actually records the field. A bare
/// `serde_json::to_string(..)` macro argument is NOT lazy: the registry
/// includes filterless layers (e.g. the disabled-telemetry `NoOpLayer`s)
/// whose default `register_callsite` reports `Interest::always()`, globally
/// enabling the callsite — per-layer filters only gate recording, not
/// argument evaluation.
pub struct LazyJson<'a, T>(pub &'a T);
impl<T: serde::Serialize> std::fmt::Display for LazyJson<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&serde_json::to_string(self.0).unwrap_or_default())
    }
}
/// Capacity of the log channel between tracing-subscriber and the UI.
///
/// Bounded so a starved consumer (the event loop drains it only on ticks,
/// which are deprioritized below ACP traffic) caps retention at
/// `capacity x line size` instead of growing without limit. On overflow the
/// newest line is dropped and [`dropped_log_lines`] is incremented.
const LOG_CHANNEL_CAPACITY: usize = 16 * 1024;
/// Lines dropped due to a full log channel (process-wide).
static DROPPED_LOG_LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Total log lines dropped so far because the channel was full.
pub fn dropped_log_lines() -> u64 {
    DROPPED_LOG_LINES.load(std::sync::atomic::Ordering::Relaxed)
}
/// Type aliases for the channel endpoints.
pub type LogTx = mpsc::Sender<String>;
pub type LogRx = mpsc::Receiver<String>;
/// Factory that creates [`TracingChannelWriter`] instances for `tracing-subscriber`.
///
/// Implements [`MakeWriter`] so it can be passed to
/// `tracing_subscriber::fmt().with_writer(make_writer)`.
///
/// Created via [`TracingChannelMakeWriter::new()`], which returns the writer
/// factory and the receiving end of the channel.
#[derive(Clone)]
pub struct TracingChannelMakeWriter(LogTx);
impl TracingChannelMakeWriter {
    /// Create a new channel writer pair.
    ///
    /// Returns `(make_writer, receiver)`. Pass `make_writer` to
    /// `tracing_subscriber::fmt().with_writer(...)`. Poll `receiver` in your
    /// event loop and feed each `String` to [`TracingModel::push()`].
    pub fn new() -> (Self, LogRx) {
        let (tx, rx) = mpsc::channel(LOG_CHANNEL_CAPACITY);
        (Self(tx), rx)
    }
}
impl<'a> MakeWriter<'a> for TracingChannelMakeWriter {
    type Writer = TracingChannelWriter;
    fn make_writer(&'a self) -> Self::Writer {
        TracingChannelWriter { tx: self.0.clone() }
    }
}
/// Writer that sends each formatted log line to a bounded mpsc channel
/// (drop-on-full; see [`write()`](io::Write::write) — logging must never OOM
/// or back-pressure the runtime, so a full channel drops the line).
///
/// Created by [`TracingChannelMakeWriter`]. Each call to [`write()`](io::Write::write)
/// trims ASCII whitespace, skips empty lines, and sends the result as a `String`.
///
/// The receiver side (held by the event loop) drains these strings into a
/// [`TracingModel`].
#[derive(Clone)]
pub struct TracingChannelWriter {
    tx: LogTx,
}
impl io::Write for TracingChannelWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let s = String::from_utf8_lossy(buf.trim_ascii());
        if !s.is_empty() {
            match self.tx.try_send(s.into_owned()) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(_)) => {
                    DROPPED_LOG_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err(io::Error::other("tracing channel send failed"));
                }
            }
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
/// Return value from [`init_tracing()`].
///
/// Holds the receiving end of the log channel. The caller should poll `rx` in
/// the event loop and feed each `String` to [`TracingModel::push()`].
pub struct TracingHandle {
    /// Receive log lines here. Each string is a pre-formatted ANSI line from
    /// `tracing-subscriber`'s `Full` formatter.
    pub rx: LogRx,
}
/// Initialize a `tracing-subscriber` that captures formatted log lines into a
/// channel, ready for display in a [`TracingModel`].
///
/// This sets the global default subscriber. Call it once at startup, before any
/// `tracing::info!()` calls.
///
/// The subscriber uses:
/// - `Full` formatter (timestamp + level + target + message)
/// - ANSI colors enabled (`with_ansi(true)`)
/// - `RUST_LOG` env filter (defaults to `info` if unset)
///
/// Returns a [`TracingHandle`] whose `rx` field should be polled each tick.
///
/// # Example
///
/// ```ignore
/// let handle = init_tracing();
/// // In event loop:
/// while let Ok(line) = handle.rx.try_recv() {
///     model.push(&line);
/// }
/// ```
pub fn init_tracing() -> TracingHandle {
    use tracing_subscriber::{
        EnvFilter, Layer as _, filter::LevelFilter, fmt, layer::SubscriberExt as _,
    };
    use xai_grok_telemetry::debug_log::RMCP_SSE_NOISE_TARGET;
    let (make_writer, rx) = TracingChannelMakeWriter::new();
    let payload_level = if false { "debug" } else { "off" };
    let directives = format!(
        "xai_grok_shell=info,xai_grok_pager=trace,xai_grok_tools=info,xai_acp_lib=info,{RMCP_SSE_NOISE_TARGET}=error,sampling_log=off,{ACP_UPDATE_TARGET}=debug,{ACP_UPDATE_PAYLOAD_TARGET}={payload_level}"
    );
    let env_filter = EnvFilter::builder()
        .with_default_directive(LevelFilter::WARN.into())
        .parse_lossy(&directives);
    let fmt_layer = fmt::layer()
        .with_target(true)
        .with_ansi(true)
        .with_writer(make_writer);
    let otel_layer = xai_grok_telemetry::otel_layer::build_otel_layer(
        xai_grok_telemetry::otel_layer::OtelClientInfo {
            client_name: "grok-pager",
            client_version: xai_grok_version::version(),
            service_version: xai_grok_version::version_with_commit(),
            app_entrypoint: "tui",
        },
        xai_grok_shell::auth::credential_provider::build_default_otel_layer_config(),
    );
    let instrumentation_layer = xai_grok_telemetry::instrumentation::layer();
    let sampling_log_layer = xai_grok_telemetry::sampling_log::layer();
    let hooks_log_layer = xai_grok_telemetry::hooks_log::layer();
    let registry = tracing_subscriber::registry()
        .with(fmt_layer.with_filter(env_filter))
        .with(instrumentation_layer)
        .with(sampling_log_layer)
        .with(hooks_log_layer)
        .with(otel_layer);
    xai_grok_telemetry::debug_log::install_firehose(registry, "tui");
    xai_grok_telemetry::external::init(
        xai_grok_shell::agent::config::resolve_external_otel_config(
            xai_grok_telemetry::external::config::ExternalClientInfo {
                service_version: xai_grok_version::version_with_commit().to_owned(),
                client_version: xai_grok_version::version().to_owned(),
                app_entrypoint: "tui".to_owned(),
            },
        ),
    );
    TracingHandle { rx }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// Records whether `Serialize` ever ran.
    struct SerializeProbe(std::sync::Arc<std::sync::atomic::AtomicBool>);
    impl serde::Serialize for SerializeProbe {
        fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            s.serialize_str("probe-payload")
        }
    }
    /// Filterless layer with all-default methods, mirroring the disabled
    /// telemetry `NoOpLayer`s in the production registry: its default
    /// `register_callsite` reports `Interest::always()`, keeping every
    /// callsite globally enabled. This is the condition that defeats a bare
    /// (non-lazy) macro argument.
    struct FilterlessNoOp;
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for FilterlessNoOp {}
    /// Emit the production-shaped payload event against a registry with the
    /// given payload-target directive; return (serialized?, line received?).
    fn run_payload_event(directive: &str) -> (bool, bool) {
        use tracing_subscriber::layer::SubscriberExt as _;
        use tracing_subscriber::{EnvFilter, Layer as _};
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let probe = SerializeProbe(flag.clone());
        let (make_writer, mut rx) = TracingChannelMakeWriter::new();
        let fmt_layer = tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(make_writer)
            .with_filter(EnvFilter::new(directive));
        let subscriber = tracing_subscriber::registry()
            .with(fmt_layer)
            .with(FilterlessNoOp);
        tracing::subscriber::with_default(subscriber, || {
            tracing::debug!(
                target: "acp_update_payload",
                payload = %LazyJson(&probe),
                "[acp]",
            );
        });
        let serialized = flag.load(std::sync::atomic::Ordering::SeqCst);
        let line = rx.try_recv().ok();
        (serialized, line.is_some())
    }
    #[test]
    fn lazy_json_not_serialized_when_payload_target_off() {
        let (serialized, line_received) = run_payload_event("acp_update_payload=off");
        assert!(!serialized, "payload serialized despite target=off");
        assert!(!line_received, "no log line should be emitted");
    }
    #[test]
    fn lazy_json_serialized_when_payload_target_on() {
        let (serialized, line_received) = run_payload_event("acp_update_payload=debug");
        assert!(serialized, "payload should serialize when target enabled");
        assert!(line_received, "log line should be emitted");
    }
    #[test]
    fn lazy_json_display_renders_json() {
        assert_eq!(
            format!("{}", LazyJson(&serde_json::json!({"a": 1}))),
            r#"{"a":1}"#
        );
    }
    #[test]
    fn channel_writer_sends_trimmed_line() {
        use std::io::Write;
        let (make_writer, mut rx) = TracingChannelMakeWriter::new();
        let mut writer = make_writer.make_writer();
        writer.write_all(b"  hello world  \n").unwrap();
        let msg = rx.try_recv().unwrap();
        assert_eq!(msg, "hello world");
    }
    #[test]
    fn channel_writer_skips_empty() {
        use std::io::Write;
        let (make_writer, mut rx) = TracingChannelMakeWriter::new();
        let mut writer = make_writer.make_writer();
        writer.write_all(b"   \n").unwrap();
        writer.write_all(b"").unwrap();
        assert!(rx.try_recv().is_err());
    }
    #[test]
    fn channel_writer_returns_original_len() {
        use std::io::Write;
        let (make_writer, _rx) = TracingChannelMakeWriter::new();
        let mut writer = make_writer.make_writer();
        let input = b"hello\n";
        let n = writer.write(input).unwrap();
        assert_eq!(n, input.len());
    }
    #[test]
    fn channel_writer_error_on_closed_receiver() {
        use std::io::Write;
        let (make_writer, rx) = TracingChannelMakeWriter::new();
        let mut writer = make_writer.make_writer();
        drop(rx);
        let result = writer.write(b"hello");
        assert!(result.is_err());
    }
    #[test]
    fn channel_writer_multiple_writes() {
        use std::io::Write;
        let (make_writer, mut rx) = TracingChannelMakeWriter::new();
        let mut writer = make_writer.make_writer();
        writer.write_all(b"line 1\n").unwrap();
        writer.write_all(b"line 2\n").unwrap();
        writer.write_all(b"line 3\n").unwrap();
        assert_eq!(rx.try_recv().unwrap(), "line 1");
        assert_eq!(rx.try_recv().unwrap(), "line 2");
        assert_eq!(rx.try_recv().unwrap(), "line 3");
    }
    #[test]
    fn channel_writer_preserves_ansi() {
        use std::io::Write;
        let (make_writer, mut rx) = TracingChannelMakeWriter::new();
        let mut writer = make_writer.make_writer();
        let ansi_line = b"\x1b[32m INFO\x1b[0m  hello\n";
        writer.write_all(ansi_line).unwrap();
        let msg = rx.try_recv().unwrap();
        assert!(
            msg.contains("\x1b[32m"),
            "ANSI should be preserved: {msg:?}"
        );
        assert!(msg.contains("INFO"), "content should be preserved: {msg:?}");
    }
    #[test]
    fn channel_to_model_end_to_end() {
        use crate::views::list_pane::ListItem;
        use std::io::Write;
        let (make_writer, mut rx) = TracingChannelMakeWriter::new();
        let mut model = TracingModel::new(100, 10);
        let mut writer = make_writer.make_writer();
        writer
            .write_all(b"\x1b[32m INFO\x1b[0m  hello from tracing\n")
            .unwrap();
        writer
            .write_all(b"\x1b[31mERROR\x1b[0m  something went wrong\n")
            .unwrap();
        drop(writer);
        while let Ok(line) = rx.try_recv() {
            model.push(&line);
        }
        assert_eq!(model.len(), 2);
        let slice = model.as_slice();
        assert!(slice[0].search_text().contains("hello from tracing"));
        assert!(slice[1].search_text().contains("something went wrong"));
        let content: String = slice[0]
            .content()
            .spans
            .iter()
            .map(|s| s.content.as_ref())
            .collect();
        assert!(
            content.contains("INFO") && content.contains("hello from tracing"),
            "content should contain log text: {content:?}"
        );
    }
    #[test]
    fn channel_to_model_with_eviction() {
        use std::io::Write;
        let (make_writer, mut rx) = TracingChannelMakeWriter::new();
        let mut model = TracingModel::new(3, 2);
        let mut writer = make_writer.make_writer();
        for i in 0..6 {
            writer.write_all(format!("line {i}\n").as_bytes()).unwrap();
        }
        drop(writer);
        while let Ok(line) = rx.try_recv() {
            model.push(&line);
        }
        assert_eq!(model.len(), 3);
        assert_eq!(model.as_slice()[0].plain(), "line 3");
        assert_eq!(model.as_slice()[2].plain(), "line 5");
    }
    #[test]
    fn make_writer_is_clone() {
        let (mw, _rx) = TracingChannelMakeWriter::new();
        let _mw2 = mw.clone();
    }
}
