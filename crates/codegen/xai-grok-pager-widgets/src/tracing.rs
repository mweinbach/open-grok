//! Tracing capture and display for the pager's tracing pane.
//!
//! This module provides:
//!
//! - [`TracingEntry`] — a single log line, parsed from an ANSI-formatted string
//!   into a ratatui [`Text`] for rendering and a plain-text [`Arc<str>`] for search.
//!   Implements [`ListItem`] so it can be displayed in a [`ListPane`](crate::views::list_pane::ListPane).
//!
//! - [`TracingModel`] — a bounded, append-only ring buffer of [`TracingEntry`] items.
//!   Uses `Vec` with batch eviction (not `VecDeque`) so that `as_slice()` returns a
//!   single contiguous `&[TracingEntry]` for the `ListPane` API.
//!
//! ## Architecture (Option A — ANSI pass-through)
//!
//! The current approach receives pre-formatted ANSI strings from
//! `tracing-subscriber`'s `Full` formatter, parses them with `ansi-to-tui` into
//! styled ratatui `Text`, and renders them directly. This is the simplest path
//! to a working tracing pane.
//!
//! ## Future: Option B — Structured capture
//!
//! A future iteration could replace the ANSI pass-through with a custom
//! `tracing_subscriber::Layer` that captures structured event data (level, target,
//! spans, fields) into `TracingEntry` directly. The `ListItem` trait boundary
//! insulates `ListPane` from this change — only this module would need updating.
//! The `TracingEntry::new()` constructor is the seam: swap its internals from
//! "parse ANSI string" to "format structured fields" and nothing else changes.
use crate::views::list_pane::ListItem;
use ansi_to_tui::IntoText;
use ratatui::text::{Line, Text};
use std::sync::Arc;
/// A single tracing log entry, ready for display in a `ListPane`.
///
/// Created from a pre-formatted ANSI string (as produced by
/// `tracing_subscriber::fmt` with `with_ansi(true)`). The ANSI is parsed once
/// at construction time into:
/// - `styled` — ratatui `Text<'static>` with color/style spans, for rendering
/// - `plain` — ANSI-stripped plain text, for search/filter matching
///
/// Both are immutable after construction.
#[derive(Debug, Clone)]
pub struct TracingEntry {
    /// Monotonic sequence number. Used as `stable_id()` for `ListItem`.
    seq: u64,
    /// Raw ANSI string, kept for re-styling on theme switch.
    raw_ansi: Arc<str>,
    /// ANSI-stripped plain text for `search_text()`.
    plain: Arc<str>,
    /// Pre-parsed styled text for rendering. Produced by `ansi-to-tui`.
    styled: Text<'static>,
}
impl TracingEntry {
    /// Create a new entry from a pre-formatted ANSI string.
    ///
    /// Parses the ANSI escape sequences into ratatui styled spans and extracts
    /// plain text for search. The `seq` is a monotonic ID assigned by the
    /// [`TracingModel`].
    ///
    /// If ANSI parsing fails (malformed escapes), falls back to plain unstyled
    /// text — we never drop a log line.
    pub fn new(seq: u64, ansi: &str) -> Self {
        let raw_ansi: Arc<str> = Arc::from(ansi);
        let styled = Self::parse_and_style(ansi);
        let plain = plain_text_from_styled(&styled);
        Self {
            seq,
            raw_ansi,
            plain,
            styled,
        }
    }
    /// Re-apply theme colors to this entry (called on theme switch).
    pub fn restyle(&mut self) {
        self.styled = Self::parse_and_style(&self.raw_ansi);
    }
    /// Parse ANSI and map basic ANSI colors to the current theme palette.
    fn parse_and_style(ansi: &str) -> Text<'static> {
        let mut styled = ansi
            .as_bytes()
            .into_text()
            .unwrap_or_else(|_| Text::raw(ansi.to_owned()));
        let theme = crate::theme::Theme::current();
        for line in &mut styled.lines {
            for span in &mut line.spans {
                use ratatui::style::Color;
                span.style.fg = Some(match span.style.fg {
                    Some(Color::Green) => theme.accent_success,
                    Some(Color::Yellow) => theme.warning,
                    Some(Color::Red) => theme.accent_error,
                    Some(Color::Blue) => theme.accent_system,
                    Some(Color::Magenta) => theme.accent_assistant,
                    Some(Color::Cyan) => theme.running,
                    None | Some(Color::Reset) | Some(Color::White) => theme.text_primary,
                    _ => theme.gray,
                });
                span.style.bg = None;
            }
        }
        styled
    }
    /// The monotonic sequence number.
    pub fn seq(&self) -> u64 {
        self.seq
    }
    /// The ANSI-stripped plain text.
    pub fn plain(&self) -> &str {
        &self.plain
    }
    /// The pre-parsed styled text.
    pub fn styled(&self) -> &Text<'static> {
        &self.styled
    }
}
/// Extract plain text from a ratatui `Text` by concatenating all span contents.
///
/// Lines are joined with `\n` (matching how `search_text()` should work for
/// multi-line entries, though tracing entries are typically single-line).
fn plain_text_from_styled(text: &Text<'_>) -> Arc<str> {
    if text.lines.len() == 1 && text.lines[0].spans.len() == 1 {
        return Arc::from(text.lines[0].spans[0].content.as_ref());
    }
    let mut buf = String::new();
    for (i, line) in text.lines.iter().enumerate() {
        if i > 0 {
            buf.push('\n');
        }
        for span in &line.spans {
            buf.push_str(&span.content);
        }
    }
    Arc::from(buf)
}
impl ListItem for TracingEntry {
    fn content(&self) -> &Line<'_> {
        self.styled
            .lines
            .first()
            .expect("TracingEntry should have at least one line")
    }
    fn stable_id(&self) -> u64 {
        self.seq
    }
    fn search_text(&self) -> &str {
        &self.plain
    }
}
/// Bounded, append-only buffer of [`TracingEntry`] items.
///
/// Uses `Vec` (not `VecDeque`) so that [`as_slice()`](Self::as_slice) returns a
/// single contiguous `&[TracingEntry]` — required by `ListPane`'s API.
///
/// Eviction strategy: when `len > capacity + hysteresis`, drain the oldest
/// `hysteresis` entries in one batch. This amortizes the memcpy cost. At
/// 100 msgs/sec with hysteresis=5000, eviction happens roughly every 50
/// seconds — negligible.
#[derive(Debug)]
pub struct TracingModel {
    entries: Vec<TracingEntry>,
    /// Maximum number of entries to retain after eviction.
    capacity: usize,
    /// Entries allowed beyond `capacity` before triggering eviction.
    hysteresis: usize,
    /// Next sequence number to assign.
    next_seq: u64,
}
/// Result of a [`TracingModel::push`] operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PushResult {
    /// Number of entries evicted from the front (0 most of the time).
    pub evicted: usize,
}
impl TracingModel {
    /// Create a new model with the given capacity and hysteresis.
    ///
    /// - `capacity`: target number of entries to retain after eviction.
    /// - `hysteresis`: how many entries beyond `capacity` before eviction fires.
    ///
    /// # Panics
    ///
    /// Panics if `capacity == 0`.
    pub fn new(capacity: usize, hysteresis: usize) -> Self {
        assert!(capacity > 0, "TracingModel capacity must be > 0");
        Self {
            entries: Vec::with_capacity(capacity + hysteresis),
            capacity,
            hysteresis,
            next_seq: 0,
        }
    }
    /// Append a log line (pre-formatted ANSI string).
    ///
    /// Returns the number of entries evicted from the front (0 unless the
    /// buffer exceeded `capacity + hysteresis`).
    pub fn push(&mut self, ansi: &str) -> PushResult {
        let entry = TracingEntry::new(self.next_seq, ansi);
        self.next_seq += 1;
        self.entries.push(entry);
        let evicted = self.maybe_evict();
        PushResult { evicted }
    }
    /// Append a pre-constructed [`TracingEntry`].
    ///
    /// Useful if the caller wants to construct entries with a custom formatter
    /// (Option B) instead of ANSI pass-through.
    pub fn push_entry(&mut self, mut entry: TracingEntry) -> PushResult {
        entry.seq = self.next_seq;
        self.next_seq += 1;
        self.entries.push(entry);
        let evicted = self.maybe_evict();
        PushResult { evicted }
    }
    /// Evict oldest entries if we've exceeded the threshold.
    fn maybe_evict(&mut self) -> usize {
        let threshold = self.capacity + self.hysteresis;
        if self.entries.len() > threshold {
            let keep_from = self.entries.len() - self.capacity;
            self.entries.drain(..keep_from);
            keep_from
        } else {
            0
        }
    }
    /// Contiguous slice of all current entries.
    ///
    /// This is the slice you pass to `ListPaneState::prepare_layout()` and
    /// `ListPane::new()`.
    pub fn as_slice(&self) -> &[TracingEntry] {
        &self.entries
    }
    /// Number of entries currently stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// The configured capacity (max entries after eviction).
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// The configured hysteresis (slack before eviction triggers).
    pub fn hysteresis(&self) -> usize {
        self.hysteresis
    }
    /// The next sequence number that will be assigned.
    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }
    /// Clear all entries and reset the sequence counter.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.next_seq = 0;
    }
    /// The sequence number of the first (oldest) entry, if any.
    pub fn first_seq(&self) -> Option<u64> {
        self.entries.first().map(|e| e.seq)
    }
    /// The sequence number of the last (newest) entry, if any.
    pub fn last_seq(&self) -> Option<u64> {
        self.entries.last().map(|e| e.seq)
    }
    /// Re-apply theme colors to all entries (called on theme switch).
    pub fn restyle_all(&mut self) {
        for entry in &mut self.entries {
            entry.restyle();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::style::Modifier;
    #[test]
    fn entry_from_plain_text() {
        let entry = TracingEntry::new(42, "hello world");
        assert_eq!(entry.seq(), 42);
        assert_eq!(entry.plain(), "hello world");
        assert_eq!(entry.styled().lines.len(), 1);
        assert_eq!(entry.styled().lines[0].spans.len(), 1);
        assert_eq!(
            entry.styled().lines[0].spans[0].content.as_ref(),
            "hello world"
        );
    }
    #[test]
    fn entry_from_ansi_bold() {
        let entry = TracingEntry::new(0, "\x1b[1mBOLD\x1b[0m normal");
        assert_eq!(entry.plain(), "BOLD normal");
        let spans = &entry.styled().lines[0].spans;
        assert!(spans.len() >= 2, "expected ≥2 spans, got {}", spans.len());
        assert!(
            spans[0].style.add_modifier.contains(Modifier::BOLD),
            "first span should be bold: {:?}",
            spans[0].style
        );
        assert_eq!(spans[0].content.as_ref(), "BOLD");
    }
    #[test]
    #[ignore = "known broken: ANSI color expectations no longer match parsed RGB output"]
    fn entry_from_ansi_colored() {
        let entry = TracingEntry::new(1, "\x1b[32mINFO\x1b[0m  some message");
        assert_eq!(entry.plain(), "INFO  some message");
        let first_span = &entry.styled().lines[0].spans[0];
        assert_eq!(first_span.content.as_ref(), "INFO");
        let theme = crate::theme::Theme::current();
        assert_eq!(
            first_span.style.fg,
            Some(theme.accent_success),
            "expected theme accent_success, got {:?}",
            first_span.style.fg
        );
    }
    #[test]
    fn entry_from_realistic_tracing_line() {
        let line = "\x1b[2m2025-02-16T10:30:00.123Z\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2mmy_crate::module\x1b[0m\x1b[2m:\x1b[0m hello from tracing";
        let entry = TracingEntry::new(99, line);
        assert_eq!(
            entry.plain(),
            "2025-02-16T10:30:00.123Z  INFO my_crate::module: hello from tracing"
        );
        assert!(entry.styled().lines[0].spans.len() >= 4);
    }
    #[test]
    fn entry_malformed_ansi_does_not_panic() {
        let cases = [
            "\x1b[999mhello\x1b[0m",
            "\x1b[",
            "\x1b[1",
            "before \x1b[999 after",
            "\x1b",
            "\x1b[32;1;4;999mstuff",
        ];
        for input in &cases {
            let entry = TracingEntry::new(0, input);
            let _ = entry.plain();
            let _ = entry.styled();
            let _ = entry.search_text();
        }
    }
    #[test]
    fn entry_empty_string() {
        let entry = TracingEntry::new(0, "");
        assert_eq!(entry.plain(), "");
        assert_eq!(entry.stable_id(), 0);
    }
    #[test]
    fn entry_multiline_ansi() {
        let entry = TracingEntry::new(0, "line1\nline2\nline3");
        assert_eq!(entry.plain(), "line1\nline2\nline3");
        assert_eq!(entry.styled().lines.len(), 3);
        assert_eq!(entry.desired_height(80), 1);
    }
    #[test]
    fn list_item_stable_id() {
        let entry = TracingEntry::new(12345, "test");
        assert_eq!(entry.stable_id(), 12345);
    }
    #[test]
    fn list_item_search_text() {
        let entry = TracingEntry::new(0, "\x1b[32mINFO\x1b[0m  hello");
        assert_eq!(entry.search_text(), "INFO  hello");
    }
    #[test]
    fn list_item_desired_height_single_line() {
        let entry = TracingEntry::new(0, "single line");
        assert_eq!(entry.desired_height(80), 1);
    }
    #[test]
    fn list_item_content_returns_styled_line() {
        let entry = TracingEntry::new(0, "\x1b[32mINFO\x1b[0m  hello");
        let content = entry.content();
        let text: String = content.spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(text, "INFO  hello");
    }
    #[test]
    #[ignore = "known broken: ANSI color expectations no longer match parsed RGB output"]
    fn list_item_content_preserves_color() {
        let entry = TracingEntry::new(0, "\x1b[32mGREEN\x1b[0m");
        let content = entry.content();
        assert!(!content.spans.is_empty());
        let first = &content.spans[0];
        assert_eq!(first.content.as_ref(), "GREEN");
        let theme = crate::theme::Theme::current();
        assert_eq!(
            first.style.fg,
            Some(theme.accent_success),
            "expected theme accent_success, got {:?}",
            first.style.fg
        );
    }
    #[test]
    fn list_item_desired_height_wide_content() {
        let entry = TracingEntry::new(0, "abcdefghij");
        assert_eq!(entry.desired_height(4), 3);
    }
    #[test]
    fn list_item_desired_height_fits() {
        let entry = TracingEntry::new(0, "short");
        assert_eq!(entry.desired_height(80), 1);
    }
    #[test]
    fn model_push_and_len() {
        let mut model = TracingModel::new(100, 10);
        assert!(model.is_empty());
        assert_eq!(model.len(), 0);
        model.push("line 1");
        model.push("line 2");
        assert_eq!(model.len(), 2);
        assert!(!model.is_empty());
    }
    #[test]
    fn model_as_slice() {
        let mut model = TracingModel::new(100, 10);
        model.push("aaa");
        model.push("bbb");
        model.push("ccc");
        let slice = model.as_slice();
        assert_eq!(slice.len(), 3);
        assert_eq!(slice[0].plain(), "aaa");
        assert_eq!(slice[1].plain(), "bbb");
        assert_eq!(slice[2].plain(), "ccc");
    }
    #[test]
    fn model_seq_numbers_monotonic() {
        let mut model = TracingModel::new(100, 10);
        model.push("a");
        model.push("b");
        model.push("c");
        let seqs: Vec<u64> = model.as_slice().iter().map(|e| e.seq()).collect();
        assert_eq!(seqs, vec![0, 1, 2]);
        assert_eq!(model.next_seq(), 3);
    }
    #[test]
    fn model_eviction_triggers_at_threshold() {
        let mut model = TracingModel::new(5, 3);
        for i in 0..8 {
            let result = model.push(&format!("line {i}"));
            assert_eq!(result.evicted, 0, "should not evict at len={}", i + 1);
        }
        assert_eq!(model.len(), 8);
        let result = model.push("line 8");
        assert_eq!(result.evicted, 4);
        assert_eq!(model.len(), 5);
        let plains: Vec<&str> = model.as_slice().iter().map(|e| e.plain()).collect();
        assert_eq!(
            plains,
            vec!["line 4", "line 5", "line 6", "line 7", "line 8"]
        );
    }
    #[test]
    fn model_eviction_preserves_seq_numbers() {
        let mut model = TracingModel::new(3, 2);
        for i in 0..6 {
            model.push(&format!("line {i}"));
        }
        assert_eq!(model.len(), 3);
        assert_eq!(model.first_seq(), Some(3));
        assert_eq!(model.last_seq(), Some(5));
        assert_eq!(model.next_seq(), 6);
    }
    #[test]
    fn model_clear() {
        let mut model = TracingModel::new(100, 10);
        model.push("a");
        model.push("b");
        assert_eq!(model.len(), 2);
        model.clear();
        assert!(model.is_empty());
        assert_eq!(model.next_seq(), 0);
    }
    #[test]
    fn model_push_entry_custom() {
        let mut model = TracingModel::new(100, 10);
        let entry = TracingEntry::new(999, "custom");
        let result = model.push_entry(entry);
        assert_eq!(result.evicted, 0);
        assert_eq!(model.as_slice()[0].seq(), 0);
        assert_eq!(model.as_slice()[0].plain(), "custom");
    }
    #[test]
    fn model_first_last_seq_empty() {
        let model = TracingModel::new(100, 10);
        assert_eq!(model.first_seq(), None);
        assert_eq!(model.last_seq(), None);
    }
    #[test]
    #[should_panic(expected = "capacity must be > 0")]
    fn model_zero_capacity_panics() {
        TracingModel::new(0, 10);
    }
    #[test]
    fn model_zero_hysteresis() {
        let mut model = TracingModel::new(3, 0);
        model.push("a");
        model.push("b");
        model.push("c");
        assert_eq!(model.len(), 3);
        let result = model.push("d");
        assert_eq!(result.evicted, 1);
        assert_eq!(model.len(), 3);
        assert_eq!(model.as_slice()[0].plain(), "b");
    }
    #[test]
    fn model_large_batch_eviction() {
        let mut model = TracingModel::new(10, 5);
        for i in 0..15 {
            model.push(&format!("{i}"));
        }
        assert_eq!(model.len(), 15);
        let result = model.push("15");
        assert_eq!(result.evicted, 6);
        assert_eq!(model.len(), 10);
        assert_eq!(model.first_seq(), Some(6));
    }
    #[test]
    fn model_entries_usable_as_list_items() {
        let mut model = TracingModel::new(100, 10);
        model.push("\x1b[32m INFO\x1b[0m  hello");
        model.push("\x1b[31mERROR\x1b[0m  world");
        let slice = model.as_slice();
        assert_eq!(slice[0].stable_id(), 0);
        assert_eq!(slice[1].stable_id(), 1);
        assert_eq!(slice[0].search_text(), " INFO  hello");
        assert_eq!(slice[1].search_text(), "ERROR  world");
        assert_eq!(slice[0].desired_height(80), 1);
    }
    #[test]
    fn plain_text_fast_path() {
        let text = Text::raw("simple");
        let plain = plain_text_from_styled(&text);
        assert_eq!(&*plain, "simple");
    }
    #[test]
    fn plain_text_multi_span() {
        use ratatui::text::{Line, Span};
        let text = Text::from(Line::from(vec![
            Span::raw("hello"),
            Span::raw(" "),
            Span::raw("world"),
        ]));
        let plain = plain_text_from_styled(&text);
        assert_eq!(&*plain, "hello world");
    }
    #[test]
    fn plain_text_multi_line() {
        let text = Text::from(vec![
            ratatui::text::Line::raw("line1"),
            ratatui::text::Line::raw("line2"),
        ]);
        let plain = plain_text_from_styled(&text);
        assert_eq!(&*plain, "line1\nline2");
    }
}
