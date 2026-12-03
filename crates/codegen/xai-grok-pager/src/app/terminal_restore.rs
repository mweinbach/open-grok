//! Terminal teardown shared by the post-loop restore, the panic hook and the signal path.
//!
//! [`emit_terminal_teardown_sequences`] defines the on-wire teardown byte order exactly once; the kitty keyboard pop
//! inside it happens at most once per push. The panic hook runs it through [`run_bounded_teardown`]; the signal path
//! calls it directly, without draining the writer.
//! The post-loop restore alone joins the stdin reader first and fences the pop with a DA1 round trip before raw mode ends.
//!
//! Fork note: the writer join stays unbounded (`WriterThread::join`), so the restore cannot observe a timed-out writer
//! the way upstream does. The fence therefore always sees `writer_timed_out = false`; threading a real signal through
//! needs the render crate to port upstream's bounded `WriterJoin::join_within` first.

use std::io::{self, Write};
use std::panic;
use std::sync::atomic::{AtomicBool, Ordering};

use crossterm::cursor::{self, SetCursorStyle};
use crossterm::event;
use crossterm::execute;
use crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};

use crate::app::reader_thread::{READER_JOIN_GRACE, ReaderJoin, ReaderThread};
use crate::app::teardown_fence::{TeardownFence, TeardownFenceReport};
use crate::app::{
    CURSOR_STYLE_FORCED, GBOOM_KEYBOARD_PUSHED, MOUSE_CAPTURE_ENABLED, ScreenMode,
    current_screen_mode, pop_gboom_keyboard_flags, signal_handler,
};
use crate::render::draw::{PagerTerminal, WriterThread};

/// Per-screen Kitty keyboard stack occupancy. Terminals supporting the Kitty
/// keyboard enhancement protocol maintain independent stacks for the main
/// screen buffer and the alternate screen buffer, so switching screens in
/// process must pop the old screen before switching and push onto the new
/// screen after switching.
static KITTY_MAIN_PUSHED: AtomicBool = AtomicBool::new(false);
static KITTY_ALT_PUSHED: AtomicBool = AtomicBool::new(false);

/// True while the TUI has temporarily yielded the terminal to `$EDITOR`/`$PAGER`
/// or `SIGTSTP`, so a nested `SIGTSTP` does not double-suspend or corrupt the
/// child's terminal state.
static TERMINAL_SUSPENDED: AtomicBool = AtomicBool::new(false);

pub(super) fn is_suspended() -> bool {
    TERMINAL_SUSPENDED.load(Ordering::Acquire)
}

/// Record that Kitty keyboard enhancement flags were pushed on the active
/// screen buffer during `init_terminal`.
pub(super) fn record_kitty_pushed(is_fullscreen: bool, flags: event::KeyboardEnhancementFlags) {
    crate::terminal::set_pushed_kitty_flags(flags);
    let pushed = !flags.is_empty();
    KITTY_MAIN_PUSHED.store(pushed && !is_fullscreen, Ordering::Release);
    KITTY_ALT_PUSHED.store(pushed && is_fullscreen, Ordering::Release);
}

/// Pure wire writer for switching between main and alternate screens while
/// keeping both per-screen Kitty keyboard stacks balanced.
pub(super) fn write_screen_switch_kitty_and_alt<W: Write>(
    writer: &mut W,
    from_fullscreen: bool,
    to_fullscreen: bool,
    flags: event::KeyboardEnhancementFlags,
    main_pushed: &AtomicBool,
    alt_pushed: &AtomicBool,
) -> io::Result<()> {
    if from_fullscreen == to_fullscreen {
        return Ok(());
    }
    if from_fullscreen {
        // Alt -> Main: pop Alt Kitty stack BEFORE leaving alt-screen, then
        // push onto Main Kitty stack AFTER arriving on main screen.
        if alt_pushed.swap(false, Ordering::AcqRel) {
            execute!(writer, event::PopKeyboardEnhancementFlags)?;
        }
        execute!(writer, LeaveAlternateScreen)?;
        if !flags.is_empty() && !main_pushed.swap(true, Ordering::AcqRel) {
            execute!(writer, event::PushKeyboardEnhancementFlags(flags))?;
        }
    } else {
        // Main -> Alt: pop Main Kitty stack BEFORE entering alt-screen, then
        // push onto Alt Kitty stack AFTER arriving on alt-screen.
        if main_pushed.swap(false, Ordering::AcqRel) {
            execute!(writer, event::PopKeyboardEnhancementFlags)?;
        }
        execute!(writer, EnterAlternateScreen)?;
        if !flags.is_empty() && !alt_pushed.swap(true, Ordering::AcqRel) {
            execute!(writer, event::PushKeyboardEnhancementFlags(flags))?;
        }
    }
    Ok(())
}

/// Switch between main and alternate screens on the live TUI stderr while
/// popping Kitty keyboard flags on the old screen and re-pushing them on the
/// new screen.
pub(super) fn switch_screen_with_kitty(from_fullscreen: bool, to_fullscreen: bool) {
    if from_fullscreen == to_fullscreen {
        return;
    }
    let flags = crate::terminal::pushed_kitty_flags();
    // Backward compatibility: if flags were recorded via `set_pushed_kitty_flags`
    // without `record_kitty_pushed`, seed the outgoing screen slot.
    if !flags.is_empty()
        && !KITTY_MAIN_PUSHED.load(Ordering::Acquire)
        && !KITTY_ALT_PUSHED.load(Ordering::Acquire)
    {
        if from_fullscreen {
            KITTY_ALT_PUSHED.store(true, Ordering::Release);
        } else {
            KITTY_MAIN_PUSHED.store(true, Ordering::Release);
        }
    }
    xai_grok_shell::util::with_locked_stderr(|stderr| {
        let _ = write_screen_switch_kitty_and_alt(
            stderr,
            from_fullscreen,
            to_fullscreen,
            flags,
            &KITTY_MAIN_PUSHED,
            &KITTY_ALT_PUSHED,
        );
    });
}

/// Snapshot of TUI terminal modes disabled during `$EDITOR`/`$PAGER` child
/// execution or `SIGTSTP`, used to restore the exact same modes afterward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TerminalSuspendSnapshot {
    pub(crate) screen_mode: ScreenMode,
    pub(crate) mouse_captured: bool,
    pub(crate) kitty_flags: event::KeyboardEnhancementFlags,
    pub(crate) kitty_was_pushed: bool,
    pub(crate) gboom_pushed: bool,
    pub(crate) cursor_style_forced: bool,
}

/// Write the escape sequences that cleanly disable all active TUI modes before
/// leaving raw mode for a child process (`$EDITOR`/`$PAGER`) or `SIGTSTP`.
pub(super) fn write_suspend_modes<W: Write>(
    writer: &mut W,
    snap: &TerminalSuspendSnapshot,
) -> io::Result<()> {
    execute!(writer, crossterm::terminal::EndSynchronizedUpdate)?;
    writer.write_all(xai_crash_handler::terminal::MOUSE_PASTE_RESET)?;
    #[cfg(windows)]
    if snap.mouse_captured {
        execute!(writer, event::DisableMouseCapture)?;
    }
    execute!(writer, event::DisableFocusChange)?;
    if snap.gboom_pushed {
        execute!(writer, event::PopKeyboardEnhancementFlags)?;
    }
    if snap.kitty_was_pushed {
        execute!(writer, event::PopKeyboardEnhancementFlags)?;
    }
    if snap.cursor_style_forced {
        execute!(writer, SetCursorStyle::DefaultUserShape)?;
    }
    execute!(writer, cursor::Show)?;
    if snap.screen_mode.is_fullscreen() {
        execute!(writer, LeaveAlternateScreen)?;
    }
    writer.flush()
}

/// Write the escape sequences that restore all TUI modes captured in `snap`
/// after re-entering raw mode (post-`$EDITOR`/`$PAGER` or post-`SIGCONT`).
pub(super) fn write_resume_modes<W: Write>(
    writer: &mut W,
    snap: &TerminalSuspendSnapshot,
) -> io::Result<()> {
    if snap.screen_mode.is_fullscreen() {
        execute!(writer, EnterAlternateScreen)?;
    }
    if snap.mouse_captured {
        execute!(writer, event::EnableMouseCapture)?;
    } else if snap.screen_mode.is_minimal()
        && crate::terminal::terminal_context().mouse_reporting_leaks_as_raw_text()
    {
        writer.write_all(xai_crash_handler::terminal::MOUSE_TRACKING_RESET)?;
    }
    execute!(
        writer,
        event::EnableFocusChange,
        event::EnableBracketedPaste,
        cursor::Hide,
    )?;
    if snap.kitty_was_pushed && !snap.kitty_flags.is_empty() {
        execute!(
            writer,
            event::PushKeyboardEnhancementFlags(snap.kitty_flags)
        )?;
    }
    if snap.gboom_pushed {
        let gboom_flags = event::KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
            | event::KeyboardEnhancementFlags::REPORT_EVENT_TYPES
            | event::KeyboardEnhancementFlags::REPORT_ALL_KEYS_AS_ESCAPE_CODES;
        execute!(writer, event::PushKeyboardEnhancementFlags(gboom_flags))?;
    }
    writer.flush()
}

/// Suspend all active TUI terminal modes on stderr and return a snapshot for
/// [`resume_terminal_modes`]. Caller should call `disable_raw_mode()` right
/// after this returns.
pub(crate) fn suspend_terminal_modes(screen_mode: ScreenMode) -> TerminalSuspendSnapshot {
    TERMINAL_SUSPENDED.store(true, Ordering::Release);
    let kitty_flags = crate::terminal::pushed_kitty_flags();
    let active_kitty_slot = if screen_mode.is_fullscreen() {
        &KITTY_ALT_PUSHED
    } else {
        &KITTY_MAIN_PUSHED
    };
    let kitty_was_pushed =
        active_kitty_slot.swap(false, Ordering::AcqRel) || !kitty_flags.is_empty();
    let gboom_pushed = GBOOM_KEYBOARD_PUSHED.swap(false, Ordering::AcqRel);
    let snap = TerminalSuspendSnapshot {
        screen_mode,
        mouse_captured: MOUSE_CAPTURE_ENABLED.load(Ordering::Acquire),
        kitty_flags,
        kitty_was_pushed,
        gboom_pushed,
        cursor_style_forced: CURSOR_STYLE_FORCED.load(Ordering::Acquire),
    };
    xai_grok_shell::util::with_locked_stderr(|stderr| {
        let _ = write_suspend_modes(stderr, &snap);
    });
    snap
}

/// Restore all TUI terminal modes previously disabled by
/// [`suspend_terminal_modes`]. Caller should call `enable_raw_mode()` right
/// before this runs.
pub(crate) fn resume_terminal_modes(snap: &TerminalSuspendSnapshot) {
    xai_grok_shell::util::with_locked_stderr(|stderr| {
        let _ = write_resume_modes(stderr, snap);
    });
    if snap.kitty_was_pushed && !snap.kitty_flags.is_empty() {
        let active_kitty_slot = if snap.screen_mode.is_fullscreen() {
            &KITTY_ALT_PUSHED
        } else {
            &KITTY_MAIN_PUSHED
        };
        active_kitty_slot.store(true, Ordering::Release);
    }
    if snap.gboom_pushed {
        GBOOM_KEYBOARD_PUSHED.store(true, Ordering::Release);
    }
    crate::theme::apply_cursor_color();
    TERMINAL_SUSPENDED.store(false, Ordering::Release);
}

/// Drop the terminal (closing the writer mpsc channel) and join the
/// writer thread. After this returns, subsequent direct stderr writes
/// are guaranteed to land strictly after every queued frame.
fn drain_writer_thread_before_teardown(
    terminal: PagerTerminal,
    writer_thread: WriterThread,
) -> io::Result<()> {
    drop(terminal);
    writer_thread.join()
}

/// Write raw CSI sequences to disable mouse tracking and bracketed paste.
///
/// Best-effort: failures are silently ignored since this runs on teardown
/// and panic paths where stderr may already be broken.
fn disable_mouse_paste_raw() {
    xai_grok_shell::util::with_locked_stderr(|stderr| {
        let _ = stderr.write_all(xai_crash_handler::terminal::MOUSE_PASTE_RESET);
        let _ = stderr.flush();
    });
}

/// Inline teardown escape sequences in the canonical order, shared by
/// `restore_terminal` and `set_panic_hook` so the on-wire byte order is
/// defined exactly once.
///
/// Order: EndSynchronizedUpdate -> reset_cursor_color ->
/// disable_mouse_paste_raw -> DisableFocusChange -> pop kitty (if pushed)
/// -> mode-specific final block. EndSynchronizedUpdate is emitted first so multiplexers
/// (zellij/tmux) stop buffering before the resets arrive. Does NOT call
/// `disable_raw_mode`. Callers should drain queued writer-thread frames
/// first when possible; the panic hook can't (would deadlock).
pub(super) fn emit_terminal_teardown_sequences(mode: ScreenMode, inline_cursor_row: Option<u16>) {
    xai_grok_shell::util::with_locked_stderr(|stderr| {
        let _ = stderr.write_all(crate::notifications::progress::OSC_CLEAR.as_bytes());
        let _ = stderr.flush();
    });
    xai_grok_shell::util::with_locked_stderr(|stderr| {
        let _ = execute!(stderr, crossterm::terminal::EndSynchronizedUpdate);
    });
    crate::theme::reset_cursor_color();
    disable_mouse_paste_raw();
    if MOUSE_CAPTURE_ENABLED.swap(false, Ordering::AcqRel) {
        #[cfg(windows)]
        xai_grok_shell::util::with_locked_stderr(|stderr| {
            let _ = execute!(stderr, event::DisableMouseCapture);
        });
    }
    xai_grok_shell::util::with_locked_stderr(|stderr| {
        let _ = execute!(stderr, event::DisableFocusChange);
    });
    pop_gboom_keyboard_flags();
    let legacy_pushed = crate::terminal::take_kitty_flags_pushed();
    let mut alt_pushed = KITTY_ALT_PUSHED.swap(false, Ordering::AcqRel);
    let mut main_pushed = KITTY_MAIN_PUSHED.swap(false, Ordering::AcqRel);
    if legacy_pushed && !alt_pushed && !main_pushed {
        if mode.is_fullscreen() {
            alt_pushed = true;
        } else {
            main_pushed = true;
        }
    }
    let restore_style = CURSOR_STYLE_FORCED.load(Ordering::Acquire);
    if mode.is_fullscreen() {
        if alt_pushed {
            xai_grok_shell::util::with_locked_stderr(|stderr| {
                let _ = execute!(stderr, event::PopKeyboardEnhancementFlags);
            });
        }
        xai_grok_shell::util::with_locked_stderr(|stderr| {
            if restore_style {
                let _ = execute!(stderr, SetCursorStyle::DefaultUserShape);
            }
            let _ = execute!(stderr, cursor::Show, LeaveAlternateScreen);
            if main_pushed {
                // Defensive: if a panic/signal interrupted an in-process screen
                // switch while Main still had a Kitty entry pushed, pop it now
                // that we are back on the main screen.
                let _ = execute!(stderr, event::PopKeyboardEnhancementFlags);
            }
        });
    } else {
        if main_pushed {
            xai_grok_shell::util::with_locked_stderr(|stderr| {
                let _ = execute!(stderr, event::PopKeyboardEnhancementFlags);
            });
        }
        let rows = crossterm::terminal::size().map(|(_, r)| r).unwrap_or(24);
        let last = rows.saturating_sub(1);
        let target = inline_cursor_row.unwrap_or(last).min(last);
        xai_grok_shell::util::with_locked_stderr(|stderr| {
            if restore_style {
                let _ = execute!(stderr, SetCursorStyle::DefaultUserShape);
            }
            let _ = execute!(stderr, cursor::MoveTo(0, target), cursor::Show);
            let _ = writeln!(stderr);
            let _ = stderr.flush();
        });
    }
    #[cfg(windows)]
    crate::app::win_native_selection::restore_stdin_mode();
}

/// Bound on teardown writes when the stderr lock may be wedged (the panic hook). An unbounded teardown would hang
/// forever, never restoring raw mode.
const TEARDOWN_GRACE: std::time::Duration = std::time::Duration::from_secs(2);

/// Teardown still runs if draining fails, so terminal state is restored before returning that error.
/// Draining first prevents a late frame after `LeaveAlternateScreen`; `fence` runs after teardown, still in raw mode, and
/// receives the reader join plus whether the writer join timed out (always false here: the fork's writer join is unbounded).
fn restore_terminal_with(
    mut terminal: PagerTerminal,
    writer_thread: WriterThread,
    reader_thread: ReaderThread,
    mode: ScreenMode,
    drain: impl FnOnce(PagerTerminal, WriterThread) -> io::Result<()>,
    teardown: impl FnOnce(ScreenMode, Option<u16>),
    fence: impl FnOnce(ReaderJoin, bool) -> TeardownFenceReport,
) -> io::Result<()> {
    // Joined first so the fence is the sole stdin reader; `input_rx` died with the event loop, so this takes one poll cycle
    let reader = reader_thread.join_within(READER_JOIN_GRACE);
    if mode.is_fullscreen() && !writer_thread.writer_sync().failed() {
        let _ = terminal.clear();
        {
            use std::io::Write;
            let _ = terminal.backend_mut().flush();
        }
    }
    // Capture the live viewport's bottom row before dropping the terminal
    // Teardown can then place the cursor directly below the (non-bottom-pinned) live region rather than at the screen bottom
    let inline_cursor_row = (!mode.is_fullscreen()).then(|| terminal.viewport_area().bottom());
    let drain_result = drain(terminal, writer_thread);
    teardown(mode, inline_cursor_row);
    // Release events the terminal emitted before applying the pop may still be in flight; left alone they reach the shell as keystrokes
    // Still in raw mode: the fence reads the raw fd, and `disable_raw_mode` must follow the last read
    // The fork's writer join is unbounded, so a returned join means the writer exited: never report it wedged.
    let report = fence(reader, false);
    let _ = terminal::disable_raw_mode();
    // Tell the signal handlers that the user's shell now owns the terminal
    // A SIGPIPE arriving on a late stderr write must not paint escape sequences into the user's prompt
    signal_handler::mark_restored();
    xai_crash_handler::disable_terminal_escape_restore();
    // Restore fd 2 to the real terminal so any post-TUI output (tracing flushes, Sentry flush, etc.) is visible
    xai_tty_utils::restore_native_stderr();
    report.record();
    drain_result
}

pub(super) fn restore_terminal(
    terminal: PagerTerminal,
    writer_thread: WriterThread,
    reader_thread: ReaderThread,
    _mode: ScreenMode,
) -> io::Result<()> {
    // Read here, before `emit_terminal_teardown_sequences` swaps the record to zero while popping
    let flags_pushed = crate::terminal::kitty_flags_pushed();
    restore_terminal_with(
        terminal,
        writer_thread,
        reader_thread,
        // Re-read at teardown time: an in-process mode switch would otherwise tear down the wrong screen.
        current_screen_mode(),
        drain_writer_thread_before_teardown,
        emit_terminal_teardown_sequences,
        move |reader, writer_timed_out| {
            TeardownFence {
                reader,
                writer_timed_out,
                flags_pushed,
            }
            .run()
        },
    )
}

/// Run a best-effort teardown `f` on a helper thread, waiting at most `grace` for it.
/// For paths where the stderr lock may be wedged (the panic hook): an unbounded teardown would hang forever, never restoring raw mode. On timeout the helper is detached; the process is exiting anyway. Runs `f` inline if no thread can spawn.
fn run_bounded_teardown(f: impl FnOnce() + Send + 'static, grace: std::time::Duration) {
    // Shared slot so the closure survives a failed spawn for the inline fallback.
    let slot = std::sync::Arc::new(parking_lot::Mutex::new(Some(f)));
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let worker_slot = std::sync::Arc::clone(&slot);
    let spawned = std::thread::Builder::new()
        .name("bounded-teardown".into())
        .spawn(move || {
            if let Some(f) = worker_slot.lock().take() {
                f();
            }
            let _ = done_tx.send(());
        });
    match spawned {
        Ok(_) => {
            let _ = done_rx.recv_timeout(grace);
        }
        Err(_) => {
            if let Some(f) = slot.lock().take() {
                f();
            }
        }
    }
}

/// Reads [`current_screen_mode`] at panic time; never capture a mode here, or an in-process mode switch tears down the wrong screen.
pub(super) fn set_panic_hook() {
    let hook = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        run_bounded_teardown(
            || emit_terminal_teardown_sequences(current_screen_mode(), None),
            TEARDOWN_GRACE,
        );
        let _ = terminal::disable_raw_mode();
        signal_handler::mark_restored();
        xai_crash_handler::disable_terminal_escape_restore();
        xai_tty_utils::restore_native_stderr();
        xai_tty_utils::global_process_scope().kill_all();
        crate::memory_trace::record_crash_sample();
        hook(info);
    }));
}

#[cfg(test)]
#[path = "terminal_restore_tests.rs"]
mod tests;
