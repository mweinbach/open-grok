use std::sync::atomic::AtomicBool;

use super::*;
use crate::app::teardown_fence::FenceDecision;

/// No tty I/O, and the pushed-flags global is never read (a parallel test sets it).
fn no_op_fence(reader: ReaderJoin, _writer_timed_out: bool) -> TeardownFenceReport {
    TeardownFenceReport {
        decision: FenceDecision::SkipNoFlags,
        fence: None,
        reader,
    }
}

/// The panic hook's teardown writes stay bounded so a wedged stderr lock cannot
/// keep the hook from restoring raw mode and reaching the delegated hook/abort.
#[test]
fn panic_teardown_is_bounded_when_the_stderr_lock_is_wedged() {
    fn takes_the_lock() {
        let _guard = xai_grok_shell::util::stderr_lock();
    }
    // Park a fake writer thread on the lock for the whole call.
    let _guard = xai_grok_shell::util::stderr_lock();
    let started = std::time::Instant::now();
    run_bounded_teardown(takes_the_lock, std::time::Duration::from_millis(100));
    assert!(
        started.elapsed() < std::time::Duration::from_secs(10),
        "bounded teardown must give up on a wedged stderr lock"
    );
}

fn test_terminal_and_writer_thread() -> (PagerTerminal, WriterThread) {
    use ratatui::backend::CrosstermBackend;
    use ratatui::{TerminalOptions, Viewport};
    // These tests never draw; the frame receiver can drop here.
    let (tx, _rx) = std::sync::mpsc::channel::<crate::render::draw::WriterPayload>();
    let sync = crate::render::draw::WriterSync::new();
    let backend =
        CrosstermBackend::new(crate::render::draw::TermWriter::new(tx, sync).expect("test writer"));
    let terminal = xai_ratatui_inline::Terminal::with_options(
        backend,
        TerminalOptions {
            viewport: Viewport::Fixed(ratatui::layout::Rect::new(0, 0, 80, 24)),
        },
    )
    .expect("test terminal");
    let (writer_tx, _writer_sync, _events, writer_thread) =
        crate::render::draw::spawn_writer_thread();
    drop(writer_tx);
    (terminal, writer_thread)
}

/// The fence runs after teardown: the pop must be on the wire before the DA1 query.
#[test]
fn restore_runs_teardown_even_when_writer_failed() {
    xai_grok_telemetry::unified_log::redirect_to_temp_for_tests();
    let (terminal, writer_thread) = test_terminal_and_writer_thread();
    let teardown_called = std::sync::Arc::new(AtomicBool::new(false));
    let observed = std::sync::Arc::clone(&teardown_called);
    let teardown_before_fence = std::sync::Arc::clone(&teardown_called);

    let result = restore_terminal_with(
        terminal,
        writer_thread,
        ReaderThread::detached(),
        ScreenMode::Inline,
        |terminal, writer_thread| {
            drop(terminal);
            drop(writer_thread);
            Err(io::Error::other("injected drain failure"))
        },
        move |_, _| observed.store(true, Ordering::Release),
        move |reader, writer_timed_out| {
            assert!(teardown_before_fence.load(Ordering::Acquire));
            assert_eq!((ReaderJoin::Absent, false), (reader, writer_timed_out));
            no_op_fence(reader, writer_timed_out)
        },
    );

    assert!(result.is_err());
    assert!(teardown_called.load(Ordering::Acquire));
}

/// Simulate a Kitty-capable terminal with independent per-screen keyboard
/// stacks `(main_depth, alt_depth)` and active screen buffer `on_alt`,
/// verifying every in-process `Minimal <-> Fullscreen` transition + exit
/// leaves both stacks at `(0, 0)` on the main screen (INV-UI-33).
#[test]
fn per_screen_kitty_stack_balanced_across_minimal_fullscreen_switches() {
    #[derive(Default)]
    struct KittySim {
        on_alt: bool,
        main_depth: i32,
        alt_depth: i32,
    }
    impl KittySim {
        fn feed(&mut self, bytes: &[u8]) {
            let s = String::from_utf8_lossy(bytes);
            let mut rest = s.as_ref();
            while let Some(pos) = rest.find("\x1b[") {
                rest = &rest[pos + 2..];
                if let Some(after) = rest.strip_prefix("?1049h") {
                    self.on_alt = true;
                    rest = after;
                } else if let Some(after) = rest.strip_prefix("?1049l") {
                    self.on_alt = false;
                    rest = after;
                } else if let Some(after) =
                    rest.strip_prefix("<1u").or_else(|| rest.strip_prefix("<u"))
                {
                    if self.on_alt {
                        self.alt_depth -= 1;
                    } else {
                        self.main_depth -= 1;
                    }
                    rest = after;
                } else if rest.starts_with('>') {
                    if let Some(u_idx) = rest.find('u') {
                        if self.on_alt {
                            self.alt_depth += 1;
                        } else {
                            self.main_depth += 1;
                        }
                        rest = &rest[u_idx + 1..];
                    }
                }
            }
        }
    }

    let flags = event::KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
        | event::KeyboardEnhancementFlags::REPORT_EVENT_TYPES;

    // Trace A: Minimal -> Fullscreen -> Exit
    {
        let mut sim = KittySim::default();
        let main_pushed = AtomicBool::new(true);
        let alt_pushed = AtomicBool::new(false);
        sim.main_depth = 1; // startup push on Main

        let mut buf = Vec::new();
        write_screen_switch_kitty_and_alt(&mut buf, false, true, flags, &main_pushed, &alt_pushed)
            .unwrap();
        sim.feed(&buf);
        assert!(sim.on_alt);
        assert_eq!((sim.main_depth, sim.alt_depth), (0, 1));
        assert!(!main_pushed.load(Ordering::Acquire));
        assert!(alt_pushed.load(Ordering::Acquire));

        // Exit from Fullscreen: pop Alt, then LeaveAlternateScreen.
        let mut exit_buf = Vec::new();
        if alt_pushed.swap(false, Ordering::AcqRel) {
            execute!(&mut exit_buf, event::PopKeyboardEnhancementFlags).unwrap();
        }
        execute!(&mut exit_buf, LeaveAlternateScreen).unwrap();
        sim.feed(&exit_buf);
        assert!(!sim.on_alt);
        assert_eq!((sim.main_depth, sim.alt_depth), (0, 0));
    }

    // Trace B: Fullscreen -> Minimal -> Fullscreen -> Minimal -> Exit
    {
        let mut sim = KittySim {
            on_alt: true,
            main_depth: 0,
            alt_depth: 1,
        };
        let main_pushed = AtomicBool::new(false);
        let alt_pushed = AtomicBool::new(true);

        for (from_fs, to_fs) in [(true, false), (false, true), (true, false)] {
            let mut buf = Vec::new();
            write_screen_switch_kitty_and_alt(
                &mut buf,
                from_fs,
                to_fs,
                flags,
                &main_pushed,
                &alt_pushed,
            )
            .unwrap();
            sim.feed(&buf);
            assert_eq!(sim.on_alt, to_fs);
            assert_eq!(
                (sim.main_depth, sim.alt_depth),
                if to_fs { (0, 1) } else { (1, 0) }
            );
        }

        let mut exit_buf = Vec::new();
        if main_pushed.swap(false, Ordering::AcqRel) {
            execute!(&mut exit_buf, event::PopKeyboardEnhancementFlags).unwrap();
        }
        sim.feed(&exit_buf);
        assert!(!sim.on_alt);
        assert_eq!((sim.main_depth, sim.alt_depth), (0, 0));
    }
}

#[test]
fn suspend_and_resume_modes_disable_and_restore_every_tui_mode() {
    let flags = event::KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
        | event::KeyboardEnhancementFlags::REPORT_EVENT_TYPES;
    let snap = TerminalSuspendSnapshot {
        screen_mode: ScreenMode::Fullscreen,
        mouse_captured: true,
        kitty_flags: flags,
        kitty_was_pushed: true,
        gboom_pushed: true,
        cursor_style_forced: true,
    };

    let mut suspend_bytes = Vec::new();
    write_suspend_modes(&mut suspend_bytes, &snap).unwrap();
    let suspend_str = String::from_utf8_lossy(&suspend_bytes);

    // Every active TUI mode must be disabled on suspend.
    assert!(suspend_str.contains("\x1b[?2026l"), "end sync update");
    assert!(suspend_str.contains("\x1b[?1000l"), "disable mouse 1000");
    assert!(
        suspend_str.contains("\x1b[?2004l"),
        "disable bracketed paste"
    );
    assert!(
        suspend_str.contains("\x1b[?1004l"),
        "disable focus reporting"
    );
    assert!(suspend_str.contains("\x1b[?25h"), "show cursor");
    assert!(suspend_str.contains("\x1b[?1049l"), "leave alt screen");
    assert_eq!(
        suspend_str.matches("\x1b[<1u").count() + suspend_str.matches("\x1b[<u").count(),
        2,
        "must pop both gboom and base kitty stacks: {suspend_str:?}"
    );
    let kitty_pop_pos = suspend_str.find("\x1b[<").expect("kitty pop present");
    let leave_alt_pos = suspend_str.find("\x1b[?1049l").expect("leave alt present");
    assert!(
        kitty_pop_pos < leave_alt_pos,
        "kitty pop must happen BEFORE LeaveAlternateScreen"
    );

    let mut resume_bytes = Vec::new();
    write_resume_modes(&mut resume_bytes, &snap).unwrap();
    let resume_str = String::from_utf8_lossy(&resume_bytes);

    // Every saved TUI mode must be re-enabled on resume.
    assert!(resume_str.contains("\x1b[?1049h"), "enter alt screen");
    assert!(resume_str.contains("\x1b[?1000h"), "enable mouse");
    assert!(resume_str.contains("\x1b[?1004h"), "enable focus reporting");
    assert!(resume_str.contains("\x1b[?2004h"), "enable bracketed paste");
    assert!(resume_str.contains("\x1b[?25l"), "hide cursor");
    assert_eq!(
        resume_str.matches("\x1b[>").count(),
        2,
        "must re-push both base and gboom kitty stacks: {resume_str:?}"
    );
    let enter_alt_pos = resume_str.find("\x1b[?1049h").expect("enter alt present");
    let kitty_push_pos = resume_str.find("\x1b[>").expect("kitty push present");
    assert!(
        enter_alt_pos < kitty_push_pos,
        "EnterAlternateScreen must happen BEFORE kitty push"
    );
}

#[test]
fn set_current_screen_mode_keeps_panic_hook_and_signal_handler_in_sync() {
    let prior = current_screen_mode();
    crate::app::set_current_screen_mode(ScreenMode::Fullscreen);
    assert_eq!(current_screen_mode(), ScreenMode::Fullscreen);
    assert!(current_screen_mode().is_fullscreen());
    crate::app::set_current_screen_mode(ScreenMode::Minimal);
    assert_eq!(current_screen_mode(), ScreenMode::Minimal);
    assert!(!current_screen_mode().is_fullscreen());
    crate::app::set_current_screen_mode(prior);
}
