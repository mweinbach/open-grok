use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::{stderr_lock, try_with_locked_stderr_for};

/// The holder is released before any assertion so a failure cannot leave the process-global lock held for the rest of
/// the test binary.
#[test]
fn gives_up_while_the_lock_is_held() {
    let (held_tx, held_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let _guard = stderr_lock();
        held_tx.send(()).expect("signal held");
        let _ = release_rx.recv();
    });
    held_rx.recv().expect("holder took the lock");

    let mut ran = false;
    let started = Instant::now();
    let while_held = try_with_locked_stderr_for(Duration::from_millis(50), |_| ran = true);
    let elapsed = started.elapsed();
    let _ = release_tx.send(());
    holder.join().expect("holder thread");

    assert_eq!(None, while_held);
    assert!(!ran, "callback ran without the lock");
    assert!(
        elapsed < Duration::from_secs(2),
        "gave up late: {elapsed:?}"
    );

    let after_release = try_with_locked_stderr_for(Duration::from_secs(5), |_| ran = true);
    assert_eq!(Some(()), after_release);
    assert!(ran, "callback did not run once the lock was free");
}

#[cfg(unix)]
#[test]
fn dup_raw_fd_rejects_invalid_fd_without_ub() {
    let err = super::dup_raw_fd(-1).expect_err("dup(-1) must return Err, never UB");
    assert_eq!(err.raw_os_error(), Some(libc::EBADF));
}

#[cfg(unix)]
#[test]
fn closed_stderr_fd_fails_cleanly_in_subprocess() {
    const CHILD_ENV: &str = "OPENGROK_TEST_CLOSED_STDERR_CHILD";
    if std::env::var_os(CHILD_ENV).is_some() {
        use std::io::Write;
        // Close fd 2 so both `dup_tui_stderr()` and the fallback `libc::dup(2)`
        // return -1 / EBADF.
        unsafe {
            libc::close(2);
        }
        let err = super::tui_stderr_file().expect_err("closed fd 2 must return Err");
        assert_eq!(err.raw_os_error(), Some(libc::EBADF));

        let mut called = false;
        let res = try_with_locked_stderr_for(Duration::from_millis(50), |_| {
            called = true;
        });
        assert_eq!(res, None, "try_with_locked_stderr_for must return None");
        assert!(!called);

        // `with_locked_stderr` falls back to `/dev/null` cleanly without UB.
        let written = super::with_locked_stderr(|f| f.write_all(b"discarded"));
        assert!(written.is_ok(), "null sink fallback should accept writes");
        return;
    }

    let status = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .arg("--exact")
        .arg("stderr::tests::closed_stderr_fd_fails_cleanly_in_subprocess")
        .arg("--nocapture")
        .env(CHILD_ENV, "1")
        .status()
        .expect("spawn child test");
    assert!(
        status.success(),
        "closed-stderr child failed with status {status}"
    );
}
