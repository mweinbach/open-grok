/// The signals the 130/143/129 exit-code map covers, claimed from construction for as long as this
/// lives: without a live stream a signal takes its default action and kills the process.
#[cfg(unix)]
pub struct SignalStreams {
    interrupt: Option<tokio::signal::unix::Signal>,
    terminate: Option<tokio::signal::unix::Signal>,
    hangup: Option<tokio::signal::unix::Signal>,
}

#[cfg(unix)]
impl SignalStreams {
    pub fn install() -> SignalStreams {
        use tokio::signal::unix::{SignalKind, signal};

        SignalStreams {
            interrupt: signal(SignalKind::interrupt())
                .inspect_err(|error| tracing::warn!(%error, "no SIGINT handler"))
                .ok(),
            terminate: signal(SignalKind::terminate())
                .inspect_err(|error| tracing::warn!(%error, "no SIGTERM handler"))
                .ok(),
            hangup: signal(SignalKind::hangup())
                .inspect_err(|error| tracing::warn!(%error, "no SIGHUP handler"))
                .ok(),
        }
    }

    pub async fn next_code(&mut self) -> i32 {
        next_signal_code(&mut self.interrupt, &mut self.terminate, &mut self.hangup).await
    }
}

#[cfg(windows)]
pub struct SignalStreams {
    ctrl_c: Option<tokio::signal::windows::CtrlC>,
}

#[cfg(windows)]
impl SignalStreams {
    pub fn install() -> SignalStreams {
        SignalStreams {
            ctrl_c: tokio::signal::windows::ctrl_c()
                .inspect_err(|error| tracing::warn!(%error, "no Ctrl-C handler"))
                .ok(),
        }
    }

    pub async fn next_code(&mut self) -> i32 {
        match self.ctrl_c.as_mut() {
            Some(ctrl_c) => {
                ctrl_c.recv().await;
            }
            None => std::future::pending::<()>().await,
        }
        130
    }
}

/// Wait for the next SIGINT/SIGTERM/SIGHUP and map it to its exit code.
#[cfg(unix)]
pub(crate) async fn next_signal_code(
    sigint: &mut Option<tokio::signal::unix::Signal>,
    sigterm: &mut Option<tokio::signal::unix::Signal>,
    sighup: &mut Option<tokio::signal::unix::Signal>,
) -> i32 {
    tokio::select! {
        _ = recv_optional_unix_signal(sigint) => 130,
        _ = recv_optional_unix_signal(sigterm) => 143,
        _ = recv_optional_unix_signal(sighup) => 129,
    }
}

/// Await one recv on an optional unix signal stream, or pend forever if absent.
#[cfg(unix)]
async fn recv_optional_unix_signal(sig: &mut Option<tokio::signal::unix::Signal>) {
    if let Some(s) = sig.as_mut() {
        let _ = s.recv().await;
    } else {
        std::future::pending::<()>().await;
    }
}

/// Suspend the current process via the default `SIGTSTP` disposition, then
/// restore the previous `sigaction` handler once `SIGCONT` resumes execution.
///
/// Saving and restoring `old_act` via `sigaction(2)` keeps `tokio::signal` /
/// `signal-hook-registry`'s installed `SIGTSTP` handler intact across repeated
/// `SIGTSTP` / `SIGCONT` job-control cycles.
#[cfg(unix)]
pub(crate) fn stop_self_with_sigtstp() {
    use std::mem::MaybeUninit;

    // SAFETY: `sigaction`, `sigemptyset`, `sigprocmask`, and `raise` are
    // standard POSIX syscalls operating on stack-allocated POD structs.
    unsafe {
        let mut old_act = MaybeUninit::<libc::sigaction>::zeroed();
        let mut dfl_act: libc::sigaction = std::mem::zeroed();
        dfl_act.sa_sigaction = libc::SIG_DFL;
        libc::sigemptyset(&mut dfl_act.sa_mask);
        dfl_act.sa_flags = 0;

        let installed = libc::sigaction(libc::SIGTSTP, &dfl_act, old_act.as_mut_ptr()) == 0;

        // Ensure SIGTSTP is unblocked before raising so the stop takes effect
        // synchronously here (before returning to the caller's resume path).
        let mut unblock: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut unblock);
        libc::sigaddset(&mut unblock, libc::SIGTSTP);
        let mut prev_mask = MaybeUninit::<libc::sigset_t>::zeroed();
        let unblocked = libc::sigprocmask(libc::SIG_UNBLOCK, &unblock, prev_mask.as_mut_ptr()) == 0;

        libc::raise(libc::SIGTSTP);

        // Execution resumes here after the kernel delivers SIGCONT.
        if unblocked {
            libc::sigprocmask(libc::SIG_SETMASK, prev_mask.as_ptr(), std::ptr::null_mut());
        }
        if installed {
            libc::sigaction(libc::SIGTSTP, old_act.as_ptr(), std::ptr::null_mut());
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// Verify `stop_self_with_sigtstp` actually stops a child process with
    /// `WIFSTOPPED(SIGTSTP)`, keeps it stopped until `SIGCONT`, and preserves
    /// the prior custom signal disposition across resume so a second `SIGTSTP`
    /// still invokes the handler.
    #[test]
    fn stop_self_with_sigtstp_stops_resumes_and_restores_handler() {
        const CHILD_ENV: &str = "OPENGROK_TEST_SIGTSTP_HELPER_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            use std::io::Write;
            let mut signals =
                signal_hook::iterator::Signals::new([signal_hook::consts::SIGTSTP]).expect("sig");
            println!("READY");
            let _ = std::io::stdout().flush();
            // Handle two SIGTSTP cycles in a row to prove `old_act` is restored.
            for cycle in 1..=2 {
                let sig = signals.forever().next().expect("sigtstp");
                assert_eq!(sig, libc::SIGTSTP);
                stop_self_with_sigtstp();
                println!("RESUMED-{cycle}");
                let _ = std::io::stdout().flush();
            }
            return;
        }

        use std::io::{BufRead, BufReader};
        use std::os::unix::process::CommandExt;
        // Put the child in its own process group so it is NOT in an orphaned
        // process group (POSIX discards default-disposition SIGTSTP in
        // orphaned process groups, whereas an interactive shell places each
        // foreground job in its own process group).
        let mut child = std::process::Command::new(std::env::current_exe().expect("exe"))
            .arg("--exact")
            .arg("signal_streams::tests::stop_self_with_sigtstp_stops_resumes_and_restores_handler")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .process_group(0)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .expect("spawn child");
        let pid = child.id() as libc::pid_t;
        let mut reader = BufReader::new(child.stdout.take().expect("stdout"));
        let wait_for_marker = |reader: &mut BufReader<std::process::ChildStdout>, marker: &str| {
            let mut seen = Vec::new();
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line).expect("read child stdout");
                assert!(
                    n > 0,
                    "child stdout reached EOF before marker {marker:?}; saw: {seen:?}"
                );
                let trimmed = line.trim();
                if trimmed == marker {
                    return;
                }
                seen.push(trimmed.to_string());
            }
        };
        wait_for_marker(&mut reader, "READY");

        for cycle in 1..=2 {
            unsafe { libc::kill(pid, libc::SIGTSTP) };
            // Wait until the child actually stops (WUNTRACED).
            let mut status: libc::c_int = 0;
            let waited = unsafe { libc::waitpid(pid, &mut status, libc::WUNTRACED) };
            assert_eq!(waited, pid);
            assert!(
                libc::WIFSTOPPED(status) && libc::WSTOPSIG(status) == libc::SIGTSTP,
                "cycle {cycle}: expected child stopped by SIGTSTP, status={status:#x}"
            );
            // Resume with SIGCONT and confirm the child continues.
            unsafe { libc::kill(pid, libc::SIGCONT) };
            wait_for_marker(&mut reader, &format!("RESUMED-{cycle}"));
        }

        let exit = child.wait().expect("wait child");
        assert!(exit.success(), "child exited with {exit}");
    }
}
