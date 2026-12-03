use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};

use xai_grok_status_line::StatusLineContext;

use crate::views::status_line::{MAX_STATUS_LINE_LINES, RowSize};

use super::{RunId, RunOutcome, StatusLineRun, metrics};

pub(crate) const COMMAND_TIMEOUT: Duration = Duration::from_secs(10);

const MAX_COMMAND_OUTPUT_BYTES: u64 = 64 * 1024;

impl StatusLineRun {
    pub(crate) async fn execute(self) -> (RunId, RunOutcome) {
        let outcome =
            run_status_command(&self.command, &self.ctx, self.term_size, COMMAND_TIMEOUT).await;
        (self.id, outcome)
    }
}

async fn run_status_command(
    command: &str,
    ctx: &StatusLineContext,
    term_size: RowSize,
    timeout: Duration,
) -> RunOutcome {
    let started = Instant::now();
    let result = run_command(command, ctx, term_size, timeout).await;
    let elapsed_ms = started.elapsed().as_millis() as u64;
    match result {
        Ok(line) => {
            metrics::global().record_ok(elapsed_ms);
            RunOutcome::Output(line)
        }
        Err(error) => {
            if matches!(error, RunError::TimedOut) {
                metrics::global().record_timed_out(elapsed_ms);
            } else {
                metrics::global().record_failed(elapsed_ms);
            }
            RunOutcome::Failed {
                text: format!("[status line: {error}]"),
                error: error.to_string(),
            }
        }
    }
}

#[derive(Debug)]
enum RunError {
    Spawn(std::io::Error),
    Wait(std::io::Error),
    Json(serde_json::Error),
    TimedOut,
    Exit(Option<i32>),
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::Spawn(e) => write!(f, "could not start the script: {e}"),
            RunError::Wait(e) => write!(f, "could not wait for the script: {e}"),
            RunError::Json(e) => write!(f, "could not encode Open Grok's payload: {e}"),
            RunError::TimedOut => f.write_str("timed out"),
            RunError::Exit(Some(code)) => write!(f, "exit {code}"),
            RunError::Exit(None) => f.write_str("killed by signal"),
        }
    }
}

struct GroupGuard(Option<std::sync::Arc<xai_tty_utils::ProcessGroup>>);

impl GroupGuard {
    fn holds_survivors(&self) -> bool {
        self.0
            .as_ref()
            .is_none_or(|group| group.has_live_members() != Some(false))
    }

    fn kill_survivors(&self) {
        if let Some(group) = &self.0 {
            let _ = group.kill();
        }
    }

    fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for GroupGuard {
    fn drop(&mut self) {
        if let Some(group) = &self.0 {
            let _ = group.kill();
        }
    }
}

async fn pump(
    child: &mut tokio::process::Child,
    json: &str,
    guard: &GroupGuard,
) -> Result<(Option<std::process::ExitStatus>, Vec<u8>), RunError> {
    let mut stdin = child.stdin.take();
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    let mut buf = Vec::new();

    let status = {
        let write_in = async {
            let Some(mut stdin) = stdin.take() else {
                return Ok(());
            };
            let written = stdin.write_all(json.as_bytes()).await;
            drop(stdin);
            match written {
                Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => Err(e),
                _ => Ok(()),
            }
        };
        let read_out = async {
            match stdout.as_mut() {
                Some(out) => {
                    out.take(MAX_COMMAND_OUTPUT_BYTES + 1)
                        .read_to_end(&mut buf)
                        .await
                }
                None => Ok(0),
            }
        };
        let drain_err = async {
            let Some(mut stderr) = stderr.take() else {
                return;
            };
            let mut errors = Vec::new();
            let _ = (&mut stderr)
                .take(MAX_COMMAND_OUTPUT_BYTES)
                .read_to_end(&mut errors)
                .await;
            if !errors.is_empty() {
                tracing::debug!(
                    stderr = %String::from_utf8_lossy(&errors).trim_end(),
                    "status_line: the script wrote to stderr"
                );
            }
            let _ = tokio::io::copy(&mut stderr, &mut tokio::io::sink()).await;
        };

        tokio::pin!(read_out, drain_err, write_in);
        let mut writing = true;
        let mut draining = true;
        let mut reading = true;
        let mut exit_status: Option<std::process::ExitStatus> = None;
        loop {
            tokio::select! {
                biased;
                written = &mut write_in, if writing => {
                    writing = false;
                    if let Err(error) = written {
                        tracing::debug!(%error, "status_line: sending the payload failed");
                    }
                }
                () = &mut drain_err, if draining => draining = false,
                read = &mut read_out, if reading => {
                    reading = false;
                    match read {
                        Ok(read) if read as u64 > MAX_COMMAND_OUTPUT_BYTES => break None,
                        Ok(_) => {}
                        Err(error) => {
                            tracing::debug!(%error, "status_line: reading the script's output failed");
                        }
                    }
                    if exit_status.is_some() {
                        break exit_status;
                    }
                }
                waited = child.wait(), if exit_status.is_none() => {
                    let status = waited.map_err(RunError::Wait)?;
                    exit_status = Some(status);
                    if !reading {
                        break exit_status;
                    }
                    // The direct child exited before stdout reached EOF. If
                    // background grandchildren hold stdout open, kill the
                    // process group now so their inherited pipe closes while
                    // all buffered stdout bytes still drain cleanly to EOF.
                    if guard.holds_survivors() {
                        guard.kill_survivors();
                    }
                }
            }
        }
    };

    if buf.len() as u64 > MAX_COMMAND_OUTPUT_BYTES {
        buf.truncate(MAX_COMMAND_OUTPUT_BYTES as usize);
        return Ok((None, buf));
    }
    Ok((status, buf))
}

#[cfg(unix)]
fn posix_shell_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Expand a leading `~/` into a literal direct-exec path and a shell-safe
/// command string whose `$HOME` prefix is safely quoted against spaces and
/// shell metacharacters.
fn expand_tilde_for_exec(command: &str, home: Option<&std::path::Path>) -> (String, String) {
    let Some(rest) = command.strip_prefix("~/") else {
        return (command.to_string(), command.to_string());
    };
    let Some(home) = home else {
        return (command.to_string(), command.to_string());
    };
    let home_str = home.to_string_lossy();
    let trimmed = if home_str == "/" {
        "/"
    } else {
        home_str.trim_end_matches(['/', '\\'])
    };
    let sep = if trimmed.ends_with('/') { "" } else { "/" };
    let direct = format!("{trimmed}{sep}{rest}");
    #[cfg(unix)]
    let shell = format!("{}{sep}{rest}", posix_shell_quote(trimmed));
    #[cfg(not(unix))]
    let shell = {
        if trimmed.contains(char::is_whitespace) {
            let escaped = trimmed.replace('"', "\\\"");
            format!("\"{escaped}\"{sep}{rest}")
        } else {
            direct.clone()
        }
    };
    (direct, shell)
}

fn is_shell_script(error: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        error.raw_os_error() == Some(libc::ENOEXEC)
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}

async fn run_command(
    command: &str,
    ctx: &StatusLineContext,
    RowSize { cols, lines }: RowSize,
    timeout: Duration,
) -> Result<String, RunError> {
    use std::process::Stdio;

    use tokio::process::Command;

    let mut json = serde_json::to_string(ctx).map_err(RunError::Json)?;
    json.push('\n');

    let home = xai_dirs::home_dir();
    let (direct_path, shell_command) = expand_tilde_for_exec(command, home.as_deref());

    let repo_root = ctx.workspace.repo_root.clone().unwrap_or_default();
    let mut local_cwd = None;
    for dir in [ctx.cwd.as_str(), repo_root.as_str()] {
        if !dir.is_empty()
            && tokio::fs::metadata(dir)
                .await
                .is_ok_and(|meta| meta.is_dir())
        {
            local_cwd = Some(dir.to_string());
            break;
        }
    }

    let configure = |cmd: &mut Command| {
        cmd.env_remove("BASH_ENV")
            .env_remove("ENV")
            .envs(xai_tty_utils::pager_env())
            .env("GIT_OPTIONAL_LOCKS", "0")
            .env("COLUMNS", cols.to_string())
            .env("LINES", lines.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(cwd) = local_cwd.as_deref() {
            cmd.current_dir(cwd);
        }
        xai_tty_utils::detach_command(cmd);
        xai_grok_sandbox::child_net::restrict_child_network(cmd);
    };

    let mut direct = Command::new(&direct_path);
    configure(&mut direct);
    #[allow(clippy::disallowed_methods)] // enrolled in the session scope below
    let mut child = match direct.spawn() {
        Ok(child) => child,
        Err(error) if error.kind() != std::io::ErrorKind::NotFound && !is_shell_script(&error) => {
            return Err(RunError::Spawn(error));
        }
        Err(_) => {
            #[cfg(unix)]
            let mut shell = {
                let mut c = Command::new("sh");
                c.args(["-c", shell_command.as_str()]);
                c
            };
            #[cfg(not(unix))]
            let mut shell = {
                let inv = xai_grok_config::shell::shell_command_argv(&shell_command);
                let mut c = Command::new(&inv.program);
                c.args(&inv.args).envs(inv.env);
                c
            };
            configure(&mut shell);
            shell.spawn().map_err(RunError::Spawn)?
        }
    };
    let group = match xai_tty_utils::global_process_scope().enroll(&child) {
        Ok(group) => Some(group),
        Err(error) => {
            tracing::warn!(%error, "status_line: run left unenrolled, descendants may leak");
            None
        }
    };

    let guard = GroupGuard(group);
    let (status, out) = match tokio::time::timeout(timeout, pump(&mut child, &json, &guard)).await {
        Ok(pumped) => pumped?,
        Err(_) => return Err(RunError::TimedOut),
    };
    if status.is_some() && !guard.holds_survivors() {
        guard.disarm();
    }
    if let Some(status) = status
        && !status.success()
        && out.is_empty()
    {
        return Err(RunError::Exit(status.code()));
    }

    let text = String::from_utf8_lossy(&out);
    let kept: Vec<&str> = text
        .trim_end_matches('\n')
        .split('\n')
        .take(MAX_STATUS_LINE_LINES as usize)
        .collect();
    Ok(kept.join("\n"))
}

#[cfg(all(test, unix))]
#[path = "command_tests.rs"]
mod tests;
