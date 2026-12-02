//! Microphone capture on Linux via a subprocess recorder.
//!
//! The release CLI ships as a fully-static `*-unknown-linux-musl` binary, so it
//! cannot link `cpal` -> `alsa-sys` (a `NEEDED libasound.so.2`) without losing
//! the static guarantee enforced by the release build. Statically linking ALSA
//! is no help either: it reaches the user's real device (PulseAudio/PipeWire)
//! through plugins it loads via `dlopen`, which a static musl binary can't do.
//!
//! Instead, capture mic audio by spawning the system recorder (`pw-record`,
//! `parec`, or `arecord`) and reading raw PCM16 mono from its stdout — no native
//! audio library is linked into the binary at all. The recorders are asked for
//! signed 16-bit little-endian mono at the STT sample rate, which is exactly the
//! format the pipeline forwards, so there is no downmix/resample step.
//!
//! This module exposes the same interface as the `cpal` backend
//! (`spawn_pcm_capture`, `capture_pcm_for_duration`, `CaptureHandle`) so the
//! pipeline and probe are backend-agnostic.

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use tokio::sync::mpsc as async_mpsc;

use super::pipe::{self, READ_CHUNK};
use crate::error::VoiceError;

/// How long to wait after spawning before deciding the recorder started cleanly.
/// A missing device or a stopped audio server makes the recorder exit within a
/// few ms; this surfaces that as an error instead of a session that "listens"
/// but never produces audio (mirrors the `cpal` backend's open handshake).
const START_GRACE: Duration = Duration::from_millis(300);

const START_POLL: Duration = Duration::from_millis(15);

const PW_HELP_TIMEOUT: Duration = Duration::from_secs(2);

/// A system audio recorder that can stream raw PCM16 mono to stdout.
#[derive(Clone, Copy, Debug)]
enum Recorder {
    /// PipeWire's `pw-record`.
    PwRecord,
    /// PulseAudio's `parec`.
    Parec,
    /// ALSA's `arecord` (alsa-utils).
    Arecord,
}

impl Recorder {
    fn program(self) -> &'static str {
        match self {
            Recorder::PwRecord => "pw-record",
            Recorder::Parec => "parec",
            Recorder::Arecord => "arecord",
        }
    }

    /// Args that emit signed 16-bit little-endian mono PCM at `rate` Hz to
    /// stdout. (`pw-record`/`pw-cat` and `arecord` take an explicit `-` stdout
    /// target; `parec` writes raw to stdout by default.)
    fn args(self, rate: u32) -> Vec<String> {
        let rate = rate.to_string();
        match self {
            Recorder::PwRecord => vec![
                // `--raw` is load-bearing: without it `pw-record` treats
                // `--format`/`--rate`/`--channels` as a libsndfile container
                // subformat and wraps stdout in a container — WAV on
                // PipeWire < 1.6 (unwritable to a pipe: "this file format
                // does not support pipe writing", exit 1 — e.g. Ubuntu 24.04
                // / Debian 12 ship 1.0/1.2), AU with a header on ≥ 1.6. Raw
                // mode fwrites pure PCM16 frames, which is what the reader
                // expects from every backend.
                "--raw".into(),
                "--rate".into(),
                rate,
                "--channels".into(),
                "1".into(),
                "--format".into(),
                "s16".into(),
                "-".into(),
            ],
            Recorder::Parec => vec![
                "--raw".into(),
                "--format=s16le".into(),
                format!("--rate={rate}"),
                "--channels=1".into(),
            ],
            Recorder::Arecord => vec![
                "-q".into(),
                "-t".into(),
                "raw".into(),
                "-f".into(),
                "S16_LE".into(),
                "-c".into(),
                "1".into(),
                "-r".into(),
                rate,
                "-".into(),
            ],
        }
    }
}

/// Available recorders on `PATH`, preferring PipeWire > PulseAudio > ALSA so we
/// go through the user's configured audio server (and its default input device)
/// rather than grabbing a raw ALSA `hw:` device.
fn candidate_recorders(
    available: impl Fn(&str) -> bool,
    pw_record_supports_raw: impl Fn() -> bool,
) -> Vec<Recorder> {
    let pw_available = available("pw-record");
    let pw_leads = pw_available && pw_record_supports_raw();

    let mut recorders = Vec::with_capacity(3);
    if pw_leads {
        recorders.push(Recorder::PwRecord);
    }

    if available("parec") {
        recorders.push(Recorder::Parec);
    }
    if available("arecord") {
        recorders.push(Recorder::Arecord);
    }
    if pw_available && !pw_leads {
        recorders.push(Recorder::PwRecord);
    }
    recorders
}

/// Whether `name` resolves to an executable regular file on any `PATH` entry
/// (so a stray non-executable file can't shadow a working recorder).
fn binary_on_path(name: &str) -> bool {
    use std::os::unix::fs::PermissionsExt;
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| {
        dir.join(name)
            .metadata()
            .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    })
}

fn pw_record_supports_raw() -> bool {
    let mut cmd = Command::new("pw-record");
    cmd.arg("--help")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    xai_tty_utils::detach_std_command(&mut cmd);
    #[allow(clippy::disallowed_methods)]
    let Ok(mut child) = cmd.spawn() else {
        return false;
    };

    let deadline = Instant::now() + PW_HELP_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
            Ok(None) => thread::sleep(START_POLL),
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }

    let mut help = Vec::new();
    if let Some(mut out) = child.stdout.take() {
        let _ = out.read_to_end(&mut help);
    }
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_end(&mut help);
    }
    String::from_utf8_lossy(&help).contains("--raw")
}

/// The detected recorders, or a `VoiceError` naming the packages to install.
fn require_recorders(
    available: impl Fn(&str) -> bool,
    pw_record_supports_raw: impl Fn() -> bool,
) -> Result<Vec<Recorder>, VoiceError> {
    let recorders = candidate_recorders(&available, &pw_record_supports_raw);
    if recorders.is_empty() {
        return Err(VoiceError::Config(
            "no microphone recorder found on PATH: install pipewire (pw-record), \
             pulseaudio-utils (parec), or alsa-utils (arecord)"
                .into(),
        ));
    }
    Ok(recorders)
}

fn spawn_working_recorder(
    sample_rate: u32,
) -> Result<(Recorder, Child, Arc<xai_tty_utils::ProcessGroup>), VoiceError> {
    let sample_rate = crate::config::clamp_sample_rate(sample_rate);
    let recorders = require_recorders(binary_on_path, pw_record_supports_raw)?;
    let (recorder, (child, group)) = first_success(&recorders, |recorder| {
        try_spawn(recorder, sample_rate).inspect_err(|failure| {
            tracing::debug!(recorder = recorder.program(), %failure, "recorder failed to start");
        })
    })
    .map_err(|failures| {
        VoiceError::Config(format!("could not start a microphone recorder: {failures}"))
    })?;
    Ok((recorder, child, group))
}

fn first_success<Output>(
    candidates: &[Recorder],
    mut try_one: impl FnMut(Recorder) -> Result<Output, String>,
) -> Result<(Recorder, Output), String> {
    let mut failures = Vec::new();
    for &recorder in candidates {
        match try_one(recorder) {
            Ok(value) => return Ok((recorder, value)),
            Err(failure) => failures.push(failure),
        }
    }
    Err(failures.join("; "))
}

/// Spawn the chosen recorder with stdout/stderr piped, enroll it in the global
/// process scope + Linux `PR_SET_PDEATHSIG(SIGTERM)`, and confirm it didn't
/// exit immediately (no device, audio server down). On success the child is
/// running with `stdout` available for reading.
///
/// Must be called on a thread that stays alive for the duration of the
/// recording (e.g. the PCM reader thread or the synchronous duration-capture
/// caller), because Linux `PR_SET_PDEATHSIG` triggers when the spawning thread
/// exits.
fn try_spawn(
    recorder: Recorder,
    sample_rate: u32,
) -> Result<(Child, Arc<xai_tty_utils::ProcessGroup>), String> {
    let mut cmd = Command::new(recorder.program());
    cmd.args(recorder.args(sample_rate))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // setsid detach via the sanctioned helper (workspace subprocess rule): the
    // recorder writes to a pipe and must not share the pager's controlling TTY.
    xai_tty_utils::detach_std_command(&mut cmd);
    // Arm PR_SET_PDEATHSIG(SIGTERM) so an abrupt parent crash/abort cannot
    // orphan a live mic-holding recorder on Linux.
    xai_tty_utils::kill_on_parent_death_std(&mut cmd);
    let mut child = cmd
        .spawn()
        .map_err(|error| format!("failed to start {}: {error}", recorder.program()))?;
    let group = match xai_tty_utils::global_process_scope().enroll_std(&child) {
        Ok(group) => group,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("failed to enroll {}: {error}", recorder.program()));
        }
    };

    match wait_through_grace(&mut child) {
        Ok(StartOutcome::ExitedEarly(status)) => {
            let stderr = child
                .stderr
                .take()
                .map(|err| pipe::read_capped_stderr(err, pipe::MAX_STDERR_BYTES).0)
                .unwrap_or_default();
            drop(group);
            let stderr = stderr.trim();
            Err(format!(
                "{} exited immediately ({status}){}",
                recorder.program(),
                if stderr.is_empty() {
                    String::new()
                } else {
                    format!(": {stderr}")
                },
            ))
        }
        Ok(StartOutcome::StillRunning) => Ok((child, group)),
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            drop(group);
            Err(format!("failed to poll {}: {e}", recorder.program()))
        }
    }
}

enum StartOutcome {
    ExitedEarly(std::process::ExitStatus),
    StillRunning,
}

fn wait_through_grace(child: &mut Child) -> std::io::Result<StartOutcome> {
    let deadline = Instant::now() + START_GRACE;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(StartOutcome::ExitedEarly(status));
        }
        if Instant::now() >= deadline {
            return Ok(StartOutcome::StillRunning);
        }
        thread::sleep(START_POLL);
    }
}

/// Stop handle for the recorder subprocess (owns the child + reader thread).
pub use super::pipe::ChildCaptureHandle as CaptureHandle;

/// Spawn subprocess capture; PCM16 LE chunks are forwarded to `pcm_tx`.
pub fn spawn_pcm_capture(
    sample_rate: u32,
    pcm_tx: async_mpsc::Sender<Vec<u8>>,
) -> Result<CaptureHandle, VoiceError> {
    let sample_rate = crate::config::clamp_sample_rate(sample_rate);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_reader = Arc::clone(&stop);

    // Spawn the recorder ON the long-lived PCM reader thread so Linux
    // `PR_SET_PDEATHSIG(SIGTERM)` is bound to a thread that lives for the exact
    // lifetime of the capture session (not a transient tokio `spawn_blocking`
    // pool thread).
    type SpawnOutcome = Result<(Recorder, Child, Arc<xai_tty_utils::ProcessGroup>), VoiceError>;
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<SpawnOutcome>(1);
    let reader = thread::spawn(move || {
        let spawned = spawn_working_recorder(sample_rate);
        let (recorder, mut child, group) = match spawned {
            Ok(ok) => ok,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };
        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            drop(group);
            let _ = ready_tx.send(Err(VoiceError::Config(format!(
                "{} produced no stdout",
                recorder.program()
            ))));
            return;
        };
        pipe::drain_stderr(&mut child, recorder.program());
        let device = recorder.program();
        if let Err(std::sync::mpsc::SendError(Ok((_, mut child, group)))) =
            ready_tx.send(Ok((recorder, child, group)))
        {
            let _ = child.kill();
            let _ = child.wait();
            drop(group);
            return;
        }
        pipe::forward_pcm(stdout, pcm_tx, stop_reader, device);
    });

    let (recorder, child, group) = match ready_rx.recv() {
        Ok(Ok(res)) => res,
        Ok(Err(err)) => {
            let _ = reader.join();
            return Err(err);
        }
        Err(_) => {
            let _ = reader.join();
            return Err(VoiceError::Config(
                "voice capture spawner thread exited unexpectedly".into(),
            ));
        }
    };

    tracing::info!(
        recorder = recorder.program(),
        sample_rate,
        "voice capture stream (subprocess)"
    );

    Ok(CaptureHandle::new(child, Some(group), stop, reader))
}

/// Recorder that would be spawned, without recording ([`crate::probe::input_device_info`]).
pub fn input_device_info() -> Result<crate::probe::InputDeviceInfo, VoiceError> {
    let recorders = require_recorders(binary_on_path, pw_record_supports_raw)?;
    let recorder = *recorders
        .first()
        .ok_or_else(|| VoiceError::Config("no microphone recorder found on PATH".into()))?;
    Ok(crate::probe::InputDeviceInfo {
        name: recorder.program().to_string(),
        detail: "system recorder; uses the audio server's default input".to_string(),
    })
}

/// Record mono PCM16 LE for a fixed duration (probe / diagnostics).
pub fn capture_pcm_for_duration(
    sample_rate: u32,
    seconds: u32,
) -> Result<(Vec<u8>, u32), VoiceError> {
    let (recorder, mut child, group) = spawn_working_recorder(sample_rate)?;
    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        drop(group);
        return Err(VoiceError::Config(format!(
            "{} produced no stdout",
            recorder.program()
        )));
    };
    pipe::drain_stderr(&mut child, recorder.program());

    let duration = Duration::from_secs(seconds.max(1) as u64);
    let deadline = Instant::now() + duration;

    // Watchdog: kill the recorder at the deadline so a `read` that is blocked
    // waiting for PCM (recorder alive but idle / stalled pipe) gets EOF instead
    // of running past the requested duration. Killing at the deadline also ends
    // a healthy capture, so the read loop below needs no between-read deadline
    // check beyond its backstop.
    // Deliberately not joined: if the recorder dies early we return without
    // waiting out the full duration, and the watchdog's late `kill` on an
    // already-reaped `Child` is a harmless `InvalidInput` (std tracks the reap,
    // so no PID-reuse hazard).
    let child = Arc::new(Mutex::new(child));
    let watchdog_child = Arc::clone(&child);
    thread::spawn(move || {
        thread::sleep(duration);
        let mut child = watchdog_child.lock().expect("watchdog lock poisoned");
        let _ = child.kill();
    });

    let mut pcm = Vec::new();
    let mut chunks = 0u32;
    let mut buf = vec![0u8; READ_CHUNK];
    // Small slack past the deadline: the kill's EOF (`Ok(0)`) is the intended
    // exit; the time check is a backstop against a pathological pipe.
    while Instant::now() < deadline + Duration::from_secs(1) {
        match stdout.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                chunks += 1;
                pcm.extend_from_slice(&buf[..n]);
            }
            Err(_) => break,
        }
    }

    {
        let mut child = child.lock().expect("child lock poisoned");
        let _ = child.kill();
        let _ = child.wait();
    }
    drop(group);
    Ok((pcm, chunks))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arecord_args_are_raw_s16_mono() {
        let args = Recorder::Arecord.args(16_000);
        assert!(args.contains(&"S16_LE".to_string()));
        assert!(args.contains(&"raw".to_string()));
        // mono
        let c = args.iter().position(|a| a == "-c").unwrap();
        assert_eq!(args[c + 1], "1");
        // rate
        let r = args.iter().position(|a| a == "-r").unwrap();
        assert_eq!(args[r + 1], "16000");
        // stdout target
        assert_eq!(args.last().unwrap(), "-");
    }

    #[test]
    fn parec_and_pw_args_carry_rate_format_and_mono() {
        let parec = Recorder::Parec.args(24_000);
        assert!(parec.contains(&"--raw".to_string()));
        assert!(parec.contains(&"--format=s16le".to_string()));
        assert!(parec.contains(&"--rate=24000".to_string()));
        assert!(parec.contains(&"--channels=1".to_string()));

        let pw = Recorder::PwRecord.args(48_000);
        // Raw mode is required: without it pw-record wraps stdout in a
        // libsndfile container (WAV on PipeWire < 1.6, which cannot be
        // written to a pipe at all; AU with a header on >= 1.6).
        assert!(pw.contains(&"--raw".to_string()));
        let r = pw.iter().position(|a| a == "--rate").unwrap();
        assert_eq!(pw[r + 1], "48000");
        let f = pw.iter().position(|a| a == "--format").unwrap();
        assert_eq!(pw[f + 1], "s16");
        let c = pw.iter().position(|a| a == "--channels").unwrap();
        assert_eq!(pw[c + 1], "1");
        assert_eq!(pw.last().unwrap(), "-"); // stdout target
    }

    fn config_message(err: VoiceError) -> String {
        match err {
            VoiceError::Config(message) => message,
            other => panic!("expected VoiceError::Config, got {other:?}"),
        }
    }
    #[test]
    fn recorder_preference_is_pipewire_then_pulse_then_alsa() {
        // All present: PipeWire wins (routes through the user's audio server).
        let all = candidate_recorders(|_| true, || true);
        assert!(matches!(
            all.as_slice(),
            [Recorder::PwRecord, Recorder::Parec, Recorder::Arecord]
        ));

        let no_pw = candidate_recorders(|program| program != "pw-record", || true);
        assert!(matches!(
            no_pw.as_slice(),
            [Recorder::Parec, Recorder::Arecord]
        ));

        let alsa_only = candidate_recorders(|program| program == "arecord", || true);
        assert!(matches!(alsa_only.as_slice(), [Recorder::Arecord]));
    }

    #[test]
    fn old_pipewire_is_demoted_below_pulse_and_alsa() {
        let all_present_no_raw = candidate_recorders(|_| true, || false);
        assert!(matches!(
            all_present_no_raw.as_slice(),
            [Recorder::Parec, Recorder::Arecord, Recorder::PwRecord]
        ));
    }

    #[test]
    fn sole_pipewire_stays_a_candidate_when_probe_says_no_raw() {
        let only_pw = require_recorders(|program| program == "pw-record", || false).unwrap();
        assert!(matches!(only_pw.as_slice(), [Recorder::PwRecord]));
    }

    #[test]
    fn no_recorder_on_path_is_an_error() {
        let err = require_recorders(|_| false, || true).unwrap_err();
        assert!(config_message(err).contains("no microphone recorder"));
    }

    #[test]
    fn first_success_returns_first_ok_and_skips_later_candidates() {
        let candidates = [Recorder::PwRecord, Recorder::Parec, Recorder::Arecord];
        let (recorder, value) = first_success(&candidates, |recorder| match recorder {
            Recorder::PwRecord => Err("pw-record exited immediately".to_string()),
            Recorder::Parec => Ok(7u32),
            Recorder::Arecord => panic!("arecord should not be reached after parec succeeds"),
        })
        .expect("parec succeeds");
        assert!(matches!(recorder, Recorder::Parec));
        assert_eq!(value, 7);
    }

    #[test]
    fn first_success_reports_every_failure_when_all_fail() {
        let candidates = [Recorder::PwRecord, Recorder::Parec];
        let err = first_success::<()>(&candidates, |recorder| {
            Err(format!("{} failed", recorder.program()))
        })
        .unwrap_err();
        assert!(err.contains("pw-record failed"));
        assert!(err.contains("parec failed"));
    }
}
