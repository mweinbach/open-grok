//! The attempt loop. Each attempt takes the slot, re-opens the target, tries the flock once, and
//! releases the slot before any sleep, so the slot is never held across a wait or past return.

use std::fs::{File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use crate::error::{LockError, Result};
use crate::locked_file::LockedFile;
use crate::options::{LockOptions, Wait};
use crate::slot::{SlotAttempt, SlotHandle, normalize_target_path};

/// Floor for `Wait::Poll`'s interval so a caller cannot spin.
const MIN_POLL_INTERVAL: Duration = Duration::from_millis(1);

struct HeldLock {
    token: u64,
    thread: ThreadId,
    normalized_path: PathBuf,
    #[cfg(unix)]
    inode: Option<(u64, u64)>,
}

fn held_locks() -> &'static Mutex<Vec<HeldLock>> {
    static HELD: OnceLock<Mutex<Vec<HeldLock>>> = OnceLock::new();
    HELD.get_or_init(|| Mutex::new(Vec::new()))
}

fn next_lock_token() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[cfg(unix)]
fn file_inode(file: &File) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    file.metadata().ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(unix)]
fn path_inode_if_present(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::symlink_metadata(path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| (m.dev(), m.ino()))
}

fn is_held_by_current_thread(path: &Path) -> bool {
    let tid = std::thread::current().id();
    let guard = held_locks()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let has_any_for_thread = guard.iter().any(|entry| entry.thread == tid);
    if !has_any_for_thread {
        return false;
    }
    let normalized = normalize_target_path(path);
    #[cfg(unix)]
    let target_inode = path_inode_if_present(path);
    guard.iter().any(|entry| {
        if entry.thread != tid {
            return false;
        }
        if entry.normalized_path == normalized {
            return true;
        }
        #[cfg(unix)]
        if let (Some(a), Some(b)) = (entry.inode, target_inode)
            && a == b
        {
            return true;
        }
        false
    })
}

fn register_held_lock(path: &Path, file: &File) -> u64 {
    let token = next_lock_token();
    let entry = HeldLock {
        token,
        thread: std::thread::current().id(),
        normalized_path: normalize_target_path(path),
        #[cfg(unix)]
        inode: file_inode(file),
    };
    #[cfg(not(unix))]
    let _ = file;
    let mut guard = held_locks()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.push(entry);
    token
}

pub(crate) fn unregister_held_lock(token: u64) {
    let mut guard = held_locks()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(pos) = guard.iter().position(|e| e.token == token) {
        guard.swap_remove(pos);
    }
}

/// Acquire an exclusive advisory lock on `path`, creating the file if missing and never
/// truncating it. Every attempt re-opens the path, so a lock file unlinked and recreated by an
/// older holder is picked up on the next attempt.
///
/// # Errors
/// `Contended` (`Wait::NoWait`: held by another process or already held on this thread),
/// `Reentrant` (`Wait::Poll`: already held by the current thread — fails immediately instead of
/// self-deadlocking), `Timeout` (`Wait::Poll`: still held when the budget ran out),
/// `AcquireInProgress` (another process is wedged inside its own open+flock of `path`; the path
/// was not touched), `Open` (the lock file could not be opened or is a symlink), `Lock`
/// (`flock` failed for a reason other than contention).
pub fn lock_file(path: &Path, options: &LockOptions) -> Result<LockedFile> {
    lock_file_with(path, options, &mut open_target)
}

#[cfg(unix)]
fn open_target(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::other("lock target is not a regular file"));
    }
    Ok(file)
}

#[cfg(not(unix))]
fn open_target(path: &Path) -> io::Result<File> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(io::Error::other("lock target must not be a symlink"));
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::other("lock target is not a regular file"));
    }
    Ok(file)
}

/// `open_fn` stands in for the real open so a test can park one attempt inside "open" and prove
/// that a second caller gets `AcquireInProgress` without touching the path.
pub(crate) fn lock_file_with(
    path: &Path,
    options: &LockOptions,
    open_fn: &mut dyn FnMut(&Path) -> io::Result<File>,
) -> Result<LockedFile> {
    if is_held_by_current_thread(path) {
        return match options.wait() {
            Wait::NoWait => Err(LockError::Contended {
                path: path.to_path_buf(),
            }),
            Wait::Poll { .. } => Err(LockError::Reentrant {
                path: path.to_path_buf(),
            }),
        };
    }

    let started = Instant::now();
    let poll = match options.wait() {
        Wait::NoWait => None,
        Wait::Poll { timeout, interval } => {
            Some((started + timeout, interval.max(MIN_POLL_INTERVAL)))
        }
    };
    let deadline = poll.map(|(deadline, _)| deadline);
    let slot = SlotHandle::resolve(options.slot(), path);
    let mut slowest_guarded = Duration::ZERO;
    let result = loop {
        let (file, outcome, guarded_elapsed) = {
            let guard = match slot.acquire(deadline) {
                Ok(SlotAttempt::Ready(guard)) => guard,
                #[cfg(unix)]
                Ok(SlotAttempt::DeadlineReached) => {
                    break Err(LockError::Timeout {
                        path: path.to_path_buf(),
                        waited: started.elapsed(),
                    });
                }
                Err(e) => break Err(e),
            };
            let attempt_started = Instant::now();
            let file = match open_fn(path) {
                Ok(file) => file,
                Err(source) => {
                    break Err(LockError::Open {
                        path: path.to_path_buf(),
                        source,
                    });
                }
            };
            let outcome = file.try_lock();
            (
                file,
                outcome,
                guard.is_some().then(|| attempt_started.elapsed()),
            )
        };
        if let Some(elapsed) = guarded_elapsed {
            slowest_guarded = slowest_guarded.max(elapsed);
        }
        match outcome {
            Ok(()) => {
                let token = register_held_lock(path, &file);
                break Ok(LockedFile::new(file, path.to_path_buf(), token));
            }
            Err(TryLockError::WouldBlock) => drop(file),
            Err(TryLockError::Error(source)) => {
                break Err(LockError::Lock {
                    path: path.to_path_buf(),
                    source,
                });
            }
        }
        let Some((deadline, interval)) = poll else {
            break Err(LockError::Contended {
                path: path.to_path_buf(),
            });
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break Err(LockError::Timeout {
                path: path.to_path_buf(),
                waited: started.elapsed(),
            });
        }
        std::thread::sleep(interval.min(remaining));
    };
    // A healthy attempt this slow is what the grace is tuned against.
    if let Some(grace) = slot.grace()
        && slowest_guarded > grace
    {
        tracing::warn!(
            path = %path.display(),
            elapsed_ms = slowest_guarded.as_millis(),
            "lock attempt exceeded the slot grace"
        );
    }
    result
}

#[cfg(test)]
#[path = "lock_tests.rs"]
mod tests;
