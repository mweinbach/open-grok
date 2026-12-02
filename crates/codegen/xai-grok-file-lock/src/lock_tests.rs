use std::fs::File;
use std::time::{Duration, Instant};

use fs2::FileExt;

use super::lock_file;
use crate::{LockError, LockOptions, SlotPolicy};

fn unguarded() -> LockOptions {
    LockOptions::new().with_slot(SlotPolicy::Unguarded)
}

#[test]
fn nowait_acquires_when_free_and_reports_contended_when_held() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("state.lock");

    let held = lock_file(&target, &unguarded()).unwrap();
    assert_eq!(target, held.path());
    let err = lock_file(&target, &unguarded()).unwrap_err();
    assert!(err.is_busy());
    assert_eq!(target, err.path());
    assert!(matches!(err, LockError::Contended { .. }), "{err:?}");
}

/// Un-migrated sites and external probes use `fs2`/raw `flock`; both directions must exclude.
#[test]
fn interop_with_fs2_flock() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("legacy.lock");

    let legacy = File::create(&target).unwrap();
    legacy.try_lock_exclusive().unwrap();
    let err = lock_file(&target, &unguarded()).unwrap_err();
    assert!(matches!(err, LockError::Contended { .. }), "{err:?}");
    drop(legacy);

    let held = lock_file(&target, &unguarded()).unwrap();
    let legacy = File::open(&target).unwrap();
    let err = legacy.try_lock_exclusive().unwrap_err();
    assert_eq!(fs2::lock_contended_error().kind(), err.kind());
    drop(held);
    legacy.try_lock_exclusive().unwrap();
}

#[test]
fn poll_times_out_with_elapsed() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("busy.lock");
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let holder_target = target.clone();
    let holder = std::thread::spawn(move || {
        let _held = lock_file(&holder_target, &unguarded()).unwrap();
        ready_tx.send(()).unwrap();
        done_rx.recv().unwrap();
    });
    ready_rx.recv().unwrap();

    let timeout = Duration::from_millis(100);
    let started = Instant::now();
    let err = lock_file(
        &target,
        &unguarded().with_poll(timeout, Duration::from_millis(10)),
    )
    .unwrap_err();
    let elapsed = started.elapsed();
    let _ = done_tx.send(());
    holder.join().unwrap();
    match err {
        LockError::Timeout { path, waited } => {
            assert_eq!(target, path);
            assert!(waited >= timeout, "{waited:?}");
            assert!(waited <= elapsed, "{waited:?} > {elapsed:?}");
        }
        other => panic!("expected Timeout, got {other:?}"),
    }
}

#[test]
fn inv_stor_15_same_thread_reentrant_poll_fails_immediately_instead_of_deadlocking() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("reentrant.lock");
    let held = lock_file(&target, &unguarded()).unwrap();

    let started = Instant::now();
    let err = lock_file(
        &target,
        &unguarded().with_poll(Duration::from_secs(10), Duration::from_millis(20)),
    )
    .unwrap_err();
    let elapsed = started.elapsed();
    assert!(
        matches!(err, LockError::Reentrant { .. }),
        "expected Reentrant, got {err:?}"
    );
    assert!(
        elapsed < Duration::from_secs(1),
        "reentrant acquisition must fail immediately, took {elapsed:?}"
    );
    drop(held);
    // Once dropped, re-acquiring on the same thread succeeds.
    let reacquired = lock_file(&target, &unguarded()).unwrap();
    reacquired.unlock().unwrap();
}

#[cfg(unix)]
#[test]
fn inv_stor_14_open_target_refuses_symlink_target() {
    let root = tempfile::tempdir().unwrap();
    let outside = root.path().join("real.txt");
    std::fs::write(&outside, b"secret").unwrap();
    let link = root.path().join("state.lock");
    std::os::unix::fs::symlink(&outside, &link).unwrap();

    let err = lock_file(&link, &unguarded()).unwrap_err();
    assert!(
        matches!(err, LockError::Open { .. }),
        "symlink target must be rejected with LockError::Open, got {err:?}"
    );
}

#[test]
fn poll_acquires_after_release() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("state.lock");
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let holder_target = target.clone();
    let releaser = std::thread::spawn(move || {
        let held = lock_file(&holder_target, &unguarded()).unwrap();
        ready_tx.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        held.unlock().unwrap();
    });
    ready_rx.recv().unwrap();

    let acquired = lock_file(
        &target,
        &unguarded().with_poll(Duration::from_secs(5), Duration::from_millis(20)),
    )
    .unwrap();
    releaser.join().unwrap();
    assert_eq!(target, acquired.path());
}

/// An older holder's `Drop` unlinks the lock file while still holding its inode; a poller that kept one
/// descriptor open would wait on that anonymous inode forever.
#[cfg(unix)]
#[test]
fn poll_reopens_unlinked_recreated_path() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("leader.lock");
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();

    let unlink_target = target.clone();
    let unlinker = std::thread::spawn(move || {
        let first = lock_file(&unlink_target, &unguarded()).unwrap();
        ready_tx.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        std::fs::remove_file(&unlink_target).unwrap();
        first
    });
    ready_rx.recv().unwrap();

    let second = lock_file(
        &target,
        &unguarded().with_poll(Duration::from_secs(5), Duration::from_millis(50)),
    )
    .unwrap();
    assert_eq!(target, second.path());
    let first = unlinker.join().unwrap();
    assert_eq!(target, first.path());
}

/// `flock(LOCK_UN)` releases the lock for every dup of the open file description, so a dup kept
/// past `unlock` does not keep the lock alive.
#[test]
fn unlock_releases_for_dup() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("state.lock");
    let held = lock_file(&target, &unguarded()).unwrap();
    let dup = held.try_clone_for_test().unwrap();

    held.unlock().unwrap();
    let reacquired = lock_file(&target, &unguarded()).unwrap();
    assert_eq!(target, reacquired.path());
    drop(dup);
}

#[test]
fn inv_stor_16_locked_file_supports_safe_io_and_consumes_on_unlock() {
    use std::io::{Read, Seek, SeekFrom, Write};

    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("io.lock");
    let mut held = lock_file(&target, &unguarded()).unwrap();
    held.set_len(0).unwrap();
    write!(held, "12345").unwrap();
    held.sync_all().unwrap();
    held.seek(SeekFrom::Start(0)).unwrap();
    let mut buf = String::new();
    held.read_to_string(&mut buf).unwrap();
    assert_eq!(buf, "12345");
    held.unlock().unwrap();
}

/// Stand-in for a network filesystem stall: one attempt parks inside `open` while holding the
/// slot, and a second caller must fail fast without naming the target.
#[cfg(unix)]
#[test]
fn hung_open_wedges_only_one_caller() {
    use std::fs::{DirBuilder, OpenOptions};
    use std::os::unix::fs::DirBuilderExt;
    use std::path::Path;
    use std::sync::mpsc;

    use super::lock_file_with;

    let root = tempfile::tempdir().unwrap();
    // `tempfile::tempdir()` inherits the umask (0755), which a `GuardedIn` dir is refused for.
    let slot_dir = root.path().join("slots");
    DirBuilder::new().mode(0o700).create(&slot_dir).unwrap();
    let target = root.path().join("leader.lock");
    let guarded = |grace: Duration| {
        LockOptions::new().with_slot(SlotPolicy::GuardedIn {
            dir: slot_dir.clone(),
            grace,
        })
    };

    let (ready_tx, ready_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let wedged_target = target.clone();
    let wedged_options = guarded(Duration::from_millis(200));
    let wedged = std::thread::spawn(move || {
        let mut open_fn = |path: &Path| {
            ready_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
        };
        lock_file_with(&wedged_target, &wedged_options, &mut open_fn)
    });

    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let started = Instant::now();
    let err = lock_file(&target, &guarded(Duration::from_millis(200))).unwrap_err();
    let elapsed = started.elapsed();
    assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
    match err {
        LockError::AcquireInProgress { path, holder_pid } => {
            assert_eq!(target, path);
            assert_eq!(Some(std::process::id()), holder_pid);
        }
        other => panic!("expected AcquireInProgress, got {other:?}"),
    }
    assert!(!target.exists(), "target must not be opened or created");
    assert!(!wedged.is_finished());

    release_tx.send(()).unwrap();
    let held = wedged.join().unwrap().unwrap();
    assert_eq!(target, held.path());
}
