//! Serialized access to the TUI's stderr writer.

use parking_lot::{Mutex, MutexGuard};
use std::sync::OnceLock;
use std::time::Duration;

static STDERR_OUTPUT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn stderr_output_lock() -> &'static Mutex<()> {
    STDERR_OUTPUT_LOCK.get_or_init(|| Mutex::new(()))
}

pub fn stderr_lock() -> MutexGuard<'static, ()> {
    stderr_output_lock().lock()
}

/// Execute `f` with exclusive access to the TUI's stderr writer.
///
/// When [`xai_tty_utils::redirect_native_stderr`] has been called, this
/// writes to the dup'd fd that points at the real terminal (bypassing the
/// `/dev/null` redirect on fd 2). Otherwise falls back to normal stderr,
/// or a write-only null sink if stderr cannot be duplicated (e.g. fd 2
/// closed).
pub fn with_locked_stderr<T>(f: impl FnOnce(&mut std::fs::File) -> T) -> T {
    let _guard = stderr_lock();
    let mut file = tui_stderr_file()
        .or_else(|_| open_null_sink())
        .expect("tui stderr and null sink unavailable");
    f(&mut file)
}

/// [`with_locked_stderr`] that gives up after `timeout` (a holder may be wedged in a tty write) or if stderr cannot be duplicated; `None` means `f` never ran.
pub fn try_with_locked_stderr_for<T>(
    timeout: Duration,
    f: impl FnOnce(&mut std::fs::File) -> T,
) -> Option<T> {
    let _guard = stderr_output_lock().try_lock_for(timeout)?;
    let mut file = tui_stderr_file().ok()?;
    Some(f(&mut file))
}

#[cfg(unix)]
fn dup_raw_fd(raw_fd: libc::c_int) -> std::io::Result<std::fs::File> {
    use std::os::unix::io::FromRawFd;
    // SAFETY: `libc::dup` handles any integer fd (returning -1 with EBADF if
    // invalid) and returns a newly allocated owned descriptor on success.
    let fd = unsafe { libc::dup(raw_fd) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd >= 0` is a valid, freshly duplicated, independently owned
    // file descriptor.
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

fn open_null_sink() -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    let path = "/dev/null";
    #[cfg(not(unix))]
    let path = "NUL";
    std::fs::OpenOptions::new().write(true).open(path)
}

fn tui_stderr_file() -> std::io::Result<std::fs::File> {
    xai_tty_utils::dup_tui_stderr().or_else(|_| {
        // Fallback: duplicate stderr to get an independently-owned File. This
        // path is hit if redirect_native_stderr was never called or dup failed.
        let stderr = std::io::stderr();
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            dup_raw_fd(stderr.as_raw_fd())
        }
        #[cfg(not(unix))]
        {
            use std::os::windows::io::{AsRawHandle, BorrowedHandle};
            let handle = stderr.as_raw_handle();
            // `INVALID_HANDLE_VALUE` is `-1isize as *mut _`; both null and
            // INVALID_HANDLE_VALUE must never be wrapped in a `BorrowedHandle`.
            if handle.is_null() || handle == (-1isize) as *mut std::ffi::c_void {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "stderr handle is invalid",
                ));
            }
            // SAFETY: `handle` is non-null, non-INVALID_HANDLE_VALUE, and stays
            // live for the duration of `stderr`. `BorrowedHandle` never closes
            // the original handle, even on unwind.
            let borrowed = unsafe { BorrowedHandle::borrow_raw(handle) };
            borrowed.try_clone_to_owned().map(std::fs::File::from)
        }
    })
}

#[cfg(test)]
#[path = "stderr_tests.rs"]
mod tests;
