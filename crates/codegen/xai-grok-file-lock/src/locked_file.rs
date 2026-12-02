use std::fs::{File, Metadata};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// An exclusive advisory lock on a file. Dropping unlocks (best effort) and closes.
///
/// The raw `File` is intentionally NOT exposed (no `Deref<Target = File>` / `AsRef<File>`),
/// because `File::unlock` or `File::try_clone` would bypass exclusive lock ownership while
/// the `LockedFile` guard remains alive. Safe I/O operations (`Read`, `Write`, `Seek`,
/// `set_len`, `sync_all`, `sync_data`, `metadata`) are forwarded directly, and `unlock(self)`
/// consumes the guard to release the OS lock explicitly.
#[must_use]
#[derive(Debug)]
pub struct LockedFile {
    file: File,
    path: PathBuf,
    unlocked: bool,
    held_token: Option<u64>,
}

impl LockedFile {
    pub(crate) fn new(file: File, path: PathBuf, held_token: u64) -> Self {
        LockedFile {
            file,
            path,
            unlocked: false,
            held_token: Some(held_token),
        }
    }

    /// The lock file's path as passed to `lock_file`.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Truncates or extends the underlying locked file to `size` bytes.
    pub fn set_len(&self, size: u64) -> io::Result<()> {
        self.file.set_len(size)
    }

    /// Syncs all OS-internal file content and metadata to disk.
    pub fn sync_all(&self) -> io::Result<()> {
        self.file.sync_all()
    }

    /// Syncs file data to disk.
    pub fn sync_data(&self) -> io::Result<()> {
        self.file.sync_data()
    }

    /// Queries metadata about the underlying locked file.
    pub fn metadata(&self) -> io::Result<Metadata> {
        self.file.metadata()
    }

    #[cfg(test)]
    pub(crate) fn try_clone_for_test(&self) -> io::Result<File> {
        self.file.try_clone()
    }

    /// Release the lock and surface the error `Drop` would only log. The file closes on return.
    pub fn unlock(mut self) -> io::Result<()> {
        self.unlocked = true;
        if let Some(token) = self.held_token.take() {
            crate::lock::unregister_held_lock(token);
        }
        self.file.unlock()
    }
}

impl Read for LockedFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.file.read(buf)
    }
}

impl Read for &LockedFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        (&self.file).read(buf)
    }
}

impl Write for LockedFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.file.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Write for &LockedFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        (&self.file).write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        (&self.file).flush()
    }
}

impl Seek for LockedFile {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
}

impl Seek for &LockedFile {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        (&self.file).seek(pos)
    }
}

impl Drop for LockedFile {
    fn drop(&mut self) {
        if let Some(token) = self.held_token.take() {
            crate::lock::unregister_held_lock(token);
        }
        if self.unlocked {
            return;
        }
        if let Err(e) = self.file.unlock() {
            tracing::debug!(
                path = %self.path.display(),
                error = %e,
                "failed to release file lock on drop"
            );
        }
    }
}
