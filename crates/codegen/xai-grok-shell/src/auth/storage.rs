use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use super::model::{API_KEY_SCOPE, AuthMode, AuthStore, GrokAuth, lookup_auth};
use crate::kimi_models::KimiApiEndpoint;
use xai_grok_sampling_types::ModelProvider;

/// RAII guard for an exclusive advisory lock on `auth.json.lock`.
/// The lock is released when the inner `File` is dropped (closing the FD).
///
/// Field order is load-bearing: `_heartbeat` drops before `_file`, so the
/// heartbeat thread is stopped and joined while the flock is still held — a
/// late heartbeat can never write holder info into a lock file a sibling has
/// already re-acquired.
pub(crate) struct AuthFileLock {
    /// Periodic `PID:TS` re-writer (see `manager::lock::LockHeartbeat`).
    /// `None` for short holds — non-blocking acquires and async acquires
    /// below the refresh-sized budget — which never span an IdP exchange
    /// and don't warrant a thread per acquisition.
    pub(super) _heartbeat: Option<super::manager::lock::LockHeartbeat>,
    pub(super) _file: File,
}

impl Drop for AuthFileLock {
    fn drop(&mut self) {
        // Stop and join the heartbeat thread BEFORE releasing the flock so a
        // late heartbeat can never stamp a successor's lock, then explicitly
        // unlock the open file description so a concurrent fork-to-exec child
        // in another thread cannot hold the flock past guard drop.
        drop(self._heartbeat.take());
        let _ = fs2::FileExt::unlock(&self._file);
    }
}

impl AuthFileLock {
    /// Returns `true` while this guard still refers to the **live**
    /// `auth.json.lock` inode.
    ///
    /// A waiter that finds a holder stuck past the stale-lock timeout breaks
    /// the lock by `unlink`ing the file and recreating it on a fresh inode
    /// (see [`crate::auth::manager::lock`]). The usual cause of a "stuck"
    /// holder is a process **suspended across system sleep** while holding the
    /// lock: it stays alive (so the kernel never releases its flock) yet makes
    /// no progress, so siblings break it. When such a holder resumes, its
    /// flock lives on the now-deleted inode — it no longer holds the live lock
    /// even though this `AuthFileLock` still exists.
    ///
    /// Callers about to perform an irreversible, lock-protected action
    /// (sending a refresh token to the IdP, writing `auth.json`) MUST
    /// re-validate first; otherwise two processes can spend the same refresh
    /// token and trip token-family revocation.
    ///
    /// Non-Unix has no inode concept, so this conservatively returns `true`.
    #[cfg(unix)]
    pub(crate) fn still_live(&self, auth_json_path: &Path) -> bool {
        use std::os::unix::fs::MetadataExt;
        let lock_path = auth_json_path.with_file_name("auth.json.lock");
        let (Ok(fd_meta), Ok(path_meta)) = (self._file.metadata(), std::fs::metadata(&lock_path))
        else {
            // Lock file gone or unreadable → we no longer hold the live lock.
            return false;
        };
        fd_meta.ino() == path_meta.ino() && fd_meta.dev() == path_meta.dev()
    }

    #[cfg(not(unix))]
    pub(crate) fn still_live(&self, _auth_json_path: &Path) -> bool {
        true
    }
}

pub fn read_auth_json(auth_file: &Path) -> std::io::Result<AuthStore> {
    let mut file = File::open(auth_file)?;
    let mut contents = String::new();
    file.read_to_string(&mut contents)?;

    // Tighten world-readable copies (hand-restored, umask edge cases, etc.).
    // Best-effort: a chmod failure must not block login/read paths.
    if let Err(e) = crate::util::secure_file::ensure_owner_only_permissions(auth_file) {
        tracing::warn!(
            path = %auth_file.display(),
            error = %e,
            "auth: failed to enforce owner-only permissions on auth.json"
        );
    }

    // Empty files are valid (recover from prior crash/partial write).
    let trimmed = contents.trim();
    if trimmed.is_empty() {
        return Ok(AuthStore::new());
    }

    let map = serde_json::from_str(trimmed)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(map)
}

/// Read auth.json, returning an empty map if the file does not exist.
///
/// Non-empty corrupt JSON, permission errors, etc. are returned as errors
/// so the caller can decide whether to skip the write (to avoid clobbering
/// sibling scopes).
///
/// Kept for the test-only `persist_and_swap` and as a strict reader.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "used from tests only; remove expect when wired in production"
    )
)]
pub(crate) fn read_auth_json_or_empty(auth_file: &Path) -> std::io::Result<AuthStore> {
    match read_auth_json(auth_file) {
        Ok(map) => Ok(map),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(AuthStore::new()),
        Err(e) => Err(e),
    }
}

/// Best-effort backup of a corrupt (unparseable) auth.json.
///
/// If the file exists and `read_auth_json` fails with `InvalidData`,
/// it is renamed to `auth.json.corrupt.<millis>` (sibling in the same
/// directory) and the backup path is returned. Used before recovery
/// writes so the original bytes are never silently lost.
pub(crate) fn backup_corrupt_auth_file(path: &Path) -> Option<PathBuf> {
    if !path.exists() {
        return None;
    }
    match read_auth_json(path) {
        Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {}
        _ => return None,
    }

    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();

    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "auth.json".to_string());

    let backup_name = format!("{}.corrupt.{}", file_name, ts);
    let backup = path.with_file_name(backup_name);

    match std::fs::rename(path, &backup) {
        Ok(()) => {
            // Corrupt backups still hold token material — keep them owner-only.
            let _ = crate::util::secure_file::ensure_owner_only_permissions(&backup);
            tracing::warn!(
                original = %path.display(),
                backup = %backup.display(),
                "auth: backed up corrupt auth.json before recovery write"
            );
            // Must reach unified.jsonl: the tracing line above is invisible
            // in production captures, and this is the only record of both
            // the corruption and where the original bytes went.
            xai_grok_telemetry::unified_log::error(
                "auth: corrupt auth.json backed up",
                None,
                Some(serde_json::json!({
                    "original": path.display().to_string(),
                    "backup": backup.display().to_string(),
                })),
            );
            Some(backup)
        }
        Err(e) => {
            tracing::warn!(error = %e, "auth: failed to rename corrupt auth.json for backup");
            xai_grok_telemetry::unified_log::error(
                "auth: corrupt auth.json backup failed",
                None,
                Some(serde_json::json!({
                    "original": path.display().to_string(),
                    "error": e.to_string(),
                })),
            );
            None
        }
    }
}

/// Read auth.json for an upcoming write, with recovery for corrupt files.
///
/// - Missing/empty → empty map (safe to write fresh)
/// - Valid JSON → parsed map
/// - Non-empty corrupt JSON → backs up to `auth.json.corrupt.<millis>`,
///   then returns empty map so the caller can write the new credential.
///
/// Other I/O errors (PermissionDenied, etc.) are still returned as errors.
pub(crate) fn read_auth_json_or_empty_recovering_corrupt(
    auth_file: &Path,
) -> std::io::Result<AuthStore> {
    match read_auth_json(auth_file) {
        Ok(map) => Ok(map),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(AuthStore::new()),
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            let _ = backup_corrupt_auth_file(auth_file);
            Ok(AuthStore::new())
        }
        Err(e) => Err(e),
    }
}

/// Persist `auth.json`, preferring a crash-safe atomic write but falling
/// back to a non-atomic in-place write when the disk is full.
///
/// The atomic path (temp + rename) needs free space >= the file size,
/// because the old file and a full temp copy coexist until the rename. On a
/// nearly-full disk that temp copy can fail with `StorageFull` (ENOSPC)
/// even though the credentials themselves are tiny. When that happens we
/// retry with an in-place truncate+write, which only needs the freed blocks
/// of the old file — far less than the temp-copy approach.
///
/// The in-place path is non-atomic, with two accepted trade-offs:
/// - If the in-place write itself fails (e.g. a concurrent process grabs the
///   just-freed blocks, or a crash mid-write), the prior bytes are restored
///   best-effort so a torn/empty file never *replaces* the previous on-disk
///   credential — on-disk state ends up no worse than before the attempt.
/// - Unlocked concurrent readers can still observe a torn (partial) file
///   during the brief write window; a partial file is healed on the next
///   read via [`read_auth_json_or_empty_recovering_corrupt`] (backup +
///   relogin). This window is inherent to any sub-1×-free single-file
///   replace and is preferable to persisting nothing at all, which would
///   leave every concurrent process with a stale, already-revoked token.
pub(super) fn write_auth_json(auth_file: &Path, auth_store: &AuthStore) -> std::io::Result<()> {
    write_auth_json_with(auth_file, auth_store, write_auth_json_atomic)
}

/// Dispatch helper: run `atomic`, and on `StorageFull` fall back to an
/// in-place write. Split out (with `atomic` injectable) so the disk-full
/// fallback is unit-testable without an actually-full filesystem.
fn write_auth_json_with(
    auth_file: &Path,
    auth_store: &AuthStore,
    atomic: fn(&Path, &AuthStore) -> std::io::Result<()>,
) -> std::io::Result<()> {
    match atomic(auth_file, auth_store) {
        Err(e) if e.kind() == std::io::ErrorKind::StorageFull => {
            tracing::warn!(
                path = %auth_file.display(),
                "auth: disk full during atomic write, falling back to in-place write"
            );
            // Must reach unified.jsonl: a silent in-memory-only credential
            // (the prior behavior) leaves sibling processes with a stale
            // refresh token and no record of why. Surface it loudly.
            xai_grok_telemetry::unified_log::warn(
                "auth: disk full, falling back to non-atomic in-place write",
                None,
                Some(serde_json::json!({
                    "path": auth_file.display().to_string(),
                })),
            );
            write_auth_json_in_place(auth_file, auth_store)
        }
        other => other,
    }
}

/// Serialize `auth_store` to `path` (truncate + rewrite), owner-only (0o600)
/// and `fsync`'d. Used by the in-place disk-full fallback.
///
/// Uses streaming `to_writer_pretty` through a `BufWriter` to avoid
/// allocating the entire JSON string in memory — eliminates OOM risk under
/// severe memory pressure.
fn write_store_to(path: &Path, auth_store: &AuthStore) -> std::io::Result<()> {
    use crate::util::secure_file::open_secure_file;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = open_secure_file(path)?;
    let mut writer = std::io::BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, auth_store)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    writer.flush()?;
    writer
        .into_inner()
        .map_err(|e| e.into_error())?
        .sync_all()?;
    // `open_secure_file` mode bits apply only on create; tighten existing paths.
    // Best-effort after durable content: a chmod-only failure must not look
    // like a failed write. The in-place fallback restores the prior snapshot
    // on any `write_store_to` Err, which would discard freshly written tokens.
    // Load path re-tightens on next read.
    if let Err(e) = crate::util::secure_file::ensure_owner_only_permissions(path) {
        tracing::warn!(
            error = %e,
            path = %path.display(),
            "auth: failed to ensure owner-only permissions after write"
        );
    }
    Ok(())
}

/// Test-only, path-scoped write fault: `write_auth_json_atomic` fails with
/// `Unsupported` for exactly this `auth.json` path. Path-scoped so parallel
/// tests in the same process do not sabotage each other.
#[cfg(test)]
pub(super) static WRITE_FAULT_PATH: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Atomic temp + rename of the referent, preserving a user-created symlink.
fn write_auth_json_atomic(auth_file: &Path, auth_store: &AuthStore) -> std::io::Result<()> {
    #[cfg(test)]
    if WRITE_FAULT_PATH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_deref()
        == Some(auth_file)
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "injected write fault (WRITE_FAULT_PATH)",
        ));
    }
    if let Some(parent) = auth_file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let contents = serde_json::to_string_pretty(auth_store)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let destination = xai_grok_config::fs_atomic::bind_follow_destination(auth_file)?;
    xai_grok_config::fs_atomic::require_same_bound_destination(auth_file, &destination)?;
    xai_grok_config::fs_atomic::write_atomically_bound(&destination, &contents, Some(0o600))?;
    // Re-assert on the final path (covers rename edge cases / FS quirks).
    // Best-effort: rename already published the new tokens.
    if let Err(e) = crate::util::secure_file::ensure_owner_only_permissions(auth_file) {
        tracing::warn!(
            error = %e,
            path = %auth_file.display(),
            "auth: failed to ensure owner-only permissions after rename"
        );
    }
    Ok(())
}

/// Non-atomic fallback: truncate and rewrite `auth.json` in place.
///
/// Used only when [`write_auth_json_atomic`] fails with `StorageFull`.
/// Opening with truncation first frees the old content's blocks before the
/// new bytes are written, so this needs only the file size in free space
/// rather than the temp-copy approach's file-size-of-headroom.
///
/// Truncation is destructive, so the prior bytes are snapshotted first and
/// restored best-effort if the rewrite fails partway — a failed fallback
/// must not leave an empty/torn file where a parseable (if stale) credential
/// used to be. A partial file that survives (because even the restore failed)
/// is healed on the next read via [`read_auth_json_or_empty_recovering_corrupt`].
fn write_auth_json_in_place(auth_file: &Path, auth_store: &AuthStore) -> std::io::Result<()> {
    write_auth_json_in_place_with(auth_file, auth_store, write_store_to)
}

/// Inner of [`write_auth_json_in_place`] with `write` injectable so the
/// rollback-on-failure path is unit-testable without an actually-full disk.
fn write_auth_json_in_place_with(
    auth_file: &Path,
    auth_store: &AuthStore,
    write: fn(&Path, &AuthStore) -> std::io::Result<()>,
) -> std::io::Result<()> {
    // Snapshot the prior bytes so a torn/empty write can be rolled back to
    // the previous on-disk credential. `None` when the file is absent.
    let prior = std::fs::read(auth_file).ok();
    match write(auth_file, auth_store) {
        Ok(()) => Ok(()),
        Err(e) => {
            if let Some(prior) = prior
                && let Err(restore_err) = restore_prior_bytes(auth_file, &prior)
            {
                tracing::warn!(
                    error = %restore_err,
                    "auth: failed to restore prior auth.json after in-place write failure"
                );
            }
            Err(e)
        }
    }
}

/// Best-effort rollback: rewrite `bytes` (owner-only, `fsync`'d) after a
/// failed in-place write so a torn/empty file does not replace the prior
/// credential.
fn restore_prior_bytes(auth_file: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use crate::util::secure_file::open_secure_file;

    let mut file = open_secure_file(auth_file)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    crate::util::secure_file::ensure_owner_only_permissions(auth_file)?;
    Ok(())
}

/// Read a single auth token from `auth.json` by scope key.
/// Falls back to the legacy `https://accounts.x.ai/sign-in` scope key
/// when the requested scope is not found (devbox auth.json migration).
pub fn read_token_by_scope(grok_home: &Path, scope: &str) -> anyhow::Result<String> {
    let path = grok_home.join("auth.json");
    let store = read_auth_json(&path)
        .map_err(|_| anyhow::anyhow!("Not logged in. Run `open-grok login`."))?;
    lookup_auth(&store, scope).map(|a| a.key).ok_or_else(|| {
        anyhow::anyhow!("Your auth token is invalid. Run `open-grok login` to re-authenticate.")
    })
}

/// Read the API key from the `xai::api_key` scope in auth.json.
pub fn read_api_key(grok_home: &Path) -> Option<String> {
    let path = grok_home.join("auth.json");
    let map = read_auth_json(&path).ok()?;
    map.get(API_KEY_SCOPE).map(|a| a.key.clone())
}

/// Store a plain API key in auth.json under the `xai::api_key` scope.
///
/// Uses the corrupt-recovery reader so a malformed auth.json (e.g. from a
/// previous crash) can be healed when the user sets an API key.
pub fn store_api_key(grok_home: &Path, api_key: &str) -> std::io::Result<()> {
    store_scoped_api_key(grok_home, API_KEY_SCOPE, api_key)
}

/// Remove the `xai::api_key` scope from auth.json.
pub fn clear_api_key(grok_home: &Path) -> std::io::Result<()> {
    clear_scoped_api_key(grok_home, API_KEY_SCOPE)
}

fn provider_api_key_scope(provider: ModelProvider) -> String {
    format!("{}::api_key", provider.as_str())
}

const KIMI_CODE_API_KEY_SCOPE: &str = "kimi_code::api_key";
const PERPLEXITY_API_KEY_SCOPE: &str = "perplexity::api_key";
pub const WAFER_API_KEY_SCOPE: &str = "wafer::api_key";
pub const ZAI_API_KEY_SCOPE: &str = "zai::api_key";
pub const RUNINFRA_API_KEY_SCOPE: &str = "runinfra::api_key";
pub const GEMINI_API_KEY_SCOPE: &str = "gemini::api_key";

fn kimi_api_key_scope(endpoint: KimiApiEndpoint) -> String {
    match endpoint {
        // Preserve the original provider scope so existing Kimi users migrate
        // to the explicit Platform service without re-entering their key.
        KimiApiEndpoint::Platform => provider_api_key_scope(ModelProvider::Kimi),
        KimiApiEndpoint::Code => KIMI_CODE_API_KEY_SCOPE.to_owned(),
    }
}

fn lock_api_key_store(path: &Path) -> std::io::Result<AuthFileLock> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Bounded retry: an immediately-released lock can still read as held for
    // a moment (the releasing guard joins a heartbeat thread), and parallel
    // tests sharing a home transiently contend. Real cross-process writers
    // still fail fast after the short window.
    for attempt in 0..50 {
        if let Some(lock) = super::manager::lock::try_lock_auth_file_nonblocking(path) {
            return Ok(lock);
        }
        if attempt < 49 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::WouldBlock,
        "auth.json is being updated by another process; try again",
    ))
}

fn store_scoped_api_key(grok_home: &Path, scope: &str, api_key: &str) -> std::io::Result<()> {
    let path = grok_home.join("auth.json");
    let lock = lock_api_key_store(&path)?;
    let mut map = read_auth_json_or_empty_recovering_corrupt(&path)?;
    map.insert(
        scope.to_owned(),
        GrokAuth {
            key: api_key.to_owned(),
            auth_mode: AuthMode::ApiKey,
            ..Default::default()
        },
    );
    if !lock.still_live(&path) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "auth.json lock was reclaimed; try again",
        ));
    }
    write_auth_json(&path, &map)
}

fn clear_scoped_api_key(grok_home: &Path, scope: &str) -> std::io::Result<()> {
    clear_scoped_api_key_with_remove(grok_home, scope, |path| std::fs::remove_file(path))
}

/// Remove every stored provider API-key scope (`*::api_key`, including
/// `xai::api_key` and all non-xAI provider keys) from `auth.json` under the
/// auth file lock. Returns the number of removed scopes.
pub fn clear_all_provider_api_keys(grok_home: &Path) -> std::io::Result<usize> {
    let path = grok_home.join("auth.json");
    let lock = lock_api_key_store(&path)?;
    let mut map = match read_auth_json(&path) {
        Ok(map) => map,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let before = map.len();
    map.retain(|scope, _| !scope.ends_with("::api_key"));
    let removed = before.saturating_sub(map.len());
    if removed == 0 {
        return Ok(0);
    }
    if !lock.still_live(&path) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "auth.json lock was reclaimed; try again",
        ));
    }
    if map.is_empty() {
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    } else {
        write_auth_json(&path, &map)?;
    }
    Ok(removed)
}

fn clear_scoped_api_key_with_remove(
    grok_home: &Path,
    scope: &str,
    remove_file: fn(&Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let path = grok_home.join("auth.json");
    let lock = lock_api_key_store(&path)?;
    let mut map = match read_auth_json(&path) {
        Ok(map) => map,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    map.remove(scope);
    if !lock.still_live(&path) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "auth.json lock was reclaimed; try again",
        ));
    }
    if map.is_empty() {
        match remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    } else {
        write_auth_json(&path, &map)?;
    }
    Ok(())
}

/// Read a provider-owned API key without allowing it to satisfy another
/// provider's authentication. xAI's historical scope remains compatible.
pub fn read_provider_api_key(grok_home: &Path, provider: ModelProvider) -> Option<String> {
    let path = grok_home.join("auth.json");
    let map = read_auth_json(&path).ok()?;
    map.get(&provider_api_key_scope(provider))
        .map(|auth| auth.key.clone())
        .filter(|key| !key.trim().is_empty())
}

/// Return provider credential presence without cloning key material into the
/// caller. Intended for status-only settings surfaces.
pub fn provider_api_key_is_configured(grok_home: &Path, provider: ModelProvider) -> bool {
    let path = grok_home.join("auth.json");
    let Ok(map) = read_auth_json(&path) else {
        return false;
    };
    map.get(&provider_api_key_scope(provider))
        .is_some_and(|auth| !auth.key.trim().is_empty())
}

/// Store a provider-owned API key in owner-only `auth.json`.
pub fn store_provider_api_key(
    grok_home: &Path,
    provider: ModelProvider,
    api_key: &str,
) -> std::io::Result<()> {
    let api_key = api_key.trim();
    if api_key.is_empty() {
        return clear_provider_api_key(grok_home, provider);
    }
    store_scoped_api_key(grok_home, &provider_api_key_scope(provider), api_key)
}

/// Remove one provider's API-key scope while preserving every other login.
pub fn clear_provider_api_key(grok_home: &Path, provider: ModelProvider) -> std::io::Result<()> {
    clear_scoped_api_key(grok_home, &provider_api_key_scope(provider))
}

/// Read the credential for one Kimi service. Platform intentionally reuses
/// the historical `kimi::api_key` scope; Code uses a distinct scope.
pub fn read_kimi_api_key(grok_home: &Path, endpoint: KimiApiEndpoint) -> Option<String> {
    let path = grok_home.join("auth.json");
    let map = read_auth_json(&path).ok()?;
    map.get(&kimi_api_key_scope(endpoint))
        .map(|auth| auth.key.clone())
        .filter(|key| !key.trim().is_empty())
}

/// Return whether a non-empty stored credential exists for one Kimi service.
pub fn kimi_api_key_is_configured(grok_home: &Path, endpoint: KimiApiEndpoint) -> bool {
    let path = grok_home.join("auth.json");
    let Ok(map) = read_auth_json(&path) else {
        return false;
    };
    map.get(&kimi_api_key_scope(endpoint))
        .is_some_and(|auth| !auth.key.trim().is_empty())
}

/// Store a credential for exactly one Kimi service.
pub fn store_kimi_api_key(
    grok_home: &Path,
    endpoint: KimiApiEndpoint,
    api_key: &str,
) -> std::io::Result<()> {
    let api_key = api_key.trim();
    if api_key.is_empty() {
        return clear_kimi_api_key(grok_home, endpoint);
    }
    store_scoped_api_key(grok_home, &kimi_api_key_scope(endpoint), api_key)
}

/// Clear one Kimi service credential while preserving the other service and
/// all unrelated auth scopes.
pub fn clear_kimi_api_key(grok_home: &Path, endpoint: KimiApiEndpoint) -> std::io::Result<()> {
    clear_scoped_api_key(grok_home, &kimi_api_key_scope(endpoint))
}

/// Read the Perplexity Search API key from its isolated auth.json scope.
pub fn read_perplexity_api_key(grok_home: &Path) -> Option<String> {
    let path = grok_home.join("auth.json");
    let map = read_auth_json(&path).ok()?;
    map.get(PERPLEXITY_API_KEY_SCOPE)
        .map(|auth| auth.key.clone())
        .filter(|key| !key.trim().is_empty())
}

/// Return Perplexity credential presence without cloning secret material.
pub fn perplexity_api_key_is_configured(grok_home: &Path) -> bool {
    let path = grok_home.join("auth.json");
    let Ok(map) = read_auth_json(&path) else {
        return false;
    };
    map.get(PERPLEXITY_API_KEY_SCOPE)
        .is_some_and(|auth| !auth.key.trim().is_empty())
}

/// Store the Perplexity Search API key in owner-only auth.json.
pub fn store_perplexity_api_key(grok_home: &Path, api_key: &str) -> std::io::Result<()> {
    let api_key = api_key.trim();
    if api_key.is_empty() {
        return clear_perplexity_api_key(grok_home);
    }
    store_scoped_api_key(grok_home, PERPLEXITY_API_KEY_SCOPE, api_key)
}

/// Clear only the Perplexity credential scope.
pub fn clear_perplexity_api_key(grok_home: &Path) -> std::io::Result<()> {
    clear_scoped_api_key(grok_home, PERPLEXITY_API_KEY_SCOPE)
}

/// Read the Wafer AI API key from its isolated auth.json scope.
pub fn read_wafer_api_key(grok_home: &Path) -> Option<String> {
    let path = grok_home.join("auth.json");
    let map = read_auth_json(&path).ok()?;
    map.get(WAFER_API_KEY_SCOPE)
        .map(|auth| auth.key.clone())
        .filter(|key| !key.trim().is_empty())
}

/// Return whether a non-empty Wafer AI credential exists without cloning it.
pub fn wafer_api_key_is_configured(grok_home: &Path) -> bool {
    let path = grok_home.join("auth.json");
    let Ok(map) = read_auth_json(&path) else {
        return false;
    };
    map.get(WAFER_API_KEY_SCOPE)
        .is_some_and(|auth| !auth.key.trim().is_empty())
}

/// Store a Wafer AI API key in the provider-isolated auth.json scope.
pub fn store_wafer_api_key(grok_home: &Path, api_key: &str) -> std::io::Result<()> {
    let api_key = api_key.trim();
    if api_key.is_empty() {
        return clear_wafer_api_key(grok_home);
    }
    store_scoped_api_key(grok_home, WAFER_API_KEY_SCOPE, api_key)
}

/// Clear only the Wafer AI API-key scope.
pub fn clear_wafer_api_key(grok_home: &Path) -> std::io::Result<()> {
    clear_scoped_api_key(grok_home, WAFER_API_KEY_SCOPE)
}

/// Read the Z AI API key from its isolated auth.json scope.
pub fn read_zai_api_key(grok_home: &Path) -> Option<String> {
    let path = grok_home.join("auth.json");
    let map = read_auth_json(&path).ok()?;
    map.get(ZAI_API_KEY_SCOPE)
        .map(|auth| auth.key.clone())
        .filter(|key| !key.trim().is_empty())
}

/// Return whether a non-empty Z AI credential exists without cloning it.
pub fn zai_api_key_is_configured(grok_home: &Path) -> bool {
    let path = grok_home.join("auth.json");
    let Ok(map) = read_auth_json(&path) else {
        return false;
    };
    map.get(ZAI_API_KEY_SCOPE)
        .is_some_and(|auth| !auth.key.trim().is_empty())
}

/// Store a Z AI API key in the provider-isolated auth.json scope.
pub fn store_zai_api_key(grok_home: &Path, api_key: &str) -> std::io::Result<()> {
    let api_key = api_key.trim();
    if api_key.is_empty() {
        return clear_zai_api_key(grok_home);
    }
    store_scoped_api_key(grok_home, ZAI_API_KEY_SCOPE, api_key)
}

/// Clear only the Z AI API-key scope.
pub fn clear_zai_api_key(grok_home: &Path) -> std::io::Result<()> {
    clear_scoped_api_key(grok_home, ZAI_API_KEY_SCOPE)
}

/// Read the RunInfra API key from its isolated auth.json scope.
pub fn read_runinfra_api_key(grok_home: &Path) -> Option<String> {
    let path = grok_home.join("auth.json");
    let map = read_auth_json(&path).ok()?;
    map.get(RUNINFRA_API_KEY_SCOPE)
        .map(|auth| auth.key.clone())
        .filter(|key| !key.trim().is_empty())
}

/// Return whether a non-empty RunInfra credential exists without cloning it.
pub fn runinfra_api_key_is_configured(grok_home: &Path) -> bool {
    let path = grok_home.join("auth.json");
    let Ok(map) = read_auth_json(&path) else {
        return false;
    };
    map.get(RUNINFRA_API_KEY_SCOPE)
        .is_some_and(|auth| !auth.key.trim().is_empty())
}

/// Store a RunInfra API key in the provider-isolated auth.json scope.
pub fn store_runinfra_api_key(grok_home: &Path, api_key: &str) -> std::io::Result<()> {
    let api_key = api_key.trim();
    if api_key.is_empty() {
        return clear_runinfra_api_key(grok_home);
    }
    store_scoped_api_key(grok_home, RUNINFRA_API_KEY_SCOPE, api_key)
}

/// Clear only the RunInfra API-key scope.
pub fn clear_runinfra_api_key(grok_home: &Path) -> std::io::Result<()> {
    clear_scoped_api_key(grok_home, RUNINFRA_API_KEY_SCOPE)
}

/// Read the Gemini API key from its isolated auth.json scope.
pub fn read_gemini_api_key(grok_home: &Path) -> Option<String> {
    let path = grok_home.join("auth.json");
    let map = read_auth_json(&path).ok()?;
    map.get(GEMINI_API_KEY_SCOPE)
        .map(|auth| auth.key.clone())
        .filter(|key| !key.trim().is_empty())
}

/// Return whether a non-empty Gemini credential exists without cloning it.
pub fn gemini_api_key_is_configured(grok_home: &Path) -> bool {
    let path = grok_home.join("auth.json");
    let Ok(map) = read_auth_json(&path) else {
        return false;
    };
    map.get(GEMINI_API_KEY_SCOPE)
        .is_some_and(|auth| !auth.key.trim().is_empty())
}

/// Store a Gemini API key in the provider-isolated auth.json scope.
pub fn store_gemini_api_key(grok_home: &Path, api_key: &str) -> std::io::Result<()> {
    let api_key = api_key.trim();
    if api_key.is_empty() {
        return clear_gemini_api_key(grok_home);
    }
    store_scoped_api_key(grok_home, GEMINI_API_KEY_SCOPE, api_key)
}

/// Clear only the Gemini API-key scope.
pub fn clear_gemini_api_key(grok_home: &Path) -> std::io::Result<()> {
    clear_scoped_api_key(grok_home, GEMINI_API_KEY_SCOPE)
}

#[cfg(test)]
mod provider_api_key_tests {
    use super::*;

    fn permission_denied_remove(_: &Path) -> std::io::Result<()> {
        Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
    }

    #[test]
    fn provider_key_round_trip_and_clear_preserve_sibling_scopes() {
        let dir = tempfile::tempdir().unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();
        store_provider_api_key(dir.path(), ModelProvider::Kimi, "kimi-secret").unwrap();

        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
        assert_eq!(
            read_provider_api_key(dir.path(), ModelProvider::Kimi).as_deref(),
            Some("kimi-secret")
        );

        clear_provider_api_key(dir.path(), ModelProvider::Kimi).unwrap();
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
        assert!(read_provider_api_key(dir.path(), ModelProvider::Kimi).is_none());
    }

    #[test]
    fn kimi_platform_migrates_existing_scope_and_code_is_fully_isolated() {
        let dir = tempfile::tempdir().unwrap();
        store_provider_api_key(dir.path(), ModelProvider::Kimi, "platform-secret").unwrap();
        store_kimi_api_key(dir.path(), KimiApiEndpoint::Code, "code-secret").unwrap();

        assert_eq!(
            read_kimi_api_key(dir.path(), KimiApiEndpoint::Platform).as_deref(),
            Some("platform-secret")
        );
        assert_eq!(
            read_kimi_api_key(dir.path(), KimiApiEndpoint::Code).as_deref(),
            Some("code-secret")
        );
        assert!(kimi_api_key_is_configured(
            dir.path(),
            KimiApiEndpoint::Platform
        ));
        assert!(kimi_api_key_is_configured(
            dir.path(),
            KimiApiEndpoint::Code
        ));

        clear_kimi_api_key(dir.path(), KimiApiEndpoint::Code).unwrap();
        assert!(!kimi_api_key_is_configured(
            dir.path(),
            KimiApiEndpoint::Code
        ));
        assert_eq!(
            read_provider_api_key(dir.path(), ModelProvider::Kimi).as_deref(),
            Some("platform-secret"),
            "clearing Code must preserve the migration-compatible Platform scope"
        );

        clear_kimi_api_key(dir.path(), KimiApiEndpoint::Platform).unwrap();
        assert!(read_provider_api_key(dir.path(), ModelProvider::Kimi).is_none());
    }

    #[test]
    fn empty_kimi_key_clears_only_the_selected_service() {
        let dir = tempfile::tempdir().unwrap();
        store_kimi_api_key(dir.path(), KimiApiEndpoint::Platform, "platform-secret").unwrap();
        store_kimi_api_key(dir.path(), KimiApiEndpoint::Code, "code-secret").unwrap();

        store_kimi_api_key(dir.path(), KimiApiEndpoint::Platform, "  ").unwrap();

        assert!(read_kimi_api_key(dir.path(), KimiApiEndpoint::Platform).is_none());
        assert_eq!(
            read_kimi_api_key(dir.path(), KimiApiEndpoint::Code).as_deref(),
            Some("code-secret")
        );
    }

    #[test]
    fn perplexity_key_round_trip_and_clear_preserve_unrelated_scopes() {
        let dir = tempfile::tempdir().unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();
        store_kimi_api_key(dir.path(), KimiApiEndpoint::Code, "kimi-code-secret").unwrap();
        store_perplexity_api_key(dir.path(), "pplx-secret").unwrap();

        assert_eq!(
            read_perplexity_api_key(dir.path()).as_deref(),
            Some("pplx-secret")
        );
        assert!(perplexity_api_key_is_configured(dir.path()));

        clear_perplexity_api_key(dir.path()).unwrap();

        assert!(!perplexity_api_key_is_configured(dir.path()));
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
        assert_eq!(
            read_kimi_api_key(dir.path(), KimiApiEndpoint::Code).as_deref(),
            Some("kimi-code-secret")
        );
    }

    #[test]
    fn empty_perplexity_key_clears_its_scope() {
        let dir = tempfile::tempdir().unwrap();
        store_perplexity_api_key(dir.path(), "pplx-secret").unwrap();

        store_perplexity_api_key(dir.path(), "  ").unwrap();

        assert!(read_perplexity_api_key(dir.path()).is_none());
    }

    #[test]
    fn wafer_key_round_trip_and_clear_preserve_unrelated_scopes() {
        let dir = tempfile::tempdir().unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();
        store_perplexity_api_key(dir.path(), "pplx-secret").unwrap();
        store_wafer_api_key(dir.path(), "wafer-secret").unwrap();

        assert_eq!(
            read_wafer_api_key(dir.path()).as_deref(),
            Some("wafer-secret")
        );
        assert!(wafer_api_key_is_configured(dir.path()));

        clear_wafer_api_key(dir.path()).unwrap();

        assert!(read_wafer_api_key(dir.path()).is_none());
        assert!(!wafer_api_key_is_configured(dir.path()));
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
        assert_eq!(
            read_perplexity_api_key(dir.path()).as_deref(),
            Some("pplx-secret")
        );
    }

    #[test]
    fn empty_wafer_key_clears_only_its_scope() {
        let dir = tempfile::tempdir().unwrap();
        store_wafer_api_key(dir.path(), "wafer-secret").unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();

        store_wafer_api_key(dir.path(), "  ").unwrap();

        assert!(read_wafer_api_key(dir.path()).is_none());
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
    }

    #[test]
    fn zai_key_round_trip_and_clear_preserve_unrelated_scopes() {
        let dir = tempfile::tempdir().unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();
        store_wafer_api_key(dir.path(), "wafer-secret").unwrap();
        store_zai_api_key(dir.path(), "zai-secret").unwrap();

        assert_eq!(read_zai_api_key(dir.path()).as_deref(), Some("zai-secret"));
        assert!(zai_api_key_is_configured(dir.path()));

        clear_zai_api_key(dir.path()).unwrap();

        assert!(read_zai_api_key(dir.path()).is_none());
        assert!(!zai_api_key_is_configured(dir.path()));
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
        assert_eq!(
            read_wafer_api_key(dir.path()).as_deref(),
            Some("wafer-secret")
        );
    }

    #[test]
    fn empty_zai_key_clears_only_its_scope() {
        let dir = tempfile::tempdir().unwrap();
        store_zai_api_key(dir.path(), "zai-secret").unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();

        store_zai_api_key(dir.path(), "  ").unwrap();

        assert!(read_zai_api_key(dir.path()).is_none());
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
    }

    #[test]
    fn runinfra_key_round_trip_and_clear_preserve_unrelated_scopes() {
        let dir = tempfile::tempdir().unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();
        store_zai_api_key(dir.path(), "zai-secret").unwrap();
        store_runinfra_api_key(dir.path(), "runinfra-secret").unwrap();

        assert_eq!(
            read_runinfra_api_key(dir.path()).as_deref(),
            Some("runinfra-secret")
        );
        assert!(runinfra_api_key_is_configured(dir.path()));
        assert_eq!(
            read_provider_api_key(dir.path(), ModelProvider::Runinfra).as_deref(),
            Some("runinfra-secret")
        );

        clear_runinfra_api_key(dir.path()).unwrap();

        assert!(read_runinfra_api_key(dir.path()).is_none());
        assert!(!runinfra_api_key_is_configured(dir.path()));
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
        assert_eq!(read_zai_api_key(dir.path()).as_deref(), Some("zai-secret"));
    }

    #[test]
    fn empty_runinfra_key_clears_only_its_scope() {
        let dir = tempfile::tempdir().unwrap();
        store_runinfra_api_key(dir.path(), "runinfra-secret").unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();

        store_runinfra_api_key(dir.path(), "  ").unwrap();

        assert!(read_runinfra_api_key(dir.path()).is_none());
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
    }

    #[test]
    fn gemini_key_round_trip_and_clear_preserve_unrelated_scopes() {
        let dir = tempfile::tempdir().unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();
        store_runinfra_api_key(dir.path(), "runinfra-secret").unwrap();
        store_gemini_api_key(dir.path(), "gemini-secret").unwrap();

        assert_eq!(
            read_gemini_api_key(dir.path()).as_deref(),
            Some("gemini-secret")
        );
        assert!(gemini_api_key_is_configured(dir.path()));
        assert_eq!(
            read_provider_api_key(dir.path(), ModelProvider::Gemini).as_deref(),
            Some("gemini-secret")
        );

        clear_gemini_api_key(dir.path()).unwrap();

        assert!(read_gemini_api_key(dir.path()).is_none());
        assert!(!gemini_api_key_is_configured(dir.path()));
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
        assert_eq!(
            read_runinfra_api_key(dir.path()).as_deref(),
            Some("runinfra-secret")
        );
    }

    #[test]
    fn empty_gemini_key_clears_only_its_scope() {
        let dir = tempfile::tempdir().unwrap();
        store_gemini_api_key(dir.path(), "gemini-secret").unwrap();
        store_api_key(dir.path(), "xai-secret").unwrap();

        store_gemini_api_key(dir.path(), "  ").unwrap();

        assert!(read_gemini_api_key(dir.path()).is_none());
        assert_eq!(read_api_key(dir.path()).as_deref(), Some("xai-secret"));
    }

    #[test]
    fn provider_key_clear_propagates_corrupt_auth_read_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        let corrupt = b"{not valid json";
        std::fs::write(&path, corrupt).unwrap();

        let error = clear_provider_api_key(dir.path(), ModelProvider::Kimi)
            .expect_err("a failed auth.json read must not look like a successful clear");

        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(std::fs::read(&path).unwrap(), corrupt);
    }

    #[test]
    fn provider_key_clear_propagates_final_file_delete_error() {
        let dir = tempfile::tempdir().unwrap();
        store_provider_api_key(dir.path(), ModelProvider::Kimi, "kimi-secret").unwrap();

        let error = clear_scoped_api_key_with_remove(
            dir.path(),
            &provider_api_key_scope(ModelProvider::Kimi),
            permission_denied_remove,
        )
        .expect_err("a failed final-scope delete must not look like a successful clear");

        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(
            read_provider_api_key(dir.path(), ModelProvider::Kimi).as_deref(),
            Some("kimi-secret")
        );
    }

    #[test]
    fn provider_key_clear_is_idempotent_when_auth_file_is_missing() {
        let dir = tempfile::tempdir().unwrap();

        clear_provider_api_key(dir.path(), ModelProvider::Kimi).unwrap();

        assert!(!dir.path().join("auth.json").exists());
    }

    #[test]
    fn provider_key_write_fails_instead_of_racing_a_sibling_writer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        std::fs::create_dir_all(dir.path()).unwrap();
        let lock = super::super::manager::lock::try_lock_auth_file_nonblocking(&path)
            .expect("first writer owns lock");

        let error = store_provider_api_key(dir.path(), ModelProvider::Kimi, "kimi-secret")
            .expect_err("concurrent RMW must fail closed");
        assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
        let xai_error = store_api_key(dir.path(), "xai-secret")
            .expect_err("legacy xAI writes must share the same lock");
        assert_eq!(xai_error.kind(), std::io::ErrorKind::WouldBlock);
        let clear_error =
            clear_api_key(dir.path()).expect_err("legacy xAI clears must share the same lock");
        assert_eq!(clear_error.kind(), std::io::ErrorKind::WouldBlock);
        assert!(read_provider_api_key(dir.path(), ModelProvider::Kimi).is_none());
        drop(lock);
    }

    #[cfg(unix)]
    #[test]
    fn provider_key_store_remains_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        store_provider_api_key(dir.path(), ModelProvider::Kimi, "kimi-secret").unwrap();
        let mode = std::fs::metadata(dir.path().join("auth.json"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }
}

#[cfg(test)]
mod write_fallback_tests {
    use super::*;

    fn sample_store() -> AuthStore {
        let mut map = AuthStore::new();
        map.insert(
            API_KEY_SCOPE.to_owned(),
            GrokAuth {
                key: "secret-key".to_owned(),
                auth_mode: AuthMode::ApiKey,
                ..Default::default()
            },
        );
        map
    }

    fn read_key(path: &Path) -> Option<String> {
        read_auth_json(path)
            .ok()
            .and_then(|m| m.get(API_KEY_SCOPE).map(|a| a.key.clone()))
    }

    fn fake_storage_full(_: &Path, _: &AuthStore) -> std::io::Result<()> {
        Err(std::io::Error::from(std::io::ErrorKind::StorageFull))
    }

    fn fake_permission_denied(_: &Path, _: &AuthStore) -> std::io::Result<()> {
        Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
    }

    /// Simulates an in-place write that truncates the file (destroying the
    /// old content, as `open_secure_file` does) and then fails partway — the
    /// torn-write case the rollback must recover from.
    fn fake_truncate_then_fail(path: &Path, _: &AuthStore) -> std::io::Result<()> {
        crate::util::secure_file::open_secure_file(path)?; // truncates to 0 bytes
        Err(std::io::Error::from(std::io::ErrorKind::StorageFull))
    }

    #[test]
    fn in_place_write_roundtrips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        write_auth_json_in_place(&path, &sample_store()).unwrap();
        assert_eq!(read_key(&path).as_deref(), Some("secret-key"));
    }

    #[cfg(unix)]
    #[test]
    fn in_place_write_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        write_auth_json_in_place(&path, &sample_store()).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "in-place write must stay 0o600");
    }

    #[cfg(unix)]
    #[test]
    fn write_tightens_preexisting_world_readable_auth_json() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        std::fs::write(&path, b"{}").unwrap();
        let mut loose = std::fs::metadata(&path).unwrap().permissions();
        loose.set_mode(0o644);
        std::fs::set_permissions(&path, loose).unwrap();

        write_auth_json(&path, &sample_store()).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(
            mode & 0o777,
            0o600,
            "rewrite must tighten preexisting open perms"
        );
    }

    #[cfg(unix)]
    #[test]
    fn read_tightens_world_readable_auth_json() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        write_auth_json(&path, &sample_store()).unwrap();
        let mut loose = std::fs::metadata(&path).unwrap().permissions();
        loose.set_mode(0o644);
        std::fs::set_permissions(&path, loose).unwrap();

        let _ = read_auth_json(&path).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(
            mode & 0o777,
            0o600,
            "load must tighten open auth.json perms"
        );
    }

    /// A `StorageFull` (ENOSPC) failure on the atomic path must fall back to
    /// the in-place write so the credential still lands on disk.
    #[test]
    fn falls_back_to_in_place_on_storage_full() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        write_auth_json_with(&path, &sample_store(), fake_storage_full).unwrap();
        assert_eq!(
            read_key(&path).as_deref(),
            Some("secret-key"),
            "disk-full atomic write must fall back to a successful in-place write"
        );
    }

    /// Non-ENOSPC errors must propagate unchanged and must NOT trigger the
    /// in-place fallback (e.g. a permission error should not write the file).
    #[test]
    fn propagates_non_storage_full_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        let err = write_auth_json_with(&path, &sample_store(), fake_permission_denied).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(!path.exists(), "non-ENOSPC failure must not write the file");
    }

    /// The normal (real atomic) path still works end to end.
    #[test]
    fn atomic_write_roundtrips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        write_auth_json(&path, &sample_store()).unwrap();
        assert_eq!(read_key(&path).as_deref(), Some("secret-key"));
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_through_symlink_preserves_link_and_owner_only_mode() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real/auth.json");
        write_auth_json(&target, &AuthStore::new()).unwrap();
        let link = dir.path().join("auth.json");
        symlink("real/auth.json", &link).unwrap();
        write_auth_json(&link, &sample_store()).unwrap();
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(read_key(&target).as_deref(), Some("secret-key"));
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn corrupt_backup_does_not_rename_non_json_io_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        std::fs::create_dir(&path).unwrap();
        assert!(backup_corrupt_auth_file(&path).is_none());
        assert!(path.is_dir());
    }

    /// On a failed atomic write, the `TmpReclaim` guard must remove the temp
    /// file so no orphan accumulates. Here `auth.json` is a directory, so the
    /// `rename` fails after the temp file is written.
    #[test]
    fn atomic_write_reclaims_tmp_on_failure() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        std::fs::create_dir(&path).unwrap();

        assert!(
            write_auth_json_atomic(&path, &sample_store()).is_err(),
            "rename onto a directory must fail"
        );

        let orphans: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
            .collect();
        assert!(
            orphans.is_empty(),
            "TmpReclaim must remove the temp file on failure: {orphans:?}"
        );
    }

    /// A fallback write that truncates then fails must roll back to the prior
    /// bytes instead of leaving an empty/torn file — otherwise a second
    /// disk-full failure would destroy a previously-valid credential.
    #[test]
    fn in_place_restores_prior_bytes_on_failure() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        // Seed a valid prior credential.
        write_auth_json_in_place(&path, &sample_store()).unwrap();
        assert_eq!(read_key(&path).as_deref(), Some("secret-key"));

        let mut replacement = AuthStore::new();
        replacement.insert(
            API_KEY_SCOPE.to_owned(),
            GrokAuth {
                key: "replacement-key".to_owned(),
                auth_mode: AuthMode::ApiKey,
                ..Default::default()
            },
        );
        let err = write_auth_json_in_place_with(&path, &replacement, fake_truncate_then_fail)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::StorageFull);
        assert_eq!(
            read_key(&path).as_deref(),
            Some("secret-key"),
            "a failed in-place write must restore the prior credential, not leave an empty file"
        );
    }

    /// Rollback after a failed write must keep the file owner-only (0o600).
    #[cfg(unix)]
    #[test]
    fn in_place_restore_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("auth.json");
        write_auth_json_in_place(&path, &sample_store()).unwrap();
        let _ = write_auth_json_in_place_with(&path, &sample_store(), fake_truncate_then_fail);
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "restored file must stay 0o600");
    }
}
