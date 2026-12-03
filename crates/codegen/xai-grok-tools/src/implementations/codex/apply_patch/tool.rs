//! `ApplyPatchTool` — Tool trait implementation for the codex apply-patch format.
//!
//! Wires the pure-library patch engine (parser + apply) through `AsyncFileSystem`
//! for all I/O and emits `FileWritten` notifications.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use crate::computer::types::AsyncFileSystem;
use crate::notification::types::FileWritten;

use crate::types::output::{ApplyPatchFileResult, ApplyPatchOutput};
use crate::types::requirements::Expr;
#[allow(unused_imports)]
use crate::types::resources::{Cwd, FileSystem, NotificationHandle, SharedResources};
use crate::types::tool::{ToolKind, ToolNamespace};

use super::errors::ParseError;
use super::parser::{self, Hunk};
use super::{apply, errors::ApplyPatchError};

// ─── Description ─────────────────────────────────────────────────────

/// Tool description derived from the codex `apply_patch_tool_instructions.md`.
const DESCRIPTION: &str = r#"Use this tool to edit files.
Your patch language is a stripped‑down, file‑oriented diff format designed to be easy to parse and safe to apply. You can think of it as a high‑level envelope:

*** Begin Patch
[ one or more file sections ]
*** End Patch

Within that envelope, you get a sequence of file operations.
You MUST include a header to specify the action you are taking.
Each operation starts with one of three headers:

*** Add File: <path> - create a new file. Every following line is a + line (the initial contents).
*** Delete File: <path> - remove an existing file. No hunks follow this header.
*** Update File: <path> - patch an existing file in place (optionally with a rename).

May be immediately followed by *** Move to: <new path> if you want to rename the file.
Then one or more “hunks”, each introduced by @@ (optionally followed by a hunk header).
Within a hunk each line starts with:
+ for inserted text,
- for removed text, or
  (a space) for unchanged context.

For instructions on [context_before] and [context_after]:
- By default, show 3 lines of code immediately above and 3 lines immediately below each change. If a change is within 3 lines of a previous change, do NOT duplicate the first change’s [context_after] lines in the second change’s [context_before] lines.
- If 3 lines of context is insufficient to uniquely identify the snippet of code within the file, use the @@ operator to indicate the class or function to which the snippet belongs. For instance, we might have:
@@ class BaseClass
[3 lines of pre-context]
- [old_code]
+ [new_code]
[3 lines of post-context]

- If a code block is repeated so many times in a class or function such that even a single `@@` statement and 3 lines of context cannot uniquely identify the snippet of code, you can use multiple `@@` statements to jump to the right context. For instance:

@@ class BaseClass
@@ 	 def method():
[3 lines of pre-context]
- [old_code]
+ [new_code]
[3 lines of post-context]

The full grammar definition is below:
Patch := Begin { FileOp } End
Begin := "*** Begin Patch" NEWLINE
End := "*** End Patch" NEWLINE
FileOp := AddFile | DeleteFile | UpdateFile
AddFile := "*** Add File: " path NEWLINE { "+" line NEWLINE }
DeleteFile := "*** Delete File: " path NEWLINE
UpdateFile := "*** Update File: " path NEWLINE [ MoveTo ] { Hunk }
MoveTo := "*** Move to: " newPath NEWLINE
Hunk := "@@" [ header ] NEWLINE { HunkLine } [ "*** End of File" NEWLINE ]
HunkLine := (" " | "-" | "+") text NEWLINE

A full patch can combine several operations:

*** Begin Patch
*** Add File: hello.txt
+Hello world
*** Update File: src/app.py
*** Move to: src/main.py
@@ def greet():
-print("Hi")
+print("Hello, world!")
*** Delete File: obsolete.txt
*** End Patch

It is important to remember:

- Every patch MUST start with *** Begin Patch and end with *** End Patch, including delete-only patches
- You must include a header with your intended action (Add/Delete/Update)
- You must prefix new lines with `+` even when creating a new file
"#;

// ─── Input ───────────────────────────────────────────────────────────

/// Input for the `apply_patch` tool.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ApplyPatchInput {
    /// The patch text in codex patch format.
    pub patch: String,
}

// ─── Tool ────────────────────────────────────────────────────────────

/// ApplyPatch tool — applies multi-file patches in the codex patch format.
#[derive(Debug, Default)]
pub struct ApplyPatchTool;

// ─── Internal types ──────────────────────────────────────────────────

/// A computed file change — all content determined in-memory, ready to write.
enum FileChange {
    Add {
        path: PathBuf,
        content: String,
    },
    Delete {
        path: PathBuf,
        original_content: String,
    },
    Update {
        path: PathBuf,
        original_content: String,
        new_content: String,
    },
    Move {
        source_path: PathBuf,
        dest_path: PathBuf,
        original_content: String,
        new_content: String,
    },
}

// ─── Helpers ─────────────────────────────────────────────────────────

/// Create parent directories for a file path if they don't exist.
async fn ensure_parent_dirs(path: &std::path::Path) -> Result<(), xai_tool_runtime::ToolError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        tokio::fs::create_dir_all(parent).await.map_err(|e| {
            xai_tool_runtime::ToolError::execution(
                xai_tool_protocol::ToolId::new("apply_patch").expect("valid"),
                e.to_string(),
            )
        })?;
    }
    Ok(())
}

/// Compute all file changes in memory without writing anything.
///
/// Validates every hunk (rather than stopping at the first failure) so a
/// multi-file patch reports all bad hunks in one round trip, then appends a
/// footer stating that nothing was applied and which hunks were valid.
///
/// A hunk that touches a path an earlier hunk already changed derives from
/// that hunk's computed content (tracked in an in-memory overlay), matching
/// upstream codex's sequential-apply semantics while keeping the atomic
/// compute-then-write structure.
async fn compute_all_changes(
    cwd: &std::path::Path,
    fs: &Arc<dyn AsyncFileSystem>,
    hunks: &[Hunk],
) -> Result<Vec<FileChange>, String> {
    let mut changes = Vec::new();
    let mut valid_paths: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    // Content each path would hold after the hunks so far (`None` = deleted).
    let mut overlay: HashMap<PathBuf, Option<String>> = HashMap::new();

    for hunk in hunks {
        match hunk {
            Hunk::AddFile { path, contents } => {
                let resolved = cwd.join(path);
                valid_paths.push(path.display().to_string());
                overlay.insert(resolved.clone(), Some(contents.clone()));
                changes.push(FileChange::Add {
                    path: resolved,
                    content: contents.clone(),
                });
            }
            Hunk::DeleteFile { path } => {
                let resolved = cwd.join(path);
                match read_current(&overlay, fs, &resolved, false).await {
                    Ok(original_content) => {
                        valid_paths.push(path.display().to_string());
                        overlay.insert(resolved.clone(), None);
                        changes.push(FileChange::Delete {
                            path: resolved,
                            original_content,
                        });
                    }
                    Err(e) => {
                        errors.push(format!("Failed to read file: {}, {e}", resolved.display()));
                    }
                }
            }
            Hunk::UpdateFile {
                path,
                move_path,
                chunks,
            } => {
                let resolved = cwd.join(path);
                let original_content = match read_current(&overlay, fs, &resolved, true).await {
                    Ok(c) => c,
                    Err(e) => {
                        errors.push(format!(
                            "Failed to read file to update: {}, {e}",
                            resolved.display()
                        ));
                        continue;
                    }
                };

                match apply::derive_new_contents(&original_content, &resolved, chunks) {
                    Ok(new_content) => {
                        valid_paths.push(path.display().to_string());
                        if let Some(dest) = move_path {
                            let resolved_dest = cwd.join(dest);
                            // A dangling destination link may resolve to a file
                            // created by an earlier hunk during the write phase.
                            // Do not follow it when its target cannot be checked now.
                            if std::fs::symlink_metadata(&resolved_dest)
                                .is_ok_and(|metadata| metadata.file_type().is_symlink())
                                && dunce::canonicalize(&resolved_dest).is_err()
                            {
                                errors.push(format!(
                                    "Cannot move to an unresolved symbolic link: {}",
                                    resolved_dest.display()
                                ));
                                valid_paths.pop();
                                continue;
                            }
                            if crate::util::lock_path::lock_path_for_path(&resolved, cwd)
                                == crate::util::lock_path::lock_path_for_path(&resolved_dest, cwd)
                            {
                                errors.push(format!(
                                    "Cannot move {} to the same file: {}",
                                    resolved.display(),
                                    resolved_dest.display()
                                ));
                                valid_paths.pop();
                                continue;
                            }
                            overlay.insert(resolved.clone(), None);
                            overlay.insert(resolved_dest.clone(), Some(new_content.clone()));
                            changes.push(FileChange::Move {
                                source_path: resolved,
                                dest_path: resolved_dest,
                                original_content,
                                new_content,
                            });
                        } else {
                            overlay.insert(resolved.clone(), Some(new_content.clone()));
                            changes.push(FileChange::Update {
                                path: resolved,
                                original_content,
                                new_content,
                            });
                        }
                    }
                    Err(e) => {
                        errors.push(match e {
                            ApplyPatchError::ComputeReplacements(msg) => msg,
                            other => other.to_string(),
                        });
                    }
                }
            }
        }
    }

    if errors.is_empty() {
        return Ok(changes);
    }
    Err(build_failure_message(errors, &valid_paths, hunks.len()))
}

/// Read a path as the hunks so far would leave it: computed overlay content
/// first, the real filesystem otherwise.
async fn read_current(
    overlay: &HashMap<PathBuf, Option<String>>,
    fs: &Arc<dyn AsyncFileSystem>,
    path: &std::path::Path,
    require_utf8: bool,
) -> Result<String, String> {
    match overlay.get(path) {
        Some(Some(content)) => Ok(content.clone()),
        Some(None) => Err("file was deleted by an earlier hunk in this patch".to_string()),
        None => read_file_as_string(fs, path, require_utf8).await,
    }
}

/// Join per-hunk failures and append the patch-level status footer.
fn build_failure_message(
    errors: Vec<String>,
    valid_paths: &[String],
    total_hunks: usize,
) -> String {
    let mut msg = errors.join("\n\n");
    msg.push_str(
        "\n\nNo changes were applied to any file: apply_patch validates the entire patch before writing anything.",
    );
    if total_hunks > 1 {
        let _ = write!(
            msg,
            " {} of {total_hunks} hunks were valid",
            valid_paths.len()
        );
        if !valid_paths.is_empty() {
            const MAX_LISTED: usize = 8;
            let mut list = valid_paths
                .iter()
                .take(MAX_LISTED)
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            if valid_paths.len() > MAX_LISTED {
                let _ = write!(list, ", … {} more", valid_paths.len() - MAX_LISTED);
            }
            let _ = write!(msg, " ({list})");
        }
        msg.push('.');
    }
    msg.push_str(" Re-read the failing file(s) and re-send the corrected patch.");
    msg
}

/// Read a file via AsyncFileSystem and convert to String.
async fn read_file_as_string(
    fs: &Arc<dyn AsyncFileSystem>,
    path: &std::path::Path,
    require_utf8: bool,
) -> Result<String, String> {
    let bytes = fs.read_file(path).await.map_err(|e| format!("{e}"))?;
    if require_utf8 {
        String::from_utf8(bytes).map_err(|_| "file is not valid UTF-8".to_owned())
    } else {
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Build the codex-style summary string.
fn build_summary(results: &[ApplyPatchFileResult]) -> String {
    let mut out = String::from("Success. Updated the following files:\n");
    for r in results {
        let prefix = match r.action.as_str() {
            "added" => "A",
            "deleted" => "D",
            "moved" => "M",
            _ => "M", // "modified"
        };
        let _ = writeln!(out, "{prefix} {}", r.path.display());
    }
    out
}

// ─── Tests ───────────────────────────────────────────────────────────

impl crate::types::tool_metadata::ToolMetadata for ApplyPatchTool {
    fn kind(&self) -> ToolKind {
        ToolKind::Edit
    }

    fn tool_namespace(&self) -> ToolNamespace {
        ToolNamespace::Codex
    }

    fn description_template(&self) -> &str {
        DESCRIPTION
    }

    fn emitted_notifications(&self) -> &'static [&'static str] {
        &["FileWritten"]
    }

    fn requires_expr(&self) -> Expr<crate::types::requirements::ToolRequirement> {
        Expr::True
    }
}

impl xai_tool_runtime::Tool for ApplyPatchTool {
    type Args = ApplyPatchInput;
    type Output = ApplyPatchOutput;

    fn id(&self) -> xai_tool_protocol::ToolId {
        xai_tool_protocol::ToolId::new("apply_patch").expect("valid tool id")
    }

    fn description(
        &self,
        _ctx: &::xai_tool_runtime::ListToolsContext,
    ) -> xai_tool_types::ToolDescription {
        xai_tool_types::ToolDescription::new(
            "apply_patch",
            crate::types::tool_metadata::ToolMetadata::sanitized_description_template(self),
        )
    }

    fn capabilities(&self) -> xai_tool_protocol::ToolCapabilities {
        xai_tool_protocol::ToolCapabilities {
            is_read_only: false,
            tool_scope: Some(xai_tool_protocol::ToolScope::Write),
            ..Default::default()
        }
    }

    #[tracing::instrument(name = "tool.apply_patch", skip_all)]
    async fn run(
        &self,
        ctx: xai_tool_runtime::ToolCallContext,
        input: ApplyPatchInput,
    ) -> Result<ApplyPatchOutput, xai_tool_runtime::ToolError> {
        use crate::types::tool_metadata::shared_resources;
        let resources = shared_resources(&ctx)?;

        let plan_file = ctx.extensions.get::<crate::types::resources::PlanFile>();
        let (cwd, mut fs, notification_handle);
        {
            cwd = crate::types::tool_metadata::resolve_cwd(&ctx, &resources).await?;
            let res = resources.lock().await;
            fs = res.require::<FileSystem>()?.0.clone();
            notification_handle = res.require::<NotificationHandle>()?.0.clone();
        }
        let tool_call_id = ctx.call_id.as_str().to_owned();

        // ── Phase 1: Parse ───────────────────────────────────────
        let mut parsed = match parser::parse_patch(&input.patch) {
            Ok(p) => p,
            Err(e) => {
                let msg = match &e {
                    ParseError::InvalidPatchError(m) => format!("Invalid patch: {m}"),
                    ParseError::InvalidHunkError {
                        message,
                        line_number,
                    } => format!("Invalid patch hunk on line {line_number}: {message}"),
                };
                return Ok(ApplyPatchOutput::ParseError(msg));
            }
        };

        if parsed.hunks.is_empty() {
            return Ok(ApplyPatchOutput::EmptyPatch(
                "No files were modified.".to_string(),
            ));
        }

        if let Some(plan) = &plan_file {
            for hunk in &mut parsed.hunks {
                let path = match hunk {
                    Hunk::AddFile { path, .. }
                    | Hunk::UpdateFile {
                        path,
                        move_path: None,
                        ..
                    } => path,
                    Hunk::DeleteFile { .. }
                    | Hunk::UpdateFile {
                        move_path: Some(_), ..
                    } => {
                        return Ok(ApplyPatchOutput::ApplicationError(
                            "Only plan-file additions and updates are permitted.".to_owned(),
                        ));
                    }
                };
                if let Err(error) = plan.check_path(&cwd.join(&*path)) {
                    return Ok(ApplyPatchOutput::ApplicationError(format!(
                        "Invalid plan file target: {error}"
                    )));
                }
                *path = plan.path().to_path_buf();
            }
            fs = plan.filesystem();
        }

        // ── Phase 2: Compute all changes in memory (no writes yet) ───
        let changes = match compute_all_changes(&cwd, &fs, &parsed.hunks).await {
            Ok(c) => c,
            Err(msg) => return Ok(ApplyPatchOutput::ApplicationError(msg)),
        };

        // ── Phase 3: Apply all changes (write to filesystem) ─────
        let mut file_results = Vec::new();

        for change in &changes {
            match change {
                FileChange::Add { path, content } => {
                    // Create parent directories if needed.
                    if plan_file.is_none() {
                        ensure_parent_dirs(path).await?;
                    }
                    fs.write_file(path, content.as_bytes()).await.map_err(|e| {
                        xai_tool_runtime::ToolError::execution(
                            xai_tool_protocol::ToolId::new("apply_patch").expect("valid"),
                            e.to_string(),
                        )
                    })?;

                    notification_handle.send_file_written(FileWritten {
                        tool_call_id: tool_call_id.clone(),
                        absolute_path: path.clone(),
                        content: content.clone(),
                        previous_content: None,
                        is_new_file: true,
                    });

                    file_results.push(ApplyPatchFileResult {
                        path: path.clone(),
                        action: "added".to_string(),
                        old_text: None,
                        new_text: content.clone(),
                        move_to: None,
                    });
                }
                FileChange::Delete {
                    path,
                    original_content,
                } => {
                    fs.delete_file(path).await.map_err(|e| {
                        xai_tool_runtime::ToolError::execution(
                            xai_tool_protocol::ToolId::new("apply_patch").expect("valid"),
                            e.to_string(),
                        )
                    })?;

                    notification_handle.send_file_written(FileWritten {
                        tool_call_id: tool_call_id.clone(),
                        absolute_path: path.clone(),
                        content: String::new(),
                        previous_content: Some(original_content.clone()),
                        is_new_file: false,
                    });

                    file_results.push(ApplyPatchFileResult {
                        path: path.clone(),
                        action: "deleted".to_string(),
                        old_text: Some(original_content.clone()),
                        new_text: String::new(),
                        move_to: None,
                    });
                }
                FileChange::Update {
                    path,
                    original_content,
                    new_content,
                } => {
                    fs.write_file(path, new_content.as_bytes())
                        .await
                        .map_err(|e| {
                            xai_tool_runtime::ToolError::execution(
                                xai_tool_protocol::ToolId::new("apply_patch").expect("valid"),
                                e.to_string(),
                            )
                        })?;

                    notification_handle.send_file_written(FileWritten {
                        tool_call_id: tool_call_id.clone(),
                        absolute_path: path.clone(),
                        content: new_content.clone(),
                        previous_content: Some(original_content.clone()),
                        is_new_file: false,
                    });

                    file_results.push(ApplyPatchFileResult {
                        path: path.clone(),
                        action: "modified".to_string(),
                        old_text: Some(original_content.clone()),
                        new_text: new_content.clone(),
                        move_to: None,
                    });
                }
                FileChange::Move {
                    source_path,
                    dest_path,
                    original_content,
                    new_content,
                } => {
                    // Create parent dirs for destination.
                    ensure_parent_dirs(dest_path).await?;
                    fs.write_file(dest_path, new_content.as_bytes())
                        .await
                        .map_err(|e| {
                            xai_tool_runtime::ToolError::execution(
                                xai_tool_protocol::ToolId::new("apply_patch").expect("valid"),
                                e.to_string(),
                            )
                        })?;
                    // Notify destination immediately after writing it so that if deleting
                    // `source_path` fails, `dest_path` is still attributed as an agent write
                    // rather than orphaned as an `External` edit.
                    notification_handle.send_file_written(FileWritten {
                        tool_call_id: tool_call_id.clone(),
                        absolute_path: dest_path.clone(),
                        content: new_content.clone(),
                        previous_content: None,
                        is_new_file: true,
                    });

                    fs.delete_file(source_path).await.map_err(|e| {
                        xai_tool_runtime::ToolError::execution(
                            xai_tool_protocol::ToolId::new("apply_patch").expect("valid"),
                            e.to_string(),
                        )
                    })?;

                    // Notify source (deleted).
                    notification_handle.send_file_written(FileWritten {
                        tool_call_id: tool_call_id.clone(),
                        absolute_path: source_path.clone(),
                        content: String::new(),
                        previous_content: Some(original_content.clone()),
                        is_new_file: false,
                    });

                    file_results.push(ApplyPatchFileResult {
                        path: source_path.clone(),
                        action: "moved".to_string(),
                        old_text: Some(original_content.clone()),
                        new_text: new_content.clone(),
                        move_to: Some(dest_path.clone()),
                    });
                }
            }
        }

        // ── Phase 4: Build summary ───────────────────────────────
        let tool_output_for_prompt = build_summary(&file_results);

        Ok(ApplyPatchOutput::Success {
            files: file_results,
            tool_output_for_prompt,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::computer::local::LocalFs;
    use crate::notification::types::ToolNotificationHandle;
    use crate::types::resources::Resources;
    use crate::types::tool_metadata::test_ctx;
    use tempfile::TempDir;

    /// Set up Resources with real filesystem for tests.
    fn test_resources(cwd: &std::path::Path) -> Resources {
        let mut resources = Resources::new();
        resources.insert(Cwd(cwd.to_path_buf()));
        resources.insert(FileSystem(Arc::new(LocalFs)));
        resources.insert(NotificationHandle(ToolNotificationHandle::noop()));
        resources
    }

    /// Build a runtime `ToolCallContext` with the given shared resources.
    fn make_input(patch: &str) -> ApplyPatchInput {
        ApplyPatchInput {
            patch: patch.to_string(),
        }
    }

    fn wrap_patch(body: &str) -> String {
        format!("*** Begin Patch\n{body}\n*** End Patch")
    }

    // ── Add file ─────────────────────────────────────────────────

    #[tokio::test]
    async fn add_file_creates_with_correct_content() {
        let tmp = TempDir::new().unwrap();
        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch("*** Add File: new.txt\n+hello\n+world");
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::Success {
                files,
                tool_output_for_prompt,
            } => {
                assert_eq!(files.len(), 1);
                assert_eq!(files[0].action, "added");
                assert!(tool_output_for_prompt.contains("A "));
                let content = std::fs::read_to_string(tmp.path().join("new.txt")).unwrap();
                assert_eq!(content, "hello\nworld\n");
            }
            other => panic!("Expected Success, got: {other:?}"),
        }
    }

    // ── Delete file ──────────────────────────────────────────────

    #[tokio::test]
    async fn delete_file_removes_file() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("del.txt"), "content").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch("*** Delete File: del.txt");
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::Success {
                files,
                tool_output_for_prompt,
            } => {
                assert_eq!(files.len(), 1);
                assert_eq!(files[0].action, "deleted");
                assert!(tool_output_for_prompt.contains("D "));
                assert!(!tmp.path().join("del.txt").exists());
            }
            other => panic!("Expected Success, got: {other:?}"),
        }
    }

    // ── Update file ──────────────────────────────────────────────

    #[tokio::test]
    async fn update_file_modifies_content() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("update.txt"), "foo\nbar\n").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch("*** Update File: update.txt\n@@\n foo\n-bar\n+baz");
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::Success {
                files,
                tool_output_for_prompt,
            } => {
                assert_eq!(files.len(), 1);
                assert_eq!(files[0].action, "modified");
                assert!(tool_output_for_prompt.contains("M "));
                let content = std::fs::read_to_string(tmp.path().join("update.txt")).unwrap();
                assert_eq!(content, "foo\nbaz\n");
            }
            other => panic!("Expected Success, got: {other:?}"),
        }
    }

    // ── Move file ────────────────────────────────────────────────

    #[tokio::test]
    async fn move_file_renames_and_modifies() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("src.txt"), "line\n").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch("*** Update File: src.txt\n*** Move to: dst.txt\n@@\n-line\n+line2");
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::Success { files, .. } => {
                assert_eq!(files.len(), 1);
                assert_eq!(files[0].action, "moved");
                assert_eq!(files[0].move_to, Some(tmp.path().join("dst.txt")));
                assert!(!tmp.path().join("src.txt").exists());
                let content = std::fs::read_to_string(tmp.path().join("dst.txt")).unwrap();
                assert_eq!(content, "line2\n");
            }
            other => panic!("Expected Success, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn move_to_same_file_rejects_all_hunks() {
        let tmp = TempDir::new().unwrap();
        std::fs::create_dir(tmp.path().join("dir")).unwrap();
        for destination in ["a.txt", "./a.txt", "dir/../a.txt"] {
            std::fs::write(tmp.path().join("a.txt"), "old\n").unwrap();
            std::fs::write(tmp.path().join("good.txt"), "before\n").unwrap();
            let patch = wrap_patch(&format!(
                "*** Update File: good.txt\n@@\n-before\n+after\n\
                 *** Update File: a.txt\n*** Move to: {destination}\n@@\n-old\n+new"
            ));
            let result = xai_tool_runtime::Tool::run(
                &ApplyPatchTool,
                test_ctx(test_resources(tmp.path()).into_shared()),
                make_input(&patch),
            )
            .await
            .unwrap();
            assert!(
                matches!(result, ApplyPatchOutput::ApplicationError(ref msg) if msg.contains("same file")),
                "{result:?}"
            );
            assert_eq!(std::fs::read(tmp.path().join("a.txt")).unwrap(), b"old\n");
            assert_eq!(
                std::fs::read(tmp.path().join("good.txt")).unwrap(),
                b"before\n"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn move_to_symlink_alias_is_rejected() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("a.txt"), "old\n").unwrap();
        std::os::unix::fs::symlink("a.txt", tmp.path().join("alias.txt")).unwrap();
        let patch = wrap_patch("*** Update File: a.txt\n*** Move to: alias.txt\n@@\n-old\n+new");
        let result = xai_tool_runtime::Tool::run(
            &ApplyPatchTool,
            test_ctx(test_resources(tmp.path()).into_shared()),
            make_input(&patch),
        )
        .await
        .unwrap();
        assert!(
            matches!(result, ApplyPatchOutput::ApplicationError(ref msg) if msg.contains("same file")),
            "{result:?}"
        );
        assert_eq!(std::fs::read(tmp.path().join("a.txt")).unwrap(), b"old\n");
        assert_eq!(
            std::fs::read(tmp.path().join("alias.txt")).unwrap(),
            b"old\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn move_to_dangling_alias_of_added_file_rejects_all_hunks() {
        let tmp = TempDir::new().unwrap();
        std::os::unix::fs::symlink("a.txt", tmp.path().join("alias.txt")).unwrap();
        let patch = wrap_patch(
            "*** Add File: a.txt\n+old\n\
             *** Update File: a.txt\n*** Move to: alias.txt\n@@\n-old\n+new",
        );
        let result = xai_tool_runtime::Tool::run(
            &ApplyPatchTool,
            test_ctx(test_resources(tmp.path()).into_shared()),
            make_input(&patch),
        )
        .await
        .unwrap();
        assert!(
            matches!(result, ApplyPatchOutput::ApplicationError(_)),
            "{result:?}"
        );
        assert!(!tmp.path().join("a.txt").exists());
        assert!(
            std::fs::symlink_metadata(tmp.path().join("alias.txt"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[tokio::test]
    async fn update_rejects_non_utf8_without_applying_other_hunks() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("good.txt"), "before\n").unwrap();
        let invalid = b"\xff\nhello\n";
        std::fs::write(tmp.path().join("invalid.txt"), invalid).unwrap();
        let patch = wrap_patch(
            "*** Update File: good.txt\n@@\n-before\n+after\n\
             *** Update File: invalid.txt\n@@\n-hello\n+HELLO",
        );
        let result = xai_tool_runtime::Tool::run(
            &ApplyPatchTool,
            test_ctx(test_resources(tmp.path()).into_shared()),
            make_input(&patch),
        )
        .await
        .unwrap();
        assert!(
            matches!(result, ApplyPatchOutput::ApplicationError(ref msg) if msg.contains("UTF-8")),
            "{result:?}"
        );
        assert_eq!(
            std::fs::read(tmp.path().join("invalid.txt")).unwrap(),
            invalid
        );
        assert_eq!(
            std::fs::read(tmp.path().join("good.txt")).unwrap(),
            b"before\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn plan_capability_restricts_patch_targets_and_symlink_swaps() {
        let tmp = TempDir::new().unwrap();
        let cwd = dunce::canonicalize(tmp.path()).unwrap();
        let plan_path = cwd.join("plan.md");
        let outside = cwd.join("outside.txt");
        std::fs::write(&outside, "outside\n").unwrap();
        let plan = LocalFs.open_plan_file(&plan_path).await.unwrap();
        let shared = test_resources(&cwd).into_shared();
        let mut ctx = test_ctx(shared.clone());
        ctx.extensions.insert(plan.clone());
        let result = xai_tool_runtime::Tool::run(
            &ApplyPatchTool,
            ctx,
            make_input(&wrap_patch("*** Add File: plan.md\n+one")),
        )
        .await
        .unwrap();
        assert!(matches!(result, ApplyPatchOutput::Success { .. }));
        let mut ctx = test_ctx(shared.clone());
        ctx.extensions.insert(plan.clone());
        let result = xai_tool_runtime::Tool::run(
            &ApplyPatchTool,
            ctx,
            make_input(&wrap_patch("*** Update File: plan.md\n@@\n-one\n+two")),
        )
        .await
        .unwrap();
        assert!(matches!(result, ApplyPatchOutput::Success { .. }));
        assert_eq!(std::fs::read(&plan_path).unwrap(), b"two\n");

        let mut ctx = test_ctx(shared.clone());
        ctx.extensions.insert(plan.clone());
        let result = xai_tool_runtime::Tool::run(
            &ApplyPatchTool,
            ctx,
            make_input(&wrap_patch(
                "*** Update File: outside.txt\n@@\n-outside\n+changed",
            )),
        )
        .await
        .unwrap();
        assert!(matches!(result, ApplyPatchOutput::ApplicationError(_)));
        std::fs::remove_file(&plan_path).unwrap();
        std::os::unix::fs::symlink(&outside, &plan_path).unwrap();
        let mut ctx = test_ctx(shared);
        ctx.extensions.insert(plan);
        let result = xai_tool_runtime::Tool::run(
            &ApplyPatchTool,
            ctx,
            make_input(&wrap_patch("*** Add File: plan.md\n+changed")),
        )
        .await;
        assert!(result.is_err() || matches!(result, Ok(ApplyPatchOutput::ApplicationError(_))));
        assert_eq!(std::fs::read(&outside).unwrap(), b"outside\n");
    }

    // ── Multiple files in one patch ──────────────────────────────

    #[tokio::test]
    async fn multiple_files_in_one_patch() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("existing.txt"), "old\n").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch(
            "*** Add File: a.txt\n+aaa\n\
             *** Add File: b.txt\n+bbb",
        );
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::Success {
                files,
                tool_output_for_prompt,
            } => {
                assert_eq!(files.len(), 2);
                assert!(tool_output_for_prompt.contains("A "));
                assert_eq!(
                    std::fs::read_to_string(tmp.path().join("a.txt")).unwrap(),
                    "aaa\n"
                );
                assert_eq!(
                    std::fs::read_to_string(tmp.path().join("b.txt")).unwrap(),
                    "bbb\n"
                );
            }
            other => panic!("Expected Success, got: {other:?}"),
        }
    }

    // ── Parse error ──────────────────────────────────────────────

    #[tokio::test]
    async fn parse_error_returns_no_changes() {
        let tmp = TempDir::new().unwrap();
        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let result = xai_tool_runtime::Tool::run(
            &tool,
            test_ctx(shared.clone()),
            make_input("not a valid patch"),
        )
        .await
        .unwrap();

        match result {
            ApplyPatchOutput::ParseError(msg) => {
                assert!(msg.contains("Invalid patch"));
            }
            other => panic!("Expected ParseError, got: {other:?}"),
        }
    }

    // ── Application error ────────────────────────────────────────

    #[tokio::test]
    async fn application_error_on_missing_lines() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("file.txt"), "actual\n").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch("*** Update File: file.txt\n@@\n-nonexistent\n+replacement");
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::ApplicationError(msg) => {
                assert!(msg.contains("Failed to find expected lines"));
                assert!(msg.contains("No changes were applied to any file"), "{msg}");
            }
            other => panic!("Expected ApplicationError, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn multi_hunk_failure_is_atomic_and_reports_valid_hunks() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("good.txt"), "old\n").unwrap();
        std::fs::write(tmp.path().join("bad.txt"), "actual\n").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch(
            "*** Update File: good.txt\n@@\n-old\n+new\n\
             *** Update File: bad.txt\n@@\n-nonexistent\n+replacement",
        );
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::ApplicationError(msg) => {
                assert!(msg.contains("Failed to find expected lines"), "{msg}");
                assert!(msg.contains("1 of 2 hunks were valid (good.txt)"), "{msg}");
                assert!(msg.contains("No changes were applied to any file"), "{msg}");
            }
            other => panic!("Expected ApplicationError, got: {other:?}"),
        }
        // Atomic: the valid hunk must not have been written.
        assert_eq!(
            std::fs::read_to_string(tmp.path().join("good.txt")).unwrap(),
            "old\n"
        );
    }

    #[tokio::test]
    async fn multiple_failing_hunks_are_reported_together() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("bad1.txt"), "one\n").unwrap();
        std::fs::write(tmp.path().join("bad2.txt"), "two\n").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch(
            "*** Update File: bad1.txt\n@@\n-missing1\n+x\n\
             *** Update File: bad2.txt\n@@\n-missing2\n+y",
        );
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::ApplicationError(msg) => {
                assert!(msg.contains("bad1.txt"), "{msg}");
                assert!(msg.contains("bad2.txt"), "{msg}");
                assert!(msg.contains("0 of 2 hunks were valid"), "{msg}");
            }
            other => panic!("Expected ApplicationError, got: {other:?}"),
        }
    }

    // ── Repeated paths within one patch ──────────────────────────

    #[tokio::test]
    async fn two_update_hunks_same_file_chain_changes() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("f.txt"), "a\nb\nc\n").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch(
            "*** Update File: f.txt\n@@\n-a\n+A\n\
             *** Update File: f.txt\n@@\n-c\n+C",
        );
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::Success { .. } => {
                // Both hunks must survive — the second derives from the
                // first's computed content, not the on-disk original.
                assert_eq!(
                    std::fs::read_to_string(tmp.path().join("f.txt")).unwrap(),
                    "A\nb\nC\n"
                );
            }
            other => panic!("Expected Success, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn add_then_update_same_file_uses_added_content() {
        let tmp = TempDir::new().unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch(
            "*** Add File: f.txt\n+hello\n\
             *** Update File: f.txt\n@@\n-hello\n+world",
        );
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::Success { .. } => {
                assert_eq!(
                    std::fs::read_to_string(tmp.path().join("f.txt")).unwrap(),
                    "world\n"
                );
            }
            other => panic!("Expected Success, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn update_then_move_chains_through_move() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("f.txt"), "one\ntwo\n").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch(
            "*** Update File: f.txt\n@@\n-one\n+ONE\n\
             *** Update File: f.txt\n*** Move to: g.txt\n@@\n-two\n+TWO",
        );
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::Success { .. } => {
                assert!(!tmp.path().join("f.txt").exists());
                assert_eq!(
                    std::fs::read_to_string(tmp.path().join("g.txt")).unwrap(),
                    "ONE\nTWO\n"
                );
            }
            other => panic!("Expected Success, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn update_after_delete_same_file_errors_atomically() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("f.txt"), "x\n").unwrap();

        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = wrap_patch(
            "*** Delete File: f.txt\n\
             *** Update File: f.txt\n@@\n-x\n+y",
        );
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(&patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::ApplicationError(msg) => {
                assert!(msg.contains("deleted by an earlier hunk"), "{msg}");
                assert!(msg.contains("No changes were applied to any file"), "{msg}");
            }
            other => panic!("Expected ApplicationError, got: {other:?}"),
        }
        // Atomic: the valid delete hunk must not have been executed.
        assert_eq!(
            std::fs::read_to_string(tmp.path().join("f.txt")).unwrap(),
            "x\n"
        );
    }

    // ── Empty patch ──────────────────────────────────────────────

    #[tokio::test]
    async fn empty_patch_returns_empty_patch_output() {
        let tmp = TempDir::new().unwrap();
        let tool = ApplyPatchTool;
        let resources = test_resources(tmp.path());
        let shared = resources.into_shared();

        let patch = "*** Begin Patch\n*** End Patch";
        let result =
            xai_tool_runtime::Tool::run(&tool, test_ctx(shared.clone()), make_input(patch))
                .await
                .unwrap();

        match result {
            ApplyPatchOutput::EmptyPatch(msg) => {
                assert!(msg.contains("No files were modified"));
            }
            other => panic!("Expected EmptyPatch, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn inv_sec_19_move_emits_dest_file_written_even_if_source_delete_fails() {
        use crate::computer::types::{AsyncFileSystem, ComputerError};
        use crate::notification::types::ToolNotification;

        struct FailDeleteFs;

        #[async_trait::async_trait]
        impl AsyncFileSystem for FailDeleteFs {
            async fn read_file(&self, path: &std::path::Path) -> Result<Vec<u8>, ComputerError> {
                LocalFs.read_file(path).await
            }

            async fn write_file(
                &self,
                path: &std::path::Path,
                data: &[u8],
            ) -> Result<(), ComputerError> {
                LocalFs.write_file(path, data).await
            }

            async fn delete_file(&self, path: &std::path::Path) -> Result<(), ComputerError> {
                Err(ComputerError::IOError(
                    format!("simulated delete failure for {}", path.display()),
                    Some(std::io::ErrorKind::PermissionDenied),
                ))
            }

            async fn file_exists(&self, path: &std::path::Path) -> Result<bool, ComputerError> {
                LocalFs.file_exists(path).await
            }
        }

        let tmp = TempDir::new().unwrap();
        let src = tmp.path().join("src.txt");
        let dst = tmp.path().join("dst.txt");
        std::fs::write(&src, "hello\n").unwrap();

        let (notif_handle, mut notif_rx) = ToolNotificationHandle::channel();
        let mut resources = Resources::new();
        resources.insert(Cwd(tmp.path().to_path_buf()));
        resources.insert(FileSystem(Arc::new(FailDeleteFs)));
        resources.insert(NotificationHandle(notif_handle));
        let shared = resources.into_shared();

        let patch =
            wrap_patch("*** Update File: src.txt\n*** Move to: dst.txt\n@@\n-hello\n+moved");
        let err =
            xai_tool_runtime::Tool::run(&ApplyPatchTool, test_ctx(shared), make_input(&patch))
                .await
                .expect_err("move must return error when delete_file fails");
        assert!(
            err.to_string().contains("simulated delete failure"),
            "unexpected error: {err}"
        );

        // Destination was written on disk AND its FileWritten notification must have been emitted
        // before delete_file failed, preventing hunk tracker from classifying dst.txt as External.
        assert_eq!(std::fs::read_to_string(&dst).unwrap(), "moved\n");
        let mut saw_dst_written = false;
        while let Ok(notif) = notif_rx.try_recv() {
            if let ToolNotification::FileWritten(fw) = notif
                && fw.absolute_path == dst
            {
                assert_eq!(fw.content, "moved\n");
                saw_dst_written = true;
            }
        }
        assert!(
            saw_dst_written,
            "expected FileWritten notification for destination before source delete failure"
        );
    }
}
