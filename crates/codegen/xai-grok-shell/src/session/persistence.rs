use chrono::{DateTime, Utc};
use std::borrow::Cow;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::config::StorageMode;

use crate::remote::RemoteSync;

use crate::sampling::Client as OaiCompatClient;
use crate::sampling::ConversationItem;
use crate::session::export::ExportedMetadata;
use xai_grok_workspace::session::file_state::RewindPoint;

use crate::session::signals::SessionSignals;
use crate::session::storage::relocation::{RelocationError, RelocationView};
use crate::session::storage::{JsonlStorageAdapter, StorageAdapter};
use crate::session::visibility::ClassifiedSessionKind;
use crate::tools::todo::TodoState;
use crate::util::grok_home::grok_home;
use agent_client_protocol as acp;
use xai_acp_lib::AcpAgentGatewaySender as GatewaySender;
use xai_grok_sampling_types::{ModelProvider, ReasoningEffort};

use crate::extensions::notification::{
    DISK_FULL_ERROR_TYPE, DISK_FULL_USER_MESSAGE, RetryState,
    SessionNotification as XaiSessionNotification, SessionUpdate as XaiSessionUpdate,
};
use crate::session::info::Info;
use tokio::sync::{mpsc, watch};

/// Current chat history format version.
/// - Version 0: Legacy ChatRequestMessage format (default for old sessions)
/// - Version 1: ConversationItem format (used for new sessions)
pub const CHAT_FORMAT_VERSION: u8 = 1;

/// Maximum Unicode scalars in a session title (`/rename`, dashboard editor,
/// and the `x.ai/session/rename` ext boundary). Counted after control-strip
/// and trim.
pub const MAX_TITLE_SCALARS: usize = 100;

/// UTF-8 byte ceiling before we bother stripping controls. 4 bytes/scalar
/// plus slack so a handful of C0 bytes that will be stripped don't trip a
/// false reject; anything larger is already over the scalar cap.
pub const MAX_TITLE_BYTES: usize = MAX_TITLE_SCALARS * 4 + 64;

/// C0/C1 plus the bidi/format overrides the dashboard rename editor
/// already rejects. Shared by persist-drop and display-FFFD so the
/// character class cannot drift.
#[inline]
pub fn is_forbidden_title_char(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
        )
}

/// Drop C0/C1 and bidi/format controls, then trim. The ext boundary, pull
/// hydrate, and pager ingest share this so a title cannot carry terminal
/// escapes or RTL overrides into `display_name` / `summary.json`.
///
/// Already-clean input is borrowed (trim is a subslice); only a title
/// that actually contains forbidden chars allocates.
pub fn sanitize_rename_title(title: &str) -> Cow<'_, str> {
    if title.chars().any(is_forbidden_title_char) {
        let mut cleaned: String = title
            .chars()
            .filter(|c| !is_forbidden_title_char(*c))
            .collect();
        let trimmed = cleaned.trim();
        if trimmed.len() != cleaned.len() {
            cleaned = trimmed.to_string();
        }
        Cow::Owned(cleaned)
    } else {
        Cow::Borrowed(title.trim())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidatedRenameTitle {
    Manual(String),
    ResetToAuto,
}

/// Applies the shared `x.ai/session/rename` title boundary.
pub fn validate_rename_title(
    title: &str,
    reset_to_auto: bool,
) -> Result<ValidatedRenameTitle, acp::Error> {
    if reset_to_auto {
        if !sanitize_rename_title(title).is_empty() {
            return Err(
                acp::Error::invalid_request().data("title must be empty when resetToAuto is set")
            );
        }
        return Ok(ValidatedRenameTitle::ResetToAuto);
    }
    if title.len() > MAX_TITLE_BYTES {
        return Err(acp::Error::invalid_request().data("title too large"));
    }
    let title = sanitize_rename_title(title).into_owned();
    if title.is_empty() {
        return Err(acp::Error::invalid_request().data("title must not be blank"));
    }
    if title.chars().count() > MAX_TITLE_SCALARS {
        return Err(acp::Error::invalid_request().data(format!(
            "title too long (max {MAX_TITLE_SCALARS} characters after removing control characters)"
        )));
    }
    Ok(ValidatedRenameTitle::Manual(title))
}

/// Sanitize then cap. `None` when the result is blank.
/// Overlong titles are truncated (ingest/pull defense); the ext rename path rejects instead.
pub fn sanitize_and_cap_title(title: &str) -> Option<String> {
    let cleaned = sanitize_rename_title(title);
    if cleaned.is_empty() {
        return None;
    }
    if cleaned.chars().count() <= MAX_TITLE_SCALARS {
        Some(cleaned.into_owned())
    } else {
        Some(cleaned.chars().take(MAX_TITLE_SCALARS).collect())
    }
}

#[derive(Debug, Clone)]
pub struct PersistenceContentChunk {
    content_chunks: Vec<acp::ContentBlock>,
}

impl PersistenceContentChunk {
    pub(crate) fn new(content_chunks: Vec<acp::ContentBlock>) -> Self {
        Self { content_chunks }
    }
}

/// Mirrors generated titles to the session registry after local persistence succeeds.
#[derive(Clone)]
pub(crate) struct RegistryGeneratedTitleSync {
    pub client: crate::agent::session_registry_client::SessionRegistryClient,
    pub suppress_for_zdr: bool,
}

use crate::session::storage::SessionUpdate;
use serde::{Deserialize, Serialize};

// /btw side question persistence types

/// A single /btw side question entry persisted to `btw_history.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BtwEntry {
    /// Unique ID for this side question.
    pub btw_session_id: String,
    /// The parent session ID.
    pub parent_session_id: String,
    /// When the question was asked.
    pub asked_at: DateTime<Utc>,
    /// The user's question.
    pub question: String,
    /// The model's response (empty if failed).
    pub answer: String,
    /// Model used.
    pub model: String,
    /// Whether the request succeeded.
    pub success: bool,
    /// Error message if failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Model-call attempts made (1 = no retry). Entries written before this
    /// field existed deserialize as 1.
    #[serde(default = "default_btw_attempts")]
    pub attempts: u32,
}

fn default_btw_attempts() -> u32 {
    1
}

// Local feedback persistence types

/// A feedback entry persisted to `~/.opengrok/sessions/.../feedback.jsonl`.
///
/// Uses a tagged enum so different feedback types are self-describing in the
/// JSONL file (currently only `UserFeedback`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LocalFeedbackEntry {
    /// Regular user feedback (spontaneous or solicited via heuristics)
    UserFeedback(UserFeedbackEntry),
}

/// A user feedback entry (thumbs, stars, text, or dismiss).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserFeedbackEntry {
    pub submitted_at: DateTime<Utc>,
    pub session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn_number: Option<i64>,
    /// Whether this was a response to a server-initiated FeedbackRequest
    pub solicited: bool,
    /// The feedback request ID (only set for solicited feedback)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// True if the user dismissed the feedback request without responding
    #[serde(default, skip_serializing_if = "is_false")]
    pub dismissed: bool,
    /// The full submission payload (omitted when dismissed)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub submission: Option<prod_mc_cli_chat_proxy_types::feedback_types::FeedbackSubmission>,
}

/// Helper for `#[serde(skip_serializing_if)]` on bool fields.
pub(crate) fn is_false(v: &bool) -> bool {
    !v
}

#[cfg(test)]
mod feedback_tests {
    use super::*;
    use prod_mc_cli_chat_proxy_types::feedback_types::{
        ClientType, FeedbackSubmission, FeedbackType, RatingType,
    };

    fn make_submission(thumbs_up: bool) -> FeedbackSubmission {
        FeedbackSubmission {
            session_id: "session-abc".into(),
            user_id: None,
            client_type: ClientType::Tui,
            feedback_type: if thumbs_up {
                FeedbackType::Rating
            } else {
                FeedbackType::RatingWithText
            },
            turn_number: Some(7),
            rating_type: Some(RatingType::Thumbs),
            rating_value: Some(if thumbs_up { 1 } else { -1 }),
            feedback_text: if thumbs_up {
                None
            } else {
                Some("could be better".into())
            },
            model_id: Some("grok-3-fast".into()),
            resolved_model_id: Some("grok-4.5".into()),
            reasoning_effort: Some("high".into()),
            ..Default::default()
        }
    }

    #[test]
    fn test_user_feedback_spontaneous_roundtrip() {
        let entry = LocalFeedbackEntry::UserFeedback(UserFeedbackEntry {
            submitted_at: chrono::Utc::now(),
            session_id: "session-abc".into(),
            turn_number: Some(7),
            solicited: false,
            request_id: None,
            dismissed: false,
            submission: Some(make_submission(true)),
        });

        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains(r#""type":"user_feedback""#));
        assert!(!json.contains("dismissed")); // skip_serializing_if = is_false
        assert!(!json.contains("requestId")); // skip_serializing_if = Option::is_none

        let parsed: LocalFeedbackEntry = serde_json::from_str(&json).unwrap();
        let LocalFeedbackEntry::UserFeedback(ref uf) = parsed;
        assert!(!uf.solicited);
        assert!(!uf.dismissed);
        assert!(uf.submission.is_some());
        assert_eq!(uf.session_id, "session-abc");
    }

    #[test]
    fn test_user_feedback_solicited_roundtrip() {
        let entry = LocalFeedbackEntry::UserFeedback(UserFeedbackEntry {
            submitted_at: chrono::Utc::now(),
            session_id: "session-abc".into(),
            turn_number: Some(14),
            solicited: true,
            request_id: Some("req-123".into()),
            dismissed: false,
            submission: Some(make_submission(false)),
        });

        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains(r#""requestId":"req-123""#));
        assert!(json.contains(r#""solicited":true"#));

        let parsed: LocalFeedbackEntry = serde_json::from_str(&json).unwrap();
        let LocalFeedbackEntry::UserFeedback(ref uf) = parsed;
        assert!(uf.solicited);
        assert_eq!(uf.request_id.as_deref(), Some("req-123"));
        let sub = uf.submission.as_ref().unwrap();
        assert_eq!(sub.feedback_text.as_deref(), Some("could be better"));
    }

    #[test]
    fn test_user_feedback_dismiss_roundtrip() {
        let entry = LocalFeedbackEntry::UserFeedback(UserFeedbackEntry {
            submitted_at: chrono::Utc::now(),
            session_id: "session-abc".into(),
            turn_number: None,
            solicited: true,
            request_id: Some("req-456".into()),
            dismissed: true,
            submission: None,
        });

        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains(r#""dismissed":true"#));
        assert!(!json.contains("submission")); // skip_serializing_if = Option::is_none

        let parsed: LocalFeedbackEntry = serde_json::from_str(&json).unwrap();
        let LocalFeedbackEntry::UserFeedback(ref uf) = parsed;
        assert!(uf.dismissed);
        assert!(uf.submission.is_none());
    }

    #[test]
    fn test_feedback_jsonl_multi_line_roundtrip() {
        // Simulate multiple entries written to a JSONL file
        let entries = vec![
            LocalFeedbackEntry::UserFeedback(UserFeedbackEntry {
                submitted_at: chrono::Utc::now(),
                session_id: "s1".into(),
                turn_number: Some(1),
                solicited: false,
                request_id: None,
                dismissed: false,
                submission: Some(make_submission(true)),
            }),
            LocalFeedbackEntry::UserFeedback(UserFeedbackEntry {
                submitted_at: chrono::Utc::now(),
                session_id: "s1".into(),
                turn_number: None,
                solicited: true,
                request_id: Some("req-1".into()),
                dismissed: true,
                submission: None,
            }),
        ];

        // Serialize to JSONL
        let mut jsonl = String::new();
        for entry in &entries {
            let line = serde_json::to_string(entry).unwrap();
            jsonl.push_str(&line);
            jsonl.push('\n');
        }

        // Deserialize each line
        let parsed: Vec<LocalFeedbackEntry> = jsonl
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        assert_eq!(parsed.len(), 2);
        assert!(matches!(parsed[0], LocalFeedbackEntry::UserFeedback(_)));
        assert!(matches!(parsed[1], LocalFeedbackEntry::UserFeedback(_)));

        // Verify the dismiss entry
        let LocalFeedbackEntry::UserFeedback(ref uf) = parsed[1];
        assert!(uf.dismissed);
        assert!(uf.solicited);
    }
}

#[derive(Debug, Clone)]
pub struct CopiedSessionFile {
    pub name: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct SessionStateCopy {
    pub files: Vec<CopiedSessionFile>,
}

#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum PersistenceMsg {
    /// A session update (ACP update or xAI extension update)
    Update(SessionUpdate),
    AppendUpdateDurablyAndAck {
        update: SessionUpdate,
        respond_to:
            tokio::sync::oneshot::Sender<Result<(), crate::session::storage::AppendUpdateError>>,
    },
    ContentChunk(PersistenceContentChunk),
    Chat(ConversationItem),
    AppendCwdSwitchAndAck {
        item: ConversationItem,
        respond_to: tokio::sync::oneshot::Sender<
            Result<xai_chat_state::StrictAppendAck, xai_chat_state::StrictAppendError>,
        >,
    },
    /// Replace the entire chat history (used for compaction)
    ReplaceChatHistory(Vec<ConversationItem>),
    /// Destructive image-strip rewrite: back up the on-disk history first,
    /// and only rewrite if the backup landed: recoverability gates the
    /// destruction. Acks the combined disk outcome.
    ReplaceChatHistoryForStripAndAck {
        messages: Vec<ConversationItem>,
        respond_to: tokio::sync::oneshot::Sender<io::Result<()>>,
    },
    CurrentModel {
        model_id: acp::ModelId,
        /// Provider contract for this model. This is persisted as a sticky
        /// boundary bit so xAI-only exports cannot resume after Codex content
        /// has entered the session.
        provider: ModelProvider,
        /// The active agent, persisted so session resume doesn't depend on the mutable model catalog.
        agent: PersistedAgent,
        reasoning_effort: Option<Option<ReasoningEffort>>,
        context_window: Option<Option<std::num::NonZeroU64>>,
        /// When present, model identity and provider transport are committed
        /// in the same summary patch so cold resume cannot observe a torn pair.
        resolved_tool_policy: Option<crate::session::tool_surface::ResolvedToolPolicy>,
    },
    /// Persist the model compaction contract captured at turn start. Unlike
    /// `CurrentModel`, this remains the previous turn's contract if the user
    /// switches models and closes the app before sampling again.
    PreviousTurnModel(crate::session::compaction_config::PreviousModelInfo),
    /// Observe provider use without changing the parent session's active
    /// model. Codex-backed subagents use this to close and persist the parent
    /// tree's cumulative xAI export boundary.
    ObserveProvider(ModelProvider),
    /// Close the export boundary for an external agent and acknowledge only
    /// after its marker has been written. Callers must abort on any error.
    CloseXaiExportAndAck {
        respond_to: tokio::sync::oneshot::Sender<io::Result<()>>,
    },
    /// Bind an idle Codex-backed title client's existing OAuth resolver after
    /// a session that started logged out adopts its first identity. This is
    /// runtime-only state; model and endpoint selection stay unchanged.
    RefreshCodexSummaryAuth {
        bearer_resolver: xai_grok_sampler::SharedBearerResolver,
    },
    PlanState(TodoState),
    /// Plan mode lifecycle state to persist
    PlanModeState(crate::session::plan_mode::PlanModeSnapshot),
    /// A rewind point to persist
    RewindPoint(RewindPoint),
    /// Truncate rewind points from a specific prompt index (inclusive).
    /// Syncs the persisted file with the in-memory FileStateTracker after rewind.
    TruncateRewindPoints {
        from_index: usize,
    },
    /// Merge rewind points at indices >= `target_index` into the previous point
    /// (read-modify-write on disk, after a ConversationOnly rewind). Disk is
    /// authoritative, so a partial in-memory tracker can't truncate history.
    MergeRewindPointsFrom {
        target_index: usize,
    },
    /// Collection ID for telemetry tracing
    CollectionId(String),
    /// Monotonic telemetry turn counter and optional request_id for trace metadata/filenames.
    /// This is the "next turn" value (i.e., after increment).
    NextTraceTurn {
        next_trace_turn: u64,
        request_id: Option<String>,
    },
    Signals(SessionSignals),
    UsageTurn {
        turn_number: u32,
        live: crate::session::usage_file::UsageSummary,
    },
    AnnouncementState(crate::session::announcement_state::AnnouncementState),
    GoalModeState(crate::session::goal_tracker::GoalOrchestration),
    DeleteGoalModeState {
        respond_to: tokio::sync::oneshot::Sender<io::Result<()>>,
    },
    WorkflowRunState(crate::session::workflow::store::WorkflowRunManifest),
    WorkflowRunStateAndAck {
        manifest: crate::session::workflow::store::WorkflowRunManifest,
        respond_to: tokio::sync::oneshot::Sender<io::Result<()>>,
    },
    DeleteWorkflowRunState(String),
    /// Persist a local feedback entry (user feedback)
    Feedback(LocalFeedbackEntry),
    /// Persist a /btw side question entry
    Btw(BtwEntry),
    /// Persist updated HEAD commit and branch to summary.
    GitHead {
        commit: Option<String>,
        branch: Option<String>,
    },
    /// Persist a compaction checkpoint file to `compaction_checkpoints/{id}.json`.
    CompactionCheckpoint(crate::extensions::notification::CompactionCheckpointFile),
    /// Persist a compaction request+response artifact to
    /// `compaction_requests/{request_id}.json`. Used for offline prompt
    /// iteration — captures the exact ConversationItem list sent to the
    /// compaction model plus the summary it returned (or the final error).
    /// The file rides on the post-turn session archive to cloud storage automatically;
    /// no separate upload path is needed.
    CompactionRequest(crate::extensions::notification::CompactionRequestFile),
    /// Persist a recap request+response artifact to
    /// `recap_requests/{request_id}.json`. Same GCS ride-along as
    /// compaction requests; enables offline recap prompt / garble replay.
    RecapRequest(crate::extensions::notification::RecapRequestFile),
    /// Persist a compaction segment (`Segments` mode).
    CompactionSegment(crate::extensions::notification::CompactionSegmentFile),
    /// Generated session title from background LLM task.
    /// Routed back through the persistence channel so the storage write
    /// stays sequential with other summary.json mutations.
    GeneratedTitle(String),
    RegenerateTitle(String),
    LastRecap(Option<String>),
    /// Manual `/rename` title. Rides this FIFO channel so the resulting
    /// `SetTitle` cannot race a `GeneratedTitle` `SetTitle` out-of-band.
    ManualTitleRenamed(String),
    /// `/rename --auto`: reset [`crate::session::summary::SummaryGenerator`]
    /// so the next content chunk regenerates. Storage is already cleared by
    /// the ext handler; remote stores stay untouched until the fresh auto
    /// title is adopted.
    ResetTitleToAuto,
    /// Per-turn dashboard summary as `(text, prompt_id)`; replaces (`Some`)
    /// or clears (`None`, on conversation rewind) the previous one in
    /// `summary.json`.
    LastTurnSummary(Option<(String, String)>),
    /// Enable remote writeback for a session created `Local` before remote
    /// settings resolved (non-blocking startup); backfills its local history.
    UpgradeToWriteback {
        auth_manager: Arc<crate::auth::AuthManager>,
    },
    Flush,
    /// Flush all pending writes, then signal the caller once the flush is complete.
    /// Unlike `Flush` (fire-and-forget), this is a **sync barrier**: the caller's
    /// oneshot only resolves after `flush_pending()` finishes writing to disk.
    FlushAndAck {
        respond_to: tokio::sync::oneshot::Sender<io::Result<()>>,
    },
    ProbeWritable {
        respond_to: tokio::sync::oneshot::Sender<io::Result<()>>,
    },
    /// Flush all pending writes, then copy the current session directory contents and return
    /// the in-memory snapshot to the caller (who can tar.gz + upload to GCS, etc.).
    CopyFile {
        one_shot: tokio::sync::oneshot::Sender<anyhow::Result<SessionStateCopy>>,
    },
}

pub use xai_grok_shared::session::session_dir;

type RelocationResult<T> = crate::session::storage::relocation::Result<T>;
type SummaryReader = fn(&Path) -> RelocationResult<Summary>;

fn storage_view(sessions_root: &Path) -> RelocationResult<RelocationView> {
    RelocationView::load_for_sessions_root(sessions_root)
}

/// Check if a session exists locally under the given cwd.
///
/// This is the correct check for the `-r` resume path: a session is only
/// "already local" if it lives under the **same** cwd as the current invocation.
/// A session stored under a different cwd does NOT satisfy this check — the
/// caller must still run the remote restore into the requested cwd.
pub fn session_exists_for_cwd(session_id: &str, cwd: &str) -> bool {
    let sessions_root = crate::util::grok_home::grok_home().join("sessions");
    session_exists_for_cwd_in_root(session_id, cwd, &sessions_root)
}

/// A directory is a resumable session only if it has a `summary.json`; this
/// skips `images/`-only stubs that would otherwise hijack `--resume`. Used by
/// the resume/restore resolution path; `find_session_dir_by_id` intentionally
/// stays dir-only for non-resume compatibility.
fn is_persisted_session_dir(session_path: &Path) -> bool {
    session_path.join("summary.json").is_file()
}

/// Inner implementation of `session_exists_for_cwd` with an injectable root.
/// Separated for deterministic tempdir-based tests.
fn session_exists_for_cwd_in_root(session_id: &str, cwd: &str, sessions_root: &Path) -> bool {
    let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
    let session_path = sessions_root.join(&encoded).join(session_id);
    is_persisted_session_dir(&session_path)
}

/// Find the local child session id that was previously restored from `remote_session_id`
/// in the given `cwd`.
///
/// When a remote session is restored, a new local child is created with
/// `summary.parent_session_id == remote_session_id`.  On a second
/// `open-grok -r <remote_id>` in the same cwd, this function returns the already-restored
/// child so no duplicate restore is performed.
///
/// If multiple children match (e.g., from pre-fix duplicate restores), the
/// most recently used one is returned.  Selection is fully deterministic:
/// 1. Newest `updated_at` timestamp in `summary.json`
/// 2. Newest session directory mtime as a tie-breaker (catches equal timestamps)
/// 3. Lexicographically largest session id as the final stable tie-breaker
///
/// Returns `Some(local_child_id)` when at least one matching child is found.
/// Returns `None` when no child with `parent_session_id == remote_session_id` exists.
pub fn find_local_child_for_remote(remote_session_id: &str, cwd: &str) -> Option<String> {
    let sessions_root = crate::util::grok_home::grok_home().join("sessions");
    find_local_child_for_remote_in_root(remote_session_id, cwd, &sessions_root)
}

/// Resolve a session ID to one that is available locally under `cwd`.
///
/// Checks in order:
///   1. `session_id` exists directly under `cwd` → returns it as-is.
///   2. A previously restored child of `session_id` exists → returns the child ID.
///   3. Neither found → returns `None` (caller should restore from remote).
pub fn resolve_local_session(session_id: &str, cwd: &str) -> Option<String> {
    if session_exists_for_cwd(session_id, cwd) {
        return Some(session_id.to_string());
    }
    find_local_child_for_remote(session_id, cwd)
}

// Repo-wide session resolution (for worktree resume)

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LocalSessionResolutionKind {
    ExactCwd,
    RestoredChildInExactCwd,
    SameRepoDifferentCwd,
    RestoredChildInSameRepoDifferentCwd,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ResolvedLocalSession {
    pub session_id: String,
    pub cwd: String,
    pub resolution_kind: LocalSessionResolutionKind,
}

/// Resolve a session across multiple candidate cwds for worktree resume.
///
/// The first cwd in `candidate_cwds` should be the exact current cwd so it
/// gets priority. For each candidate, checks both direct session existence
/// and previously-restored children.
///
/// Returns `None` when no local match exists in any candidate.
pub(crate) fn resolve_local_session_for_repo(
    session_id: &str,
    candidate_cwds: &[&str],
) -> Option<ResolvedLocalSession> {
    let sessions_root = crate::util::grok_home::grok_home().join("sessions");
    resolve_local_session_for_repo_in_root(session_id, candidate_cwds, &sessions_root)
}

pub(crate) fn resolve_local_session_for_repo_in_root(
    session_id: &str,
    candidate_cwds: &[&str],
    sessions_root: &Path,
) -> Option<ResolvedLocalSession> {
    for (i, &cwd) in candidate_cwds.iter().enumerate() {
        let is_exact = i == 0;

        if session_exists_for_cwd_in_root(session_id, cwd, sessions_root) {
            return Some(ResolvedLocalSession {
                session_id: session_id.to_owned(),
                cwd: cwd.to_owned(),
                resolution_kind: if is_exact {
                    LocalSessionResolutionKind::ExactCwd
                } else {
                    LocalSessionResolutionKind::SameRepoDifferentCwd
                },
            });
        }

        if let Some(child_id) = find_local_child_for_remote_in_root(session_id, cwd, sessions_root)
        {
            return Some(ResolvedLocalSession {
                session_id: child_id,
                cwd: cwd.to_owned(),
                resolution_kind: if is_exact {
                    LocalSessionResolutionKind::RestoredChildInExactCwd
                } else {
                    LocalSessionResolutionKind::RestoredChildInSameRepoDifferentCwd
                },
            });
        }
    }
    None
}
fn find_local_child_for_remote_in_root(
    remote_session_id: &str,
    cwd: &str,
    sessions_root: &Path,
) -> Option<String> {
    let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
    let cwd_dir = sessions_root.join(&encoded);
    if !cwd_dir.exists() {
        return None;
    }

    // Collect all matching children.  Multiple can exist when a user ran
    // `open-grok -r <remote_id>` before this fix was deployed.
    // Tuple: (updated_at, dir_mtime_nanos, session_id) — all sorted descending.
    let mut candidates: Vec<(String, u128, String)> = Vec::new();

    let entries = std::fs::read_dir(&cwd_dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let summary_path = path.join("summary.json");
        if !summary_path.exists() {
            continue;
        }
        // Parse minimum fields without deserializing the full Summary,
        // so we don't fail on missing/extra fields from older/newer formats.
        if let Ok(raw) = std::fs::read_to_string(&summary_path)
            && let Ok(partial) = serde_json::from_str::<serde_json::Value>(&raw)
            && partial.get("parent_session_id").and_then(|v| v.as_str()) == Some(remote_session_id)
            && let Some(session_id) = path.file_name().and_then(|n| n.to_str())
        {
            let updated_at = partial
                .get("updated_at")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            // Directory mtime as a tie-breaker for equal updated_at values.
            let dir_mtime = std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .map(|t| {
                    t.duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0)
                })
                .unwrap_or(0);
            candidates.push((updated_at, dir_mtime, session_id.to_string()));
        }
    }

    // Sort descending by all three keys for full determinism.
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2)));
    candidates.into_iter().next().map(|(_, _, id)| id)
}

/// Check if a session exists locally by session ID.
/// Searches across ALL cwd directories under `~/.opengrok/sessions/`.
///
/// Use `session_exists_for_cwd` instead when the target cwd is known
/// (e.g., the `-r` resume path) to avoid false-positive matches.
/// Find a session by ID across **all** CWD directories under `~/.opengrok/sessions/`.
///
/// Unlike [`resolve_local_session`] which only checks a single CWD,
/// this scans every encoded-CWD subdirectory. Returns the decoded CWD path
/// that contains the session, or `None` if not found anywhere.
///
/// This is used by the pager's `--resume` to find sessions that were created
/// in a different CWD (e.g., a worktree) than the one the user is currently in.
pub fn resolve_local_session_any_cwd(session_id: &str) -> Option<String> {
    resolve_local_session_any_cwd_result(session_id)
        .ok()
        .flatten()
}

/// Resolve across workspaces while preserving incomplete-scan and relocation errors.
/// Callers deciding whether to restore remotely must not treat an error as a miss.
pub fn resolve_local_session_any_cwd_result(session_id: &str) -> io::Result<Option<String>> {
    resolve_local_session_any_cwd_in_root(session_id, &grok_home().join("sessions"))
        .map_err(io::Error::other)
}

fn resolve_local_session_any_cwd_in_root(
    session_id: &str,
    sessions_root: &Path,
) -> Result<Option<String>, crate::session::storage::relocation::RelocationError> {
    let Some(session_path) = storage_view(sessions_root)?.find_persisted_session_dir(session_id)?
    else {
        return Ok(None);
    };
    Ok(session_path
        .parent()
        .and_then(crate::util::grok_home::decode_cwd_from_dirname))
}

/// Scan all CWD directories for a session and return its directory path.
pub fn find_session_dir_by_id(session_id: &str) -> Option<PathBuf> {
    find_any_session_dir_by_id_result(session_id).ok().flatten()
}

pub(crate) fn find_persisted_session_dir_by_id_result(
    session_id: &str,
) -> io::Result<Option<PathBuf>> {
    find_persisted_session_dir_by_id_in_root_result(session_id, &grok_home().join("sessions"))
}

pub(crate) fn find_persisted_session_dir_by_id_in_root_result(
    session_id: &str,
    sessions_root: &Path,
) -> io::Result<Option<PathBuf>> {
    storage_view(sessions_root)
        .and_then(|view| view.find_persisted_session_dir(session_id))
        .map_err(io::Error::other)
}

pub(crate) fn find_any_session_dir_by_id_result(session_id: &str) -> io::Result<Option<PathBuf>> {
    storage_view(&grok_home().join("sessions"))
        .and_then(|view| view.find_any_session_dir(session_id))
        .map_err(io::Error::other)
}

#[cfg(test)]
fn session_exists_in_root(session_id: &str, sessions_root: &Path) -> bool {
    find_persisted_session_dir_by_id_in_root_result(session_id, sessions_root)
        .is_ok_and(|path| path.is_some())
}

pub(crate) fn title_is_manual_in_dir(session_dir: &Path) -> bool {
    read_summary_from_dir(session_dir).is_ok_and(|summary| summary.title_is_manual)
}

/// Find and read a session summary given only its ID (scans all CWD directories).
pub(crate) fn find_summary_by_session_id(session_id: &str) -> Option<Summary> {
    find_summary_by_session_id_in_root(session_id, &grok_home().join("sessions"))
}

/// Inner implementation with injectable root for testing.
pub(crate) fn find_summary_by_session_id_in_root(
    session_id: &str,
    sessions_root: &Path,
) -> Option<Summary> {
    let path = storage_view(sessions_root)
        .ok()?
        .find_persisted_session_dir(session_id)
        .ok()
        .flatten()?;
    read_summary_from_dir(&path).ok()
}

fn read_summary_from_dir(session_dir: &Path) -> RelocationResult<Summary> {
    let path = session_dir.join("summary.json");
    let bytes = std::fs::read(&path).map_err(|error| RelocationError::Io {
        operation: "read",
        path: path.clone(),
        source: error,
    })?;
    serde_json::from_slice(&bytes).map_err(|source| RelocationError::Json { path, source })
}

/// Dir index plus on-demand summary reads.
/// Search classifies only the FTS hits it walks.
/// Loading every `summary.json` on each query is too expensive at the ~12K-session scale already called out for recent listing.
pub(crate) struct SessionKindIndex {
    view: RelocationView,
}

impl SessionKindIndex {
    pub(crate) fn load() -> io::Result<Self> {
        Self::load_in_root(&grok_home().join("sessions"))
    }

    pub(crate) fn load_in_root(sessions_root: &Path) -> io::Result<Self> {
        Ok(Self {
            view: storage_view(sessions_root).map_err(io::Error::other)?,
        })
    }

    pub(crate) fn kind(&self, session_id: &str) -> ClassifiedSessionKind {
        match self.view.find_persisted_session_dir(session_id) {
            Ok(Some(dir)) => match read_summary_from_dir(&dir) {
                Ok(summary) if summary.is_headless() => ClassifiedSessionKind::Headless,
                Ok(_) => ClassifiedSessionKind::Interactive,
                Err(_) => ClassifiedSessionKind::Unknown,
            },
            Ok(None) | Err(_) => ClassifiedSessionKind::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecentSessionSelection {
    Interactive,
    Any,
}

impl RecentSessionSelection {
    pub fn from_headless_policy(policy: crate::session::visibility::HeadlessPolicy) -> Self {
        match policy {
            crate::session::visibility::HeadlessPolicy::Exclude => Self::Interactive,
            crate::session::visibility::HeadlessPolicy::Only
            | crate::session::visibility::HeadlessPolicy::Include => Self::Any,
        }
    }

    pub fn admits(self, summary: &Summary) -> bool {
        match self {
            Self::Interactive => !summary.is_headless(),
            Self::Any => true,
        }
    }
}

fn most_recent_local_summary_for_cwd_in_root(cwd: &str, sessions_root: &Path) -> Option<Summary> {
    most_recent_local_summary_for_cwd_in_view(
        cwd,
        &storage_view(sessions_root).ok()?,
        read_summary_from_dir,
        RecentSessionSelection::Interactive,
    )
    .ok()
    .flatten()
}

fn most_recent_local_summary_for_cwd_in_view(
    cwd: &str,
    view: &RelocationView,
    read_summary: SummaryReader,
    selection: RecentSessionSelection,
) -> RelocationResult<Option<Summary>> {
    let mut best: Option<Summary> = None;
    for session_dir in view.session_dirs(Some(cwd))? {
        let summary = match read_summary(&session_dir) {
            Ok(summary) => summary,
            Err(RelocationError::Json { .. }) => continue,
            Err(RelocationError::Io { path, source, .. }) => {
                if source.kind() != io::ErrorKind::NotFound {
                    tracing::warn!(path = %path.display(), %source, "skipping unreadable session summary");
                }
                continue;
            }
            Err(error) => return Err(error),
        };
        if summary.is_hidden() || !selection.admits(&summary) {
            continue;
        }
        if best.as_ref().is_none_or(|current| {
            let time = summary.last_active_at.unwrap_or(summary.updated_at);
            let current_time = current.last_active_at.unwrap_or(current.updated_at);
            time > current_time
                || (time == current_time && summary.info.id.0.as_ref() < current.info.id.0.as_ref())
        }) {
            best = Some(summary);
        }
    }
    Ok(best)
}

///
pub fn local_summaries_for_cwd_sync(
    cwd: &str,
    selection: RecentSessionSelection,
) -> io::Result<Vec<Summary>> {
    local_summaries_for_cwd_sync_in_root(cwd, selection, &grok_home().join("sessions"))
}

fn local_summaries_for_cwd_sync_in_root(
    cwd: &str,
    selection: RecentSessionSelection,
    sessions_root: &Path,
) -> io::Result<Vec<Summary>> {
    let view = storage_view(sessions_root).map_err(io::Error::other)?;
    let (dirs, complete) = view
        .listing_dirs_with_completeness(Some(cwd), &Default::default())
        .map_err(io::Error::other)?;
    if !complete || view.has_journals() {
        return Err(io::Error::other("local session discovery is incomplete"));
    }
    Ok(dirs
        .iter()
        .map(|dir| read_summary_from_dir(dir).map_err(io::Error::other))
        .collect::<io::Result<Vec<_>>>()?
        .into_iter()
        .filter(|summary| !summary.is_hidden() && selection.admits(summary))
        .collect())
}

///
///
pub fn resumed_session_sandbox_profile(
    session_id: Option<&str>,
    cwd: Option<&str>,
) -> Option<String> {
    resumed_session_sandbox_profile_in_root(session_id, cwd, &grok_home().join("sessions"))
}

pub fn resolve_recent_session_sandbox_profile(
    cwd: Option<&str>,
    selection: RecentSessionSelection,
) -> Option<String> {
    most_recent_local_summary_for_cwd_in_view(
        cwd?,
        &storage_view(&grok_home().join("sessions")).ok()?,
        read_summary_from_dir,
        selection,
    )
    .ok()
    .flatten()
    .and_then(|summary| summary.sandbox_profile)
}

fn resumed_session_sandbox_profile_in_root(
    session_id: Option<&str>,
    cwd: Option<&str>,
    sessions_root: &Path,
) -> Option<String> {
    if let Some(id) = session_id.filter(|s| !s.is_empty()) {
        // Direct match by id (across all cwds).
        if let Some(summary) = find_summary_by_session_id_in_root(id, sessions_root) {
            return summary.sandbox_profile;
        }
        // A remote id resumes into a local child (fresh id, `parent_session_id`
        // = remote id). Mirror the canonical resume path so the peek doesn't
        // miss the restored session's saved profile.
        if let Some(cwd) = cwd
            && let Some(child) = find_local_child_for_remote_in_root(id, cwd, sessions_root)
        {
            return find_summary_by_session_id_in_root(&child, sessions_root)
                .and_then(|s| s.sandbox_profile);
        }
        return None;
    }
    if let Some(cwd) = cwd {
        return most_recent_local_summary_for_cwd_in_root(cwd, sessions_root)
            .and_then(|s| s.sandbox_profile);
    }
    None
}

/// Owner-only and durable session dir for writers that bypass `init_session` (chat-kind, pre-init fork stamp).
/// A later occupied `init_session` will not re-sync the encoded-cwd direntry.
pub fn ensure_owner_only_session_dir(info: &Info) -> std::io::Result<PathBuf> {
    ensure_owner_only_session_dir_in(&grok_home(), info)
}

/// Inner implementation with an injectable grok home for tests.
pub(crate) fn ensure_owner_only_session_dir_in(
    grok_home: &Path,
    info: &Info,
) -> std::io::Result<PathBuf> {
    ensure_owner_only_session_dir_in_with(
        grok_home,
        info,
        crate::session::storage::sync_dir_durable,
        crate::session::storage::sync_file_durable,
    )
}

fn ensure_owner_only_session_dir_in_with(
    grok_home: &Path,
    info: &Info,
    sync_dir: impl Fn(&Path) -> std::io::Result<()>,
    sync_file: impl Fn(&std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<PathBuf> {
    let dir = session_dir_in(grok_home, info);
    crate::session::storage::create_dir_all_durable_with(
        &dir,
        |dir| {
            if let Ok(cwd_dir) =
                crate::util::grok_home::ensure_sessions_cwd_dir_in(grok_home, &info.cwd)
            {
                crate::session::storage::sync_cwd_marker_if_present_with(&cwd_dir, &sync_file)?;
            }
            crate::util::grok_home::create_dir_all_owner_only(dir)
        },
        sync_dir,
    )?;
    Ok(dir)
}

/// `session_dir` with an injectable grok home (pure path computation).
pub(crate) fn session_dir_in(grok_home: &Path, info: &Info) -> PathBuf {
    crate::util::grok_home::sessions_cwd_dir_in(grok_home, &info.cwd).join(info.id.to_string())
}

/// Atomically reserve a new root session directory against fork and other
/// session creators. Existing directories are never adopted by session/new.
pub(crate) fn reserve_new_session_dir_in(grok_home: &Path, info: &Info) -> io::Result<PathBuf> {
    let id = info.id.to_string();
    let mut components = Path::new(&id).components();
    if !matches!(components.next(), Some(std::path::Component::Normal(_)))
        || components.next().is_some()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid session ID",
        ));
    }
    let cwd_dir = crate::util::grok_home::sessions_cwd_dir_in(grok_home, &info.cwd);
    crate::session::storage::create_dir_all_durable(&cwd_dir, |_| {
        crate::util::grok_home::ensure_sessions_cwd_dir_in(grok_home, &info.cwd)?;
        crate::session::storage::sync_cwd_marker_if_present(&cwd_dir)
    })?;
    let path = cwd_dir.join(&id);
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&path)?;
    if let Err(error) = crate::session::storage::sync_dir_durable(&cwd_dir) {
        let _ = std::fs::remove_dir(&path);
        return Err(error);
    }
    Ok(path)
}

pub(crate) struct NewSessionReservation(Option<PathBuf>);

impl NewSessionReservation {
    pub(crate) fn reserve(grok_home: &Path, info: &Info) -> io::Result<Self> {
        reserve_new_session_dir_in(grok_home, info).map(|path| Self(Some(path)))
    }

    fn into_empty_dir_guard(mut self) -> EmptySessionDirGuard {
        EmptySessionDirGuard(self.0.take().expect("reservation is live"))
    }
}

impl Drop for NewSessionReservation {
    fn drop(&mut self) {
        if let Some(path) = &self.0
            && !path.join("summary.json").exists()
        {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

#[derive(Debug)]
struct EmptySessionDirGuard(PathBuf);

impl Drop for EmptySessionDirGuard {
    fn drop(&mut self) {
        // Chat sessions can persist assets here; only remove an empty directory.
        let _ = std::fs::remove_dir(&self.0);
    }
}

/// Get file path for storing a large prompt.
/// Creates the prompts subdirectory if it doesn't exist.
/// Path format: `{session_dir}/prompts/prompt_{prompt_index}.txt`
pub(crate) fn get_prompt_file_path(info: &Info, prompt_index: usize) -> PathBuf {
    get_prompt_file_path_in(&grok_home(), info, prompt_index)
}

/// Inner implementation with an injectable grok home for tests.
pub(crate) fn get_prompt_file_path_in(
    grok_home: &Path,
    info: &Info,
    prompt_index: usize,
) -> PathBuf {
    // Best-effort; failures surface on the prompt-file write itself.
    let _ = ensure_owner_only_session_dir_in(grok_home, info);
    let prompts_dir = session_dir_in(grok_home, info).join("prompts");
    let _ = crate::util::grok_home::create_dir_all_owner_only(&prompts_dir);
    prompts_dir.join(format!("prompt_{}.txt", prompt_index))
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PendingCwdSwitchReminder {
    pub cwd_generation: u64,
    pub previous_cwd: String,
    #[serde(alias = "cwd")]
    pub destination_cwd: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination_project_instructions: Option<String>,
}

/// The session's selected agent, persisted so resume doesn't re-derive it from the mutable model catalog.
#[derive(Debug, Clone)]
pub enum PersistedAgent {
    /// Rebuilt from the catalog, plugin, or on-disk source by name on restore.
    Named(String),
    /// A client-supplied definition with no other provenance to rebuild from, so its full definition is carried.
    Inline(Box<xai_grok_agent::AgentDefinition>),
}

impl PersistedAgent {
    pub(crate) fn name(&self) -> &str {
        match self {
            PersistedAgent::Named(name) => name,
            PersistedAgent::Inline(def) => &def.name,
        }
    }

    pub(crate) fn inline_definition(&self) -> Option<&xai_grok_agent::AgentDefinition> {
        match self {
            PersistedAgent::Named(_) => None,
            PersistedAgent::Inline(def) => Some(def),
        }
    }
}

impl From<&xai_grok_agent::AgentDefinition> for PersistedAgent {
    fn from(def: &xai_grok_agent::AgentDefinition) -> Self {
        if def.is_inline_profile() {
            PersistedAgent::Inline(Box::new(def.clone()))
        } else {
            PersistedAgent::Named(def.name.clone())
        }
    }
}

/// Serializes as the legacy `agent_name`/`agent_profile` summary keys; a malformed or name-mismatched profile is dropped so the pair can never load as an inconsistent selection.
#[derive(Debug, Clone, Default)]
pub struct PersistedAgentSelection {
    selected: Option<PersistedAgent>,
}

impl serde::Serialize for PersistedAgentSelection {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        match &self.selected {
            None => {}
            Some(PersistedAgent::Named(name)) => map.serialize_entry("agent_name", name)?,
            Some(PersistedAgent::Inline(def)) => {
                map.serialize_entry("agent_name", &def.name)?;
                map.serialize_entry("agent_profile", &def.to_json_value())?;
            }
        }
        map.end()
    }
}

impl<'de> serde::Deserialize<'de> for PersistedAgentSelection {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            #[serde(default)]
            agent_name: Option<String>,
            #[serde(default)]
            agent_profile: Option<serde_json::Value>,
        }
        let raw = Raw::deserialize(deserializer)?;
        let selected = match raw.agent_name {
            None => None,
            Some(name) => {
                let inline = raw
                    .agent_profile
                    .and_then(|value| xai_grok_agent::AgentDefinition::from_json(&value).ok())
                    .filter(|def| def.name == name)
                    .map(|def| PersistedAgent::Inline(Box::new(def)));
                Some(inline.unwrap_or(PersistedAgent::Named(name)))
            }
        };
        Ok(PersistedAgentSelection { selected })
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Summary {
    pub info: Info,
    /// Monotonic generation of the authoritative cwd in `info.cwd`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cwd_generation: u64,
    /// Cwd immediately preceding the current generation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_cwd: Option<String>,
    /// Reminder staged for exactly-once append during relocation completion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_cwd_switch_reminder: Option<PendingCwdSwitchReminder>,
    /// Latest switch generation reflected in `num_chat_messages` bookkeeping.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cwd_switch_bookkeeping_generation: u64,
    pub session_summary: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub num_messages: usize,
    #[serde(default)]
    pub num_chat_messages: usize,
    pub current_model_id: acp::ModelId,
    /// Effective tool presentation and transport pinned for this session.
    /// Legacy summaries omit it and re-resolve from model metadata + Settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_tool_policy: Option<crate::session::tool_surface::ResolvedToolPolicy>,
    /// Compaction contract used by the most recently started model turn.
    /// Restored so live Codex `comp_hash` changes are detected after resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_turn_model: Option<crate::session::compaction_config::PreviousModelInfo>,
    /// Once true, this session has carried Codex-backed content. The flag is
    /// monotonic and prevents cumulative session data from later being sent
    /// to xAI-only persistence, relay, feedback, or trace services.
    #[serde(default, skip_serializing_if = "is_false")]
    pub ever_used_codex: bool,
    /// Parent session ID if this session was forked from another session
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<String>,
    /// Timestamp when this session was forked (only set for forked sessions)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_at: Option<DateTime<Utc>>,
    /// Collection ID for telemetry trace uploads (one per session)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collection_id: Option<String>,
    /// Next telemetry trace turn id (monotonic, persisted).
    /// Used to generate unique turn ids for telemetry metadata/filenames even across rewinds.
    #[serde(default)]
    pub next_trace_turn: u64,
    /// Chat history format version:
    /// - 0 (default): Legacy ChatRequestMessage format
    /// - 1: ConversationItem format
    #[serde(default)]
    pub chat_format_version: u8,
    /// Stable display path for forked sessions.
    ///
    /// When set, the system prompt's `Workspace Path` and prompt metadata
    /// paths show this value instead of the real worktree/overlay path
    /// (`info.cwd`). Persisted so the override survives session
    /// restore/reload without the caller needing to resend it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_display_cwd: Option<String>,
    /// What created this session: `"fork"`, `"subagent"`, `"subagent_fork"`, etc.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_kind: Option<String>,
    /// How the session's initial context was bootstrapped: `"new"` or `"forked"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork_context_source: Option<String>,
    /// The parent prompt/turn ID that triggered this fork.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork_parent_prompt_id: Option<String>,
    /// Number of conversation items inherited from the parent session.
    /// During compaction, items below this index are preserved as-is
    /// (the "inherited prefix"). Only items after this boundary are
    /// summarized. `None` means no inherited prefix (non-forked session).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inherited_prefix_len: Option<usize>,
    /// Visibility override. None = default for `session_kind`, Some = explicit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden: Option<bool>,
    /// The original workspace directory this worktree session was spawned from.
    /// Used by clients to group worktree sessions under their source workspace
    /// regardless of the worktree's actual `cwd`. Only set when
    /// `session_kind == "worktree"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_workspace_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_root_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub git_remotes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// Absolute path to the `.opengrok` directory, used by reconstruction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grok_home: Option<String>,
    /// When the session last had content added (user or model messages).
    /// Only advanced locally by `append_update` / `append_chat_message`;
    /// never touched by remote registry operations or metadata-only writes.
    /// `None` for sessions created before this field was added.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_active_at: Option<DateTime<Utc>>,
    /// LLM-generated session title persisted separately from `session_summary`.
    /// When present, this is preferred for display over `session_summary`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_title: Option<String>,
    /// True when `generated_title` was set by a manual `/rename` (vs auto LLM
    /// title). Manual titles render inline in the prompt's top border on
    /// resume.
    #[serde(default, skip_serializing_if = "is_false")]
    pub title_is_manual: bool,
    /// Human-readable label for the worktree directory (e.g. "nuke-v-tables").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_label: Option<String>,
    /// The agent active when the session was last saved, persisted so resume doesn't re-derive it from the mutable model catalog.
    #[serde(flatten)]
    pub agent: PersistedAgentSelection,
    /// Persisted so a resumed session is restored to the same profile instead of silently falling back to the config default.
    /// A fallback would break commands that worked before (a stricter profile denies filesystem/network the session relied on).
    /// `None` for sessions created before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(
        default,
        rename = "context_window",
        alias = "context_window_selection",
        skip_serializing_if = "Option::is_none"
    )]
    pub context_window_selection: Option<std::num::NonZeroU64>,
    /// Ultra-short summary of the most recent successful turn, shown as the
    /// dashboard row's secondary line (via the roster for non-attached
    /// clients). Displayed until replaced by the next successful turn (or
    /// cleared by a conversation rewind).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_turn_summary: Option<String>,
    /// Prompt id of the turn `last_turn_summary` describes (provenance).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_turn_summary_prompt_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_recap: Option<String>,
    /// Stable prompt-cache identity for this session. Providers that key
    /// server-side prefix caching on a session id (Codex `prompt_cache_key`
    /// and session-affinity headers; xAI `x-grok-session-id` fallback) reuse
    /// this value across process restarts. Fresh sessions pin their own id;
    /// verbatim same-model forks inherit the source's identity so resume can
    /// still *try* to hit the warmed cache. A server TTL miss after idle is
    /// expected; changing the key on resume would guarantee a miss.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_affinity_id: Option<String>,
}

/// Current `grok_home` as a UTF-8 string, or `None` if the path isn't valid UTF-8.
pub(crate) fn grok_home_string() -> Option<String> {
    crate::util::grok_home::grok_home()
        .to_str()
        .map(String::from)
}

pub fn default_model_id() -> acp::ModelId {
    acp::ModelId::new(crate::models::default_model())
}

fn nonempty_cache_affinity(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// Resolve the prompt-cache identity a live actor should stamp on requests.
/// A persisted override wins; otherwise the session id is the stable key.
pub(crate) fn resolve_prompt_cache_affinity_id(
    session_id: &str,
    persisted: Option<&str>,
) -> String {
    nonempty_cache_affinity(persisted).unwrap_or_else(|| session_id.to_owned())
}

/// Read `summary.json` from an already-known session directory and restore
/// its prompt-cache identity. `None` when the file is missing, unreadable,
/// or has no recoverable key (callers then fall back to the session id).
pub(crate) fn cache_affinity_from_session_dir(dir: &Path) -> Option<String> {
    let bytes = std::fs::read(dir.join("summary.json")).ok()?;
    serde_json::from_slice::<Summary>(&bytes)
        .ok()?
        .restore_cache_affinity_id()
}

pub(crate) const WORKTREE_SESSION_KIND: &str = "worktree";

impl Summary {
    /// Re-asserting the current agent's name is a no-op: a model or reasoning-effort switch carries only
    /// the (built) name, and persisting that built definition would double-expand an inline agent on
    /// reload, so a same-name update must preserve the existing selection. Any other selection replaces it.
    pub(crate) fn set_agent(&mut self, agent: PersistedAgent) {
        let reasserts_current = matches!(&agent, PersistedAgent::Named(name)
            if self.agent_name() == Some(name.as_str()));
        if !reasserts_current {
            self.agent.selected = Some(agent);
        }
    }

    pub(crate) fn agent_name(&self) -> Option<&str> {
        self.agent.selected.as_ref().map(PersistedAgent::name)
    }

    pub(crate) fn agent_profile(&self) -> Option<&xai_grok_agent::AgentDefinition> {
        self.agent
            .selected
            .as_ref()
            .and_then(PersistedAgent::inline_definition)
    }

    pub(crate) fn persisted_agent(&self) -> Option<&PersistedAgent> {
        self.agent.selected.as_ref()
    }

    pub(crate) fn new(info: &Info, model_id: acp::ModelId) -> std::io::Result<Self> {
        let git_metadata =
            xai_grok_workspace::session::git::resolve_persisted_session_git_metadata_sync(
                std::path::Path::new(&info.cwd),
            );
        let mut summary = Self {
            info: info.clone(),
            cwd_generation: 0,
            previous_cwd: None,
            pending_cwd_switch_reminder: None,
            cwd_switch_bookkeeping_generation: 0,
            session_summary: String::new(),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            num_messages: 0,
            num_chat_messages: 0,
            current_model_id: model_id,
            resolved_tool_policy: None,
            previous_turn_model: None,
            ever_used_codex: false,
            parent_session_id: None,
            forked_at: None,
            collection_id: None,
            next_trace_turn: 0,
            chat_format_version: CHAT_FORMAT_VERSION,
            prompt_display_cwd: None,
            session_kind: None,
            fork_context_source: None,
            fork_parent_prompt_id: None,
            inherited_prefix_len: None,
            hidden: None,
            source_workspace_dir: None,
            git_root_dir: git_metadata.git_root_dir,
            git_remotes: git_metadata.git_remotes,
            head_commit: git_metadata.head_commit,
            head_branch: git_metadata.head_branch,
            request_id: None,
            grok_home: grok_home_string(),
            last_active_at: None,
            generated_title: None,
            title_is_manual: false,
            worktree_label: None,
            agent: PersistedAgentSelection::default(),
            sandbox_profile: None,
            reasoning_effort: None,
            context_window_selection: None,
            last_turn_summary: None,
            last_turn_summary_prompt_id: None,
            last_recap: None,
            cache_affinity_id: nonempty_cache_affinity(Some(info.id.0.as_ref())),
        };
        if let Some(identity) = crate::session::worktree::worktree_identity_for_cwd(&info.cwd) {
            summary.stamp_worktree_identity(&identity);
        }
        Ok(summary)
    }

    pub(crate) fn stamp_worktree_identity(
        &mut self,
        identity: &crate::session::worktree::WorktreeIdentity,
    ) {
        self.session_kind = Some(WORKTREE_SESSION_KIND.to_string());
        self.worktree_label = Some(identity.label.clone());
        self.source_workspace_dir = identity.source_workspace_dir.clone();
    }

    /// Persisted prompt-cache identity, if this summary recorded one.
    ///
    /// Legacy verbatim same-model forks stamped no key; those turns used the
    /// parent session id, so resume recovers that rather than minting the
    /// child's id (which would guarantee a miss). User-initiated `"fork"`
    /// sessions historically keyed on their own id and must keep doing so.
    pub fn restore_cache_affinity_id(&self) -> Option<String> {
        if let Some(id) = nonempty_cache_affinity(self.cache_affinity_id.as_deref()) {
            return Some(id);
        }
        if self.fork_context_source.as_deref() == Some("forked_verbatim") {
            return nonempty_cache_affinity(self.parent_session_id.as_deref());
        }
        None
    }

    /// Identity to send on sampling requests: persisted key, else this
    /// session's id.
    pub fn prompt_cache_affinity_id(&self) -> String {
        self.restore_cache_affinity_id()
            .unwrap_or_else(|| self.info.id.0.to_string())
    }

    /// Whether this session should be excluded from history listings.
    pub fn is_hidden(&self) -> bool {
        self.hidden.unwrap_or(
            self.session_kind
                .as_deref()
                .is_some_and(|k| k.starts_with("subagent")),
        )
    }

    pub fn is_headless(&self) -> bool {
        self.session_kind.as_deref() == Some(crate::session::visibility::SESSION_KIND_HEADLESS)
    }

    /// Preferred display title: `generated_title` if non-empty, else `session_summary`.
    pub fn display_title(&self) -> &str {
        self.generated_title
            .as_deref()
            .map(|t| t.trim())
            .filter(|t| !t.is_empty())
            .unwrap_or(&self.session_summary)
    }

    /// [`Self::display_title`] as an `Option`, `None` when blank.
    pub fn display_title_opt(&self) -> Option<String> {
        let title = self.display_title().trim();
        (!title.is_empty()).then(|| title.to_string())
    }

    /// The manually-`/rename`d title (trimmed), `None` for auto-generated or
    /// blank titles. Binds to `generated_title` — the field `title_is_manual`
    /// describes — never the `session_summary` display fallback, so a stale
    /// flag over a blank manual title can't relabel an auto summary as
    /// manual. When `Some`, it equals [`Self::display_title_opt`] (a
    /// non-blank `generated_title` wins the display chain).
    pub fn manual_title_opt(&self) -> Option<String> {
        self.title_is_manual
            .then_some(self.generated_title.as_deref())
            .flatten()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
    }

    /// Last-change time (unix millis): `last_active_at`, else `updated_at`.
    pub fn last_change_unix_ms(&self) -> i64 {
        self.last_active_at
            .unwrap_or(self.updated_at)
            .timestamp_millis()
    }
}

#[cfg(test)]
mod is_hidden_tests {
    use super::*;

    fn summary_with_kind(kind: Option<&str>) -> Summary {
        Summary {
            session_kind: kind.map(String::from),
            hidden: None,
            ..Summary::new(
                &Info {
                    id: acp::SessionId::new("test"),
                    cwd: "/tmp".into(),
                },
                default_model_id(),
            )
            .unwrap()
        }
    }

    #[test]
    fn new_summary_pins_session_id_as_cache_affinity() {
        let summary = Summary::new(
            &Info {
                id: acp::SessionId::new("sess-cache"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        assert_eq!(summary.cache_affinity_id.as_deref(), Some("sess-cache"));
        assert_eq!(summary.prompt_cache_affinity_id(), "sess-cache");
        assert_eq!(
            summary.restore_cache_affinity_id().as_deref(),
            Some("sess-cache")
        );
    }

    #[test]
    fn restore_cache_affinity_prefers_persisted_override() {
        let mut summary = summary_with_kind(None);
        summary.cache_affinity_id = Some("parent-key".into());
        assert_eq!(
            summary.restore_cache_affinity_id().as_deref(),
            Some("parent-key")
        );
        assert_eq!(summary.prompt_cache_affinity_id(), "parent-key");
    }

    #[test]
    fn restore_cache_affinity_recovers_legacy_verbatim_fork() {
        let mut summary = summary_with_kind(Some("subagent_fork"));
        summary.cache_affinity_id = None;
        summary.fork_context_source = Some("forked_verbatim".into());
        summary.parent_session_id = Some("parent-sess".into());
        assert_eq!(
            summary.restore_cache_affinity_id().as_deref(),
            Some("parent-sess")
        );
    }

    #[test]
    fn restore_cache_affinity_does_not_rewrite_legacy_user_fork() {
        let mut summary = summary_with_kind(Some("fork"));
        summary.cache_affinity_id = None;
        summary.parent_session_id = Some("parent-sess".into());
        assert_eq!(summary.restore_cache_affinity_id(), None);
        assert_eq!(summary.prompt_cache_affinity_id(), "test");
    }

    #[test]
    fn old_summary_without_cache_affinity_deserializes() {
        let json = r#"{
            "info": { "id": "old-session", "cwd": "/tmp" },
            "session_summary": "",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 0,
            "num_chat_messages": 0,
            "current_model_id": "test-model"
        }"#;
        let summary: Summary = serde_json::from_str(json).unwrap();
        assert!(summary.cache_affinity_id.is_none());
        assert_eq!(summary.prompt_cache_affinity_id(), "old-session");
    }

    #[test]
    fn resolve_prompt_cache_affinity_id_prefers_persisted() {
        assert_eq!(
            resolve_prompt_cache_affinity_id("sess", Some("parent")),
            "parent"
        );
        assert_eq!(resolve_prompt_cache_affinity_id("sess", Some("  ")), "sess");
        assert_eq!(resolve_prompt_cache_affinity_id("sess", None), "sess");
    }

    #[test]
    fn summary_round_trips_and_defaults_reasoning_effort() {
        let mut s = summary_with_kind(None);
        s.reasoning_effort = None;
        let json = serde_json::to_string(&s).unwrap();
        assert!(
            !json.contains("reasoning_effort"),
            "a None effort must not be serialized"
        );
        let back: Summary = serde_json::from_str(&json).unwrap();
        assert_eq!(back.reasoning_effort, None);

        for effort in [
            ReasoningEffort::Xhigh,
            ReasoningEffort::Max,
            ReasoningEffort::Ultra,
        ] {
            s.reasoning_effort = Some(effort);
            let json = serde_json::to_string(&s).unwrap();
            let back: Summary = serde_json::from_str(&json).unwrap();
            assert_eq!(back.reasoning_effort, Some(effort));
        }
    }

    #[test]
    fn summary_round_trips_previous_turn_compaction_contract() {
        let mut summary = summary_with_kind(None);
        summary.previous_turn_model = Some(crate::session::compaction_config::PreviousModelInfo {
            model_slug: "gpt-5.6-sol".to_owned(),
            context_window: 353_400,
            comp_hash: Some("3000".to_owned()),
        });

        let json = serde_json::to_string(&summary).unwrap();
        let restored: Summary = serde_json::from_str(&json).unwrap();
        let previous = restored.previous_turn_model.unwrap();
        assert_eq!(previous.model_slug, "gpt-5.6-sol");
        assert_eq!(previous.context_window, 353_400);
        assert_eq!(previous.comp_hash.as_deref(), Some("3000"));
    }

    #[test]
    fn summary_round_trips_resolved_tool_policy_and_legacy_defaults_none() {
        let mut summary = summary_with_kind(None);
        summary.resolved_tool_policy = Some(crate::session::tool_surface::ResolvedToolPolicy {
            resolved: crate::agent::config::ResolvedToolMode {
                mode: xai_grok_sampling_types::ToolMode::CodeMode,
                source: crate::agent::config::ToolModeSource::UserPreference,
            },
            transport: Some(xai_grok_sampling_types::CodeModeTransport::FunctionEnvelope),
            route_provider: Some(xai_grok_sampling_types::ModelProvider::Xai),
            route_backend: Some(xai_grok_sampling_types::ApiBackend::Responses),
        });

        let json = serde_json::to_string(&summary).unwrap();
        let restored: Summary = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.resolved_tool_policy, summary.resolved_tool_policy);

        let mut value = serde_json::to_value(summary).unwrap();
        let policy = value
            .as_object_mut()
            .unwrap()
            .get_mut("resolved_tool_policy")
            .and_then(serde_json::Value::as_object_mut)
            .unwrap();
        policy.remove("route_provider");
        policy.remove("route_backend");
        let legacy_route: Summary = serde_json::from_value(value.clone()).unwrap();
        let legacy_policy = legacy_route.resolved_tool_policy.unwrap();
        assert_eq!(legacy_policy.route_provider, None);
        assert_eq!(legacy_policy.route_backend, None);

        value
            .as_object_mut()
            .unwrap()
            .remove("resolved_tool_policy");
        let legacy: Summary = serde_json::from_value(value).unwrap();
        assert!(legacy.resolved_tool_policy.is_none());
    }

    #[test]
    fn provider_boundary_and_summary_marker_are_sticky() {
        let boundary = ProviderBoundary::default();
        assert!(boundary.allows_xai_export());
        assert!(boundary.observe(ModelProvider::Kimi));
        assert!(!boundary.allows_xai_export());
        assert!(!boundary.observe(ModelProvider::Wafer));
        assert!(!boundary.observe(ModelProvider::Runinfra));
        assert!(!boundary.observe(ModelProvider::Gemini));
        assert!(!boundary.observe(ModelProvider::OpenRouter));
        assert!(!boundary.observe(ModelProvider::Codex));
        assert!(!boundary.observe(ModelProvider::Xai));
        assert!(!boundary.allows_xai_export());

        let mut summary = summary_with_kind(None);
        let patch = crate::session::storage::summary_write::SummaryPatch {
            ever_used_codex: true,
            ..Default::default()
        };
        summary.apply_patch(&patch, chrono::Utc::now());
        summary.apply_patch(&Default::default(), chrono::Utc::now());
        assert!(summary.ever_used_codex);
        let json = serde_json::to_string(&summary).unwrap();
        assert!(json.contains("ever_used_codex"));
    }

    #[test]
    fn external_agent_closes_the_shared_boundary_without_a_sampler_provider() {
        let boundary = ProviderBoundary::default();
        let export_guard = boundary.clone();
        assert!(boundary.close_xai_export());
        assert!(!export_guard.allows_xai_export());
        assert!(!boundary.close_xai_export());
        assert!(!boundary.observe(ModelProvider::Xai));
        assert!(!export_guard.allows_xai_export());
    }

    #[test]
    fn hidden_for_all_subagent_kinds() {
        for kind in ["subagent", "subagent_fork", "subagent_resume"] {
            assert!(
                summary_with_kind(Some(kind)).is_hidden(),
                "{kind} should be hidden"
            );
        }
    }

    #[test]
    fn not_hidden_for_regular_sessions() {
        assert!(!summary_with_kind(None).is_hidden());
        assert!(!summary_with_kind(Some("fork")).is_hidden());
        assert!(!summary_with_kind(Some("worktree")).is_hidden());
    }

    #[test]
    fn explicit_hidden_overrides_session_kind() {
        let mut s = summary_with_kind(Some("subagent"));
        s.hidden = Some(false);
        assert!(!s.is_hidden(), "explicit hidden=false overrides kind");

        let mut s = summary_with_kind(None);
        s.hidden = Some(true);
        assert!(s.is_hidden(), "explicit hidden=true overrides kind");
    }
}

#[cfg(test)]
mod head_fields_tests {
    use super::*;

    #[test]
    fn summary_round_trips_head_fields_through_json() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.head_commit = Some("abc123def456".into());
        summary.head_branch = Some("main".into());

        let json = serde_json::to_string(&summary).unwrap();
        let deserialized: Summary = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.head_commit.as_deref(), Some("abc123def456"));
        assert_eq!(deserialized.head_branch.as_deref(), Some("main"));
    }

    #[test]
    fn summary_deserializes_without_head_fields_backward_compat() {
        // Simulate an old summary.json that lacks head_commit/head_branch.
        let json = r#"{
            "info": { "id": "old-session", "cwd": "/tmp" },
            "session_summary": "",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 0,
            "num_chat_messages": 0,
            "current_model_id": "test-model"
        }"#;
        let summary: Summary = serde_json::from_str(json).unwrap();
        assert!(summary.head_commit.is_none());
        assert!(summary.head_branch.is_none());
    }

    #[test]
    fn summary_relocation_metadata_is_backward_compatible() {
        let json = r#"{
            "info": { "id": "old-session", "cwd": "/tmp" },
            "session_summary": "",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 0,
            "num_chat_messages": 0,
            "current_model_id": "test-model"
        }"#;
        let summary: Summary = serde_json::from_str(json).unwrap();
        assert_eq!(summary.cwd_generation, 0);
        assert!(summary.previous_cwd.is_none());
        assert!(summary.pending_cwd_switch_reminder.is_none());
        assert_eq!(summary.cwd_switch_bookkeeping_generation, 0);

        let serialized = serde_json::to_value(summary).unwrap();
        for field in [
            "cwd_generation",
            "previous_cwd",
            "pending_cwd_switch_reminder",
            "cwd_switch_bookkeeping_generation",
        ] {
            assert!(serialized.get(field).is_none());
        }
    }

    #[test]
    fn summary_relocation_metadata_round_trips() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/new".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.cwd_generation = 2;
        summary.previous_cwd = Some("/old".into());
        summary.pending_cwd_switch_reminder = Some(PendingCwdSwitchReminder {
            cwd_generation: 2,
            previous_cwd: "/old".into(),
            destination_cwd: "/new".into(),
            content: "moved".into(),
            destination_project_instructions: Some("target rules".into()),
        });

        let serialized = serde_json::to_value(&summary).unwrap();
        assert_eq!(
            serialized["pending_cwd_switch_reminder"]["destination_cwd"],
            "/new"
        );
        assert!(
            serialized["pending_cwd_switch_reminder"]
                .get("cwd")
                .is_none()
        );
        let back: Summary = serde_json::from_value(serialized).unwrap();
        assert_eq!(back.cwd_generation, 2);
        assert_eq!(back.previous_cwd.as_deref(), Some("/old"));
        assert_eq!(
            back.pending_cwd_switch_reminder,
            summary.pending_cwd_switch_reminder
        );
        assert_eq!(back.info.cwd, "/new");

        let pending: PendingCwdSwitchReminder = serde_json::from_value(serde_json::json!({
            "cwd_generation": 2,
            "previous_cwd": "/old",
            "cwd": "/new",
            "content": "moved"
        }))
        .unwrap();
        assert_eq!(pending.destination_cwd, "/new");
    }

    #[test]
    fn summary_skips_none_head_fields_in_serialized_json() {
        let summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        // In a non-git directory the fields will be None.
        // Verify they are omitted from the JSON output.
        let json = serde_json::to_string(&summary).unwrap();
        // head_commit should not appear if the cwd has a repo (it might),
        // but verify the skip_serializing_if attribute works for None.
        if summary.head_commit.is_none() {
            assert!(!json.contains("head_commit"));
        }
        if summary.head_branch.is_none() {
            assert!(!json.contains("head_branch"));
        }
    }
}

#[cfg(test)]
mod generated_title_tests {
    use super::*;

    #[test]
    fn summary_round_trips_generated_title_through_json() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.generated_title = Some("Refactor auth middleware".into());
        summary.worktree_label = Some("auth-refactor".into());

        let json = serde_json::to_string(&summary).unwrap();
        let deserialized: Summary = serde_json::from_str(&json).unwrap();

        assert_eq!(
            deserialized.generated_title.as_deref(),
            Some("Refactor auth middleware")
        );
        assert_eq!(
            deserialized.worktree_label.as_deref(),
            Some("auth-refactor")
        );
    }

    #[test]
    fn summary_deserializes_without_new_fields_backward_compat() {
        let json = r#"{
            "info": { "id": "old-session", "cwd": "/tmp" },
            "session_summary": "first prompt text",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 5,
            "num_chat_messages": 3,
            "current_model_id": "test-model"
        }"#;
        let summary: Summary = serde_json::from_str(json).unwrap();
        assert!(summary.generated_title.is_none());
        assert!(summary.worktree_label.is_none());
        assert_eq!(summary.session_summary, "first prompt text");
    }

    #[test]
    fn summary_skips_none_generated_title_in_json() {
        let summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        let json = serde_json::to_string(&summary).unwrap();
        assert!(!json.contains("generated_title"));
        assert!(!json.contains("worktree_label"));
    }

    #[test]
    fn summary_includes_generated_title_when_set() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.generated_title = Some("Fix K8s deployment".into());
        let json = serde_json::to_string(&summary).unwrap();
        assert!(json.contains("generated_title"));
        assert!(json.contains("Fix K8s deployment"));
    }

    #[test]
    fn summary_deserializes_with_all_fields_present() {
        let json = r#"{
            "info": { "id": "full-session", "cwd": "/tmp" },
            "session_summary": "first prompt",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 10,
            "num_chat_messages": 5,
            "current_model_id": "test-model",
            "head_branch": "feature/xyz",
            "git_root_dir": "/home/user/myrepo",
            "generated_title": "Implement XYZ feature",
            "worktree_label": "xyz-feature"
        }"#;
        let summary: Summary = serde_json::from_str(json).unwrap();
        assert_eq!(
            summary.generated_title.as_deref(),
            Some("Implement XYZ feature")
        );
        assert_eq!(summary.worktree_label.as_deref(), Some("xyz-feature"));
        assert_eq!(summary.head_branch.as_deref(), Some("feature/xyz"));
        assert_eq!(summary.git_root_dir.as_deref(), Some("/home/user/myrepo"));
    }

    // ── display_title direct tests ──────────────────────────────────────

    #[test]
    fn display_title_returns_generated_title_when_set() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.generated_title = Some("Refactor auth layer".into());
        assert_eq!(summary.display_title(), "Refactor auth layer");
    }

    #[test]
    fn display_title_falls_back_on_empty_generated_title() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.session_summary = "first prompt fallback".into();
        summary.generated_title = Some(String::new());
        assert_eq!(summary.display_title(), "first prompt fallback");
    }

    #[test]
    fn display_title_falls_back_on_none_generated_title() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.session_summary = "session summary fallback".into();
        summary.generated_title = None;
        assert_eq!(summary.display_title(), "session summary fallback");
    }

    // ── title_is_manual / manual_title_opt ──────────────────────────────

    #[test]
    fn title_is_manual_round_trips_through_json() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.generated_title = Some("Manual Title".into());
        summary.title_is_manual = true;

        let json = serde_json::to_string(&summary).unwrap();
        assert!(json.contains("title_is_manual"));
        let deserialized: Summary = serde_json::from_str(&json).unwrap();

        assert!(deserialized.title_is_manual);
        assert_eq!(
            deserialized.manual_title_opt().as_deref(),
            Some("Manual Title")
        );
    }

    #[test]
    fn title_is_manual_in_dir_requires_a_readable_typed_summary() {
        let directory = tempfile::tempdir().unwrap();
        let summary_path = directory.path().join("summary.json");
        assert!(!title_is_manual_in_dir(directory.path()));
        std::fs::write(&summary_path, b"not json").unwrap();
        assert!(!title_is_manual_in_dir(directory.path()));
        std::fs::write(&summary_path, br#"{"title_is_manual":true}"#).unwrap();
        assert!(!title_is_manual_in_dir(directory.path()));

        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        std::fs::write(&summary_path, serde_json::to_vec(&summary).unwrap()).unwrap();
        assert!(!title_is_manual_in_dir(directory.path()));
        summary.title_is_manual = true;
        std::fs::write(&summary_path, serde_json::to_vec(&summary).unwrap()).unwrap();
        assert!(title_is_manual_in_dir(directory.path()));
    }

    #[test]
    fn title_is_manual_defaults_false_and_skips_when_unset() {
        // Old summary.json without the field: default false, so pre-existing
        // renames show no border title until renamed again.
        let json = r#"{
            "info": { "id": "old-session", "cwd": "/tmp" },
            "session_summary": "first prompt text",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 5,
            "num_chat_messages": 3,
            "current_model_id": "test-model",
            "generated_title": "Old Rename"
        }"#;
        let summary: Summary = serde_json::from_str(json).unwrap();
        assert!(!summary.title_is_manual);
        assert!(summary.manual_title_opt().is_none());
        assert_eq!(summary.display_title_opt().as_deref(), Some("Old Rename"));

        // And false is omitted on write, keeping old files byte-stable.
        let json = serde_json::to_string(&summary).unwrap();
        assert!(!json.contains("title_is_manual"));
    }

    #[test]
    fn manual_title_opt_none_for_auto_generated_title() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.generated_title = Some("Auto Title".into());

        assert!(summary.manual_title_opt().is_none());
        assert_eq!(summary.display_title_opt().as_deref(), Some("Auto Title"));
    }

    /// A stale `title_is_manual` over a blank `generated_title` (e.g. written
    /// by an old client before the ext boundary rejected blank renames) must
    /// not relabel the `session_summary` display fallback as manual.
    #[test]
    fn manual_title_opt_ignores_stale_flag_over_blank_generated_title() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.session_summary = "auto first-prompt summary".into();
        summary.generated_title = Some("   ".into());
        summary.title_is_manual = true;

        assert!(summary.manual_title_opt().is_none());
        assert_eq!(
            summary.display_title_opt().as_deref(),
            Some("auto first-prompt summary")
        );
    }
}

/// Shared, monotonic guard for xAI-only session exports.
///
/// Clones intentionally share one atomic so the persistence actor, feedback
/// manager, and trace path observe a provider switch immediately.
#[derive(Clone, Debug, Default)]
pub(crate) struct ProviderBoundary {
    ever_used_codex: Arc<AtomicBool>,
    parent: Option<Arc<AtomicBool>>,
    _empty_dir_guard: Option<Arc<EmptySessionDirGuard>>,
    ephemeral: bool,
}

impl ProviderBoundary {
    pub(crate) fn new(ever_used_codex: bool) -> Self {
        Self {
            ever_used_codex: Arc::new(AtomicBool::new(ever_used_codex)),
            parent: None,
            _empty_dir_guard: None,
            ephemeral: false,
        }
    }

    pub(crate) fn is_ephemeral(&self) -> bool {
        self.ephemeral
    }

    fn with_parent(mut self, parent: &Self) -> Self {
        self.parent = Some(parent.ever_used_codex.clone());
        self
    }

    /// Observe a provider and return true only when it first closes the xAI
    /// service boundary.
    ///
    /// Any provider whose profile denies xAI-only exports closes the boundary.
    /// Keeping the decision on the profile avoids growing another
    /// provider-specific boolean as providers are added.
    pub(crate) fn observe(&self, provider: ModelProvider) -> bool {
        !provider.profile().allows_xai_services() && self.close_xai_export()
    }

    /// External agents are not sampler providers, but their content must
    /// close the same cumulative boundary immediately.
    pub(crate) fn close_xai_export(&self) -> bool {
        if let Some(parent) = &self.parent {
            parent.store(true, Ordering::Release);
        }
        self.ever_used_codex
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub(crate) fn ever_used_codex(&self) -> bool {
        self.ever_used_codex.load(Ordering::Acquire)
            || self
                .parent
                .as_ref()
                .is_some_and(|parent| parent.load(Ordering::Acquire))
    }

    pub(crate) fn allows_xai_export(&self) -> bool {
        !self.ever_used_codex()
    }
}

#[derive(Clone)]
pub struct PersistenceHandle {
    pub tx: mpsc::UnboundedSender<PersistenceMsg>,
    pub(crate) provider_boundary: ProviderBoundary,
    /// Explicit flag set only by [`Self::noop`]. Do not treat a closed sender
    /// alone as noop — a real persistence actor may exit and drop its receiver.
    noop: bool,
    disk_full_rx: watch::Receiver<bool>,
}

#[derive(Debug)]
pub(crate) enum DurableAppendError {
    NotCommitted(io::Error),
    Committed(io::Error),
    AcknowledgementLost(io::Error),
}

impl std::fmt::Display for DurableAppendError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotCommitted(error)
            | Self::Committed(error)
            | Self::AcknowledgementLost(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for DurableAppendError {}

impl From<crate::session::storage::AppendUpdateError> for DurableAppendError {
    fn from(error: crate::session::storage::AppendUpdateError) -> Self {
        use crate::session::storage::AppendUpdateError;
        match error {
            AppendUpdateError::NotCommitted(error) => Self::NotCommitted(error),
            AppendUpdateError::Committed(error) => Self::Committed(error),
        }
    }
}

impl PersistenceHandle {
    #[cfg(test)]
    pub(crate) fn from_sender_for_test(tx: mpsc::UnboundedSender<PersistenceMsg>) -> Self {
        Self::from_parts_for_test(tx, watch::channel(false).1)
    }

    #[cfg(test)]
    pub(crate) fn from_parts_for_test(
        tx: mpsc::UnboundedSender<PersistenceMsg>,
        disk_full_rx: watch::Receiver<bool>,
    ) -> Self {
        Self {
            tx,
            provider_boundary: ProviderBoundary::default(),
            noop: false,
            disk_full_rx,
        }
    }

    pub fn noop() -> Self {
        Self::noop_for_provider(ModelProvider::Xai)
    }

    pub(crate) fn noop_for_provider(provider: ModelProvider) -> Self {
        let (tx, _rx) = mpsc::unbounded_channel();
        let provider_boundary = ProviderBoundary {
            ephemeral: true,
            ..ProviderBoundary::default()
        };
        provider_boundary.observe(provider);
        Self {
            tx,
            provider_boundary,
            noop: true,
            disk_full_rx: watch::channel(false).1,
        }
    }

    pub(crate) fn noop_for_provider_with_reservation(
        provider: ModelProvider,
        reservation: NewSessionReservation,
    ) -> Self {
        let mut handle = Self::noop_for_provider(provider);
        handle.provider_boundary._empty_dir_guard =
            Some(Arc::new(reservation.into_empty_dir_guard()));
        handle
    }

    pub fn is_noop(&self) -> bool {
        self.noop
    }

    #[cfg(test)]
    pub(crate) fn is_disk_full(&self) -> bool {
        *self.disk_full_rx.borrow()
    }

    pub(crate) fn subscribe_disk_full(&self) -> watch::Receiver<bool> {
        self.disk_full_rx.clone()
    }

    /// Append after older buffered updates and wait for the durable barrier.
    ///
    /// [`DurableAppendError::NotCommitted`] is safe to retry; [`DurableAppendError::Committed`]
    /// means the replay line landed; [`DurableAppendError::AcknowledgementLost`] has unknown status.
    /// No-op handles return `Unsupported`.
    pub(crate) async fn append_update_durably(
        &self,
        update: SessionUpdate,
    ) -> Result<(), DurableAppendError> {
        if self.noop {
            return Err(DurableAppendError::NotCommitted(io::Error::new(
                io::ErrorKind::Unsupported,
                "durable session update append is unsupported by a no-op persistence handle",
            )));
        }
        let (respond_to, response) = tokio::sync::oneshot::channel();
        self.tx
            .send(PersistenceMsg::AppendUpdateDurablyAndAck { update, respond_to })
            .map_err(|_| {
                DurableAppendError::NotCommitted(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "session persistence actor stopped before durable append dispatch",
                ))
            })?;
        response
            .await
            .map_err(|_| {
                DurableAppendError::AcknowledgementLost(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "session persistence actor stopped before durable append acknowledgement",
                ))
            })?
            .map_err(DurableAppendError::from)
    }
}

fn actor_channel(
    provider_boundary: ProviderBoundary,
) -> (
    PersistenceHandle,
    mpsc::UnboundedReceiver<PersistenceMsg>,
    mpsc::WeakUnboundedSender<PersistenceMsg>,
    watch::Sender<bool>,
) {
    let (tx, rx) = mpsc::unbounded_channel::<PersistenceMsg>();
    let (disk_full_tx, disk_full_rx) = watch::channel(false);
    let weak = tx.downgrade();
    let handle = PersistenceHandle {
        tx,
        provider_boundary,
        noop: false,
        disk_full_rx,
    };
    (handle, rx, weak, disk_full_tx)
}

enum PendingAppendOutcome {
    CommittedOk(acp::SessionNotification),
    CommittedErr(acp::SessionNotification, io::Error),
    NotCommittedErr(acp::SessionNotification, io::Error),
}

struct SessionPersistence {
    info: Info,
    storage: Arc<dyn StorageAdapter>,
    /// Pending ACP notification for merging consecutive text chunks
    pending_notification: Option<acp::SessionNotification>,
    rx: mpsc::UnboundedReceiver<PersistenceMsg>,
    provider_boundary: ProviderBoundary,
    current_provider: ModelProvider,
    remote_sync: Option<RemoteSync>,
    /// True only for sessions created this run (not resumed); gates the
    /// writeback backfill so a resumed, already-synced session isn't re-sent.
    created_fresh: bool,
    /// WebSocket-based relay sync for real-time session sharing.
    /// This streams updates to the relay backend in addition to local persistence.
    relay_sync: Option<crate::relay::RelaySync>,
    /// Session title generation lifecycle.
    summary: crate::session::summary::SummaryGenerator,
    /// The title route was explicitly selected locally by the user.
    summary_cross_provider_allowed: bool,
    /// `Some(None)` means this child has no available parent persistence sink.
    parent_export: Option<Option<mpsc::UnboundedSender<PersistenceMsg>>>,
    registry_title_sync: Option<RegistryGeneratedTitleSync>,
    /// Client gateway for `SessionSummaryGenerated` notifications. Used to
    /// announce an auto-generated title only once it has actually been adopted
    /// (see the `GeneratedTitle` handler), so a title rejected for racing a
    /// manual `/rename` never reaches the client. `None` for the subagent
    /// variant, whose lifecycle notifications are handled by the coordinator.
    gateway: Option<GatewaySender>,
    disk_full_tx: watch::Sender<bool>,
    disk_full_notified: bool,
    dirty_files: crate::session::storage::SessionFileSet,
    pending_write_error: Option<io::Error>,
    last_usage_live: Option<crate::session::usage_file::UsageSummary>,
    last_usage_turn: Option<u32>,
    last_incoming_turn: Option<u32>,
}

impl SessionPersistence {
    async fn observe_provider(&mut self, provider: ModelProvider) {
        self.provider_boundary.observe(provider);
        if !self.provider_boundary.allows_xai_export() {
            self.remote_sync.take();
            self.relay_sync.take();
            self.registry_title_sync.take();
        }
        if !provider.profile().allows_xai_services()
            && let Err(e) = self.storage.mark_ever_used_codex(&self.info).await
        {
            tracing::warn!(?e, "failed to persist non-xAI provider boundary");
        }
    }

    fn try_merge_text(prev: &mut acp::ContentBlock, new: &acp::ContentBlock) -> bool {
        match (prev, new) {
            (acp::ContentBlock::Text(prev_text), acp::ContentBlock::Text(new_text))
                if prev_text.annotations.is_none()
                    && prev_text.meta.is_none()
                    && new_text.annotations.is_none()
                    && new_text.meta.is_none() =>
            {
                prev_text.text.push_str(&new_text.text);
                true
            }
            _ => false,
        }
    }

    // Empty chunks are chunks that have no content and no meta.
    fn is_empty_chunk(update: &acp::SessionUpdate) -> bool {
        match update {
            acp::SessionUpdate::AgentMessageChunk(chunk)
            | acp::SessionUpdate::AgentThoughtChunk(chunk) => {
                let empty_text =
                    matches!(&chunk.content, acp::ContentBlock::Text(t) if t.text.is_empty());
                let no_meta = chunk.meta.is_none();
                empty_text && no_meta
            }
            _ => false,
        }
    }

    /// Attempt to merge consecutive ACP text notifications to reduce storage writes.
    /// Returns Some(notification) if the pending notification should be written now.
    fn maybe_merge_notification(
        &mut self,
        incoming: &acp::SessionNotification,
    ) -> Option<acp::SessionNotification> {
        // Always skip empty chunks - don't store them at all
        if Self::is_empty_chunk(&incoming.update) {
            return None;
        }

        let Some(pending) = self.pending_notification.take() else {
            self.pending_notification = Some(incoming.clone());
            return None;
        };

        let pending_update = pending.update.clone();
        match (&incoming.update, pending_update) {
            (
                acp::SessionUpdate::AgentMessageChunk(new_chunk),
                acp::SessionUpdate::AgentMessageChunk(mut pending_chunk),
            )
            | (
                acp::SessionUpdate::AgentThoughtChunk(new_chunk),
                acp::SessionUpdate::AgentThoughtChunk(mut pending_chunk),
            ) => {
                let did_merge = pending_chunk.meta.is_none()
                    && new_chunk.meta.is_none()
                    && Self::try_merge_text(&mut pending_chunk.content, &new_chunk.content);

                if did_merge {
                    let merged_update = match &incoming.update {
                        acp::SessionUpdate::AgentMessageChunk(_) => {
                            acp::SessionUpdate::AgentMessageChunk(pending_chunk)
                        }
                        acp::SessionUpdate::AgentThoughtChunk(_) => {
                            acp::SessionUpdate::AgentThoughtChunk(pending_chunk)
                        }
                        _ => unreachable!(),
                    };
                    self.pending_notification = Some(
                        acp::SessionNotification::new(incoming.session_id.clone(), merged_update)
                            .meta(incoming.meta.clone()),
                    );
                    None
                } else {
                    self.pending_notification = Some(incoming.clone());
                    Some(pending)
                }
            }
            _ => {
                self.pending_notification = Some(incoming.clone());
                Some(pending)
            }
        }
    }

    async fn write_update(
        &mut self,
        update: &SessionUpdate,
    ) -> Result<(), crate::session::storage::AppendUpdateError> {
        let result = self
            .storage
            .append_update_commit_aware(&self.info, update)
            .await;
        self.observe_append_update(&result);
        match &result {
            Ok(()) | Err(crate::session::storage::AppendUpdateError::Committed(_)) => {
                self.dirty_files.updates = true;
            }
            Err(crate::session::storage::AppendUpdateError::NotCommitted(error)) => {
                self.note_write_failure(error);
            }
        }
        result
    }

    fn note_write_failure(&mut self, error: &io::Error) {
        if self.pending_write_error.is_none() {
            self.pending_write_error = Some(io::Error::new(error.kind(), error.to_string()));
        }
    }

    fn take_pending_write_error(&mut self) -> io::Result<()> {
        match self.pending_write_error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn observe_io<T>(&mut self, result: &io::Result<T>) {
        match result {
            Ok(_) => self.clear_disk_full(),
            Err(error) if is_disk_full_io_error(error) => self.mark_disk_full(),
            Err(_) => {}
        }
    }

    fn observe_append_update(
        &mut self,
        result: &Result<(), crate::session::storage::AppendUpdateError>,
    ) {
        match result {
            Ok(()) => self.clear_disk_full(),
            Err(
                crate::session::storage::AppendUpdateError::NotCommitted(error)
                | crate::session::storage::AppendUpdateError::Committed(error),
            ) if is_disk_full_io_error(error) => self.mark_disk_full(),
            Err(_) => {}
        }
    }

    fn observe_append_chat(
        &mut self,
        result: &Result<(), crate::session::storage::AppendChatError>,
    ) {
        match result {
            Ok(()) => self.clear_disk_full(),
            Err(
                crate::session::storage::AppendChatError::NotCommitted(error)
                | crate::session::storage::AppendChatError::Committed(error),
            ) if is_disk_full_io_error(error) => self.mark_disk_full(),
            Err(_) => {}
        }
    }

    fn mark_disk_full(&mut self) {
        if !*self.disk_full_tx.borrow() {
            let _ = self.disk_full_tx.send(true);
        }
        if self.disk_full_notified {
            return;
        }
        self.disk_full_notified = true;
        self.emit_disk_full_notification();
    }

    fn clear_disk_full(&mut self) {
        if *self.disk_full_tx.borrow() {
            let _ = self.disk_full_tx.send(false);
        }
        self.disk_full_notified = false;
    }

    fn emit_disk_full_notification(&self) {
        let Some(gateway) = &self.gateway else {
            return;
        };
        let notification = XaiSessionNotification {
            session_id: self.info.id.clone(),
            update: XaiSessionUpdate::RetryState(RetryState::Failed {
                error_type: DISK_FULL_ERROR_TYPE.to_string(),
                message: DISK_FULL_USER_MESSAGE.to_string(),
            }),
            meta: None,
        };
        if let Ok(params) = serde_json::value::to_raw_value(&notification) {
            gateway.forward_fire_and_forget(acp::ExtNotification::new(
                "x.ai/session_notification",
                params.into(),
            ));
        }
    }

    async fn probe_writable(&self) -> io::Result<()> {
        let dir = self
            .storage
            .updates_file_path(&self.info)
            .and_then(|path| path.parent().map(Path::to_path_buf))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "session directory is unknown; cannot probe disk space",
                )
            })?;
        tokio::task::spawn_blocking(move || {
            std::fs::create_dir_all(&dir)?;
            let probe = dir.join(".disk_ok");
            std::fs::write(&probe, b"ok")?;
            let _ = std::fs::remove_file(&probe);
            io::Result::Ok(())
        })
        .await
        .map_err(io::Error::other)?
    }

    fn queue_acp_sync(&self, notification: acp::SessionNotification) {
        if !self.provider_boundary.allows_xai_export() {
            return;
        }
        if let Some(sync) = &self.remote_sync {
            sync.queue(notification.clone());
        }
        if let Some(relay) = &self.relay_sync {
            relay.queue(notification);
        }
    }

    /// Enable writeback for a session created `Local` before settings resolved:
    /// build the sync and (for a fresh session) backfill its local-only history.
    /// No-op once syncing, so a repeat upgrade is harmless.
    async fn upgrade_to_writeback(&mut self, auth_manager: Arc<crate::auth::AuthManager>) {
        if self.remote_sync.is_some() {
            return;
        }
        // Non-xAI export boundary: never re-open writeback after Codex/Kimi/etc.
        if !self.provider_boundary.allows_xai_export() {
            tracing::info!(
                session_id = %self.info.id,
                "writeback upgrade skipped: provider export boundary closed"
            );
            return;
        }
        // Flush the merge-pending notification so the backfill re-reads it.
        let _ = self.flush_pending().await;
        let persisted = match self.storage.load_session(&self.info).await {
            Ok(persisted) => persisted,
            Err(error) => {
                tracing::warn!(%error, "writeback upgrade: failed to load session for backfill");
                return;
            }
        };
        let remote_sync = match init_remote_sync(
            &persisted.summary,
            StorageMode::Writeback,
            Some(auth_manager),
        ) {
            Ok(Some(remote_sync)) => remote_sync,
            // ZDR team, or nothing to do: leave the session local-only.
            Ok(None) => return,
            Err(error) => {
                tracing::warn!(%error, "writeback upgrade: remote sync init failed");
                return;
            }
        };
        // Fresh-only backfill; see `backfill_updates_to_sync`.
        let backfilled =
            backfill_updates_to_sync(self.created_fresh, persisted.updates, &remote_sync);
        if self.created_fresh {
            tracing::info!(
                session_id = %self.info.id,
                backfilled,
                "writeback enabled after settings arrival; backfilled local-only history",
            );
        } else {
            tracing::info!(
                session_id = %self.info.id,
                "writeback enabled for resumed session; forward-only, no backfill",
            );
        }
        self.remote_sync = Some(remote_sync);
    }

    fn finish_pending_append(
        notification: acp::SessionNotification,
        result: Result<(), crate::session::storage::AppendUpdateError>,
    ) -> PendingAppendOutcome {
        match result {
            Ok(()) => PendingAppendOutcome::CommittedOk(notification),
            Err(crate::session::storage::AppendUpdateError::NotCommitted(error)) => {
                PendingAppendOutcome::NotCommittedErr(notification, error)
            }
            Err(crate::session::storage::AppendUpdateError::Committed(error)) => {
                PendingAppendOutcome::CommittedErr(notification, error)
            }
        }
    }

    /// Restore uncommitted failures; sync committed records before returning errors.
    async fn drain_pending(&mut self) -> Result<(), crate::session::storage::AppendUpdateError> {
        if let Some(notification) = self.pending_notification.take() {
            let had_prior_latch = self.pending_write_error.is_some();
            let result = self
                .write_update(&SessionUpdate::Acp(Box::new(notification.clone())))
                .await;
            match Self::finish_pending_append(notification, result) {
                PendingAppendOutcome::CommittedOk(notification) => {
                    self.queue_acp_sync(notification);
                }
                PendingAppendOutcome::CommittedErr(notification, error) => {
                    self.queue_acp_sync(notification);
                    return Err(crate::session::storage::AppendUpdateError::Committed(error));
                }
                PendingAppendOutcome::NotCommittedErr(notification, error) => {
                    self.pending_notification = Some(notification);
                    if !had_prior_latch {
                        self.pending_write_error = None;
                    }
                    return Err(crate::session::storage::AppendUpdateError::NotCommitted(
                        error,
                    ));
                }
            }
        }
        Ok(())
    }

    async fn handle_durable_append(
        &mut self,
        update: SessionUpdate,
    ) -> Result<(), crate::session::storage::AppendUpdateError> {
        match self.drain_pending().await {
            Ok(()) => {}
            Err(crate::session::storage::AppendUpdateError::Committed(_)) => {}
            Err(error) => return Err(error),
        }
        let result = self
            .storage
            .append_update_durable_commit_aware(&self.info, &update)
            .await;
        self.observe_append_update(&result);
        match &result {
            Ok(()) => {}
            Err(crate::session::storage::AppendUpdateError::Committed(_)) => {
                self.dirty_files.updates = true;
            }
            Err(crate::session::storage::AppendUpdateError::NotCommitted(_)) => {}
        }
        match (&update, &result) {
            (SessionUpdate::Acp(notification), Ok(()))
            | (
                SessionUpdate::Acp(notification),
                Err(crate::session::storage::AppendUpdateError::Committed(_)),
            ) => self.queue_acp_sync((**notification).clone()),
            _ => {}
        }
        result
    }

    /// Flush any pending merged ACP notification to disk and remote sync.
    /// A no-op drain must not clear the disk-full latch.
    async fn flush_pending(&mut self) -> io::Result<()> {
        let result = match self.drain_pending().await {
            Ok(()) => Ok(()),
            Err(crate::session::storage::AppendUpdateError::Committed(error)) => {
                tracing::warn!(%error, "failed to write pending update");
                Ok(())
            }
            Err(error) => Err(error.into_io_error()),
        };
        if let Err(error) = &result {
            tracing::warn!(%error, "failed to write pending update");
        }
        if self.provider_boundary.allows_xai_export()
            && let Some(sync) = &self.remote_sync
        {
            sync.flush();
        }
        if self.provider_boundary.allows_xai_export()
            && let Some(relay) = &self.relay_sync
        {
            relay.flush();
        }
        result
    }

    /// Flush pending writes and sync all session files to disk.
    /// Called before CopyFile to ensure all data is persisted.
    async fn flush_and_sync(&mut self) -> io::Result<()> {
        let flushed = self.flush_pending().await;
        let prior_write = self.take_pending_write_error();
        let synced = self.sync_files_and_clear(self.dirty_files).await;
        flushed.and(prior_write).and(synced)
    }

    async fn flush_and_sync_all(&mut self) -> io::Result<()> {
        let flushed = self.flush_pending().await;
        let synced = self
            .sync_files_and_clear(crate::session::storage::SessionFileSet::ALL)
            .await;
        flushed.and(synced)
    }

    async fn sync_files_and_clear(
        &mut self,
        files: crate::session::storage::SessionFileSet,
    ) -> io::Result<()> {
        if files.is_empty() {
            return Ok(());
        }
        let synced = self
            .storage
            .sync_session_files_selected(&self.info, files)
            .await;
        match &synced {
            Ok(()) => self.dirty_files = Default::default(),
            Err(error) => tracing::warn!(?error, "Failed to sync session files to disk"),
        }
        synced
    }

    fn announce_adopted_title(&self, title: String) {
        // Announce to clients only now that the title is
        // adopted, so a title rejected for racing a manual
        // `/rename` never overwrites the client's title.
        crate::session::summary::notify_client(&self.gateway, &self.info, &title);
        if self.provider_boundary.allows_xai_export()
            && let Some(sync) = &self.remote_sync
        {
            sync.set_title(title.clone());
        }
        if self.provider_boundary.allows_xai_export()
            && let Some(reg) = self.registry_title_sync.as_ref()
            && !reg.suppress_for_zdr
        {
            let client = reg.client.clone();
            let provider_boundary = self.provider_boundary.clone();
            let sid = self.info.id.to_string();
            let value = title;
            tokio::spawn(async move {
                if !provider_boundary.allows_xai_export() {
                    return;
                }
                let req = crate::agent::session_registry_client::UpdateRequest {
                    summary: Some(value),
                    first_prompt: None,
                    last_turn_number: None,
                    repo_head_at_end: None,
                    restorable_turn_number: None,
                };
                if let Err(error) = client.update(&sid, &req).await {
                    tracing::warn!(
                        error = %error,
                        session_id = %sid,
                        "session registry summary sync failed after title generation"
                    );
                }
            });
        }
    }

    async fn run(mut self) {
        // The constructors fire the t=0 touch, so this starts at now().
        let mut last_worktree_touch = std::time::Instant::now();
        let mut history_dirty = false;
        loop {
            let message = if history_dirty {
                match tokio::time::timeout(std::time::Duration::from_secs(30), self.rx.recv()).await
                {
                    Ok(message) => message,
                    Err(_) => {
                        if self.flush_pending().await.is_ok()
                            && let Err(error) = self.storage.compress_history(&self.info).await
                        {
                            tracing::warn!(%error, "failed to gzip idle thread history");
                        }
                        history_dirty = false;
                        continue;
                    }
                }
            } else {
                self.rx.recv().await
            };
            let Some(msg) = message else {
                break;
            };
            history_dirty = true;
            if last_worktree_touch.elapsed() >= WORKTREE_TOUCH_INTERVAL {
                last_worktree_touch = std::time::Instant::now();
                // Detached on purpose: opportunistic refresh, no ordering need.
                spawn_worktree_touch(&self.info);
            }
            match msg {
                PersistenceMsg::UpgradeToWriteback { auth_manager } => {
                    self.upgrade_to_writeback(auth_manager).await;
                }
                PersistenceMsg::Flush => {
                    let _ = self.flush_pending().await;
                }
                PersistenceMsg::FlushAndAck { respond_to } => {
                    let result = self.flush_and_sync().await;
                    let _ = respond_to.send(result);
                }
                PersistenceMsg::ProbeWritable { respond_to } => {
                    let result = self.probe_writable().await;
                    self.observe_io(&result);
                    let _ = respond_to.send(result);
                }
                PersistenceMsg::Update(update) => {
                    match update {
                        SessionUpdate::Acp(notification) => {
                            // ACP notifications use merging to coalesce consecutive text chunks
                            if let Some(to_write) = self.maybe_merge_notification(&notification) {
                                match self
                                    .write_update(&SessionUpdate::Acp(Box::new(to_write.clone())))
                                    .await
                                {
                                    Ok(())
                                    | Err(crate::session::storage::AppendUpdateError::Committed(
                                        _,
                                    )) => self.queue_acp_sync(to_write),
                                    Err(error) => tracing::warn!(%error, "failed to write update"),
                                }
                            }
                        }
                        SessionUpdate::Xai(_) => {
                            // xAI notifications are written directly without merging
                            if let Err(error) = self.write_update(&update).await {
                                tracing::warn!(%error, "failed to write update");
                            }
                        }
                    }
                }
                PersistenceMsg::AppendUpdateDurablyAndAck { update, respond_to } => {
                    let result = self.handle_durable_append(update).await;
                    if let Err(Err(error)) = respond_to.send(result) {
                        tracing::warn!(%error, "failed to write durable update");
                    }
                }
                PersistenceMsg::Chat(chat_msg) => {
                    let result = self
                        .storage
                        .append_chat_message_commit_aware(&self.info, &chat_msg)
                        .await;
                    self.observe_append_chat(&result);
                    match &result {
                        Ok(()) => self.dirty_files.chat = true,
                        Err(crate::session::storage::AppendChatError::Committed(error)) => {
                            tracing::warn!(
                                %error,
                                "failed to write chat bookkeeping after append"
                            );
                            self.dirty_files.chat = true;
                        }
                        Err(crate::session::storage::AppendChatError::NotCommitted(error)) => {
                            tracing::warn!(%error, "failed to write chat message");
                            self.note_write_failure(error);
                        }
                    }
                }
                PersistenceMsg::AppendCwdSwitchAndAck { item, respond_to } => {
                    let result = self
                        .storage
                        .append_cwd_switch_commit_aware(&self.info, &item)
                        .await
                        .map_err(|error| match error {
                            crate::session::storage::AppendCwdSwitchError::NotCommitted(error) => {
                                xai_chat_state::StrictAppendError::NotCommitted(error)
                            }
                            crate::session::storage::AppendCwdSwitchError::Committed {
                                acknowledgement,
                                source,
                            } => xai_chat_state::StrictAppendError::Committed {
                                acknowledgement,
                                source,
                            },
                        });
                    let _ = respond_to.send(result);
                }
                PersistenceMsg::ReplaceChatHistory(messages) => {
                    tracing::info!(
                        num_messages = messages.len(),
                        "Replacing chat history (compaction)"
                    );
                    let result = self
                        .storage
                        .replace_chat_history(&self.info, &messages)
                        .await;
                    self.observe_io(&result);
                    if let Err(error) = result {
                        tracing::warn!(?error, "failed to replace chat history");
                    }
                }
                PersistenceMsg::ReplaceChatHistoryForStripAndAck {
                    messages,
                    respond_to,
                } => {
                    // Backup gates the rewrite; see `strip_rewrite_gated`.
                    let result = crate::session::storage::strip_rewrite_gated(
                        self.storage.as_ref(),
                        &self.info,
                        &messages,
                    )
                    .await;
                    self.observe_io(&result);
                    if let Err(error) = &result {
                        tracing::warn!(?error, "image-strip history rewrite failed");
                    }
                    let _ = respond_to.send(result);
                }
                PersistenceMsg::CurrentModel {
                    model_id,
                    provider,
                    agent,
                    reasoning_effort,
                    context_window,
                    resolved_tool_policy,
                } => {
                    self.current_provider = provider;
                    self.observe_provider(provider).await;
                    if let Err(error) = self
                        .storage
                        .update_current_model_and_agent(
                            &self.info,
                            &model_id,
                            Some(&agent),
                            reasoning_effort,
                            context_window,
                            resolved_tool_policy,
                        )
                        .await
                    {
                        tracing::warn!(?error, "failed to update current model");
                    }
                    if self.provider_boundary.allows_xai_export()
                        && let Some(sync) = &self.remote_sync
                    {
                        sync.set_model_id(model_id.0.to_string());
                    }
                }
                PersistenceMsg::PreviousTurnModel(previous_model) => {
                    if let Err(error) = self
                        .storage
                        .update_previous_turn_model(&self.info, previous_model)
                        .await
                    {
                        tracing::warn!(?error, "failed to update previous-turn model metadata");
                    }
                }
                PersistenceMsg::ObserveProvider(provider) => {
                    self.observe_provider(provider).await;
                }
                PersistenceMsg::CloseXaiExportAndAck { respond_to } => {
                    self.provider_boundary.close_xai_export();
                    self.remote_sync.take();
                    self.relay_sync.take();
                    self.registry_title_sync.take();
                    let mut result = self.storage.mark_ever_used_codex(&self.info).await;
                    if result.is_ok()
                        && let Some(parent) = &self.parent_export
                    {
                        result = match parent {
                            Some(parent) => {
                                let (parent_respond_to, response) = tokio::sync::oneshot::channel();
                                if parent
                                    .send(PersistenceMsg::CloseXaiExportAndAck {
                                        respond_to: parent_respond_to,
                                    })
                                    .is_err()
                                {
                                    Err(io::Error::other("parent persistence is unavailable"))
                                } else {
                                    response.await.unwrap_or_else(|_| {
                                        Err(io::Error::other(
                                            "parent persistence acknowledgement was lost",
                                        ))
                                    })
                                }
                            }
                            None => Err(io::Error::other("parent persistence is unavailable")),
                        };
                    }
                    let _ = respond_to.send(result);
                }
                PersistenceMsg::RefreshCodexSummaryAuth { bearer_resolver } => {
                    self.summary.refresh_codex_bearer_resolver(bearer_resolver);
                }
                PersistenceMsg::PlanState(state) => {
                    if let Err(error) = self.storage.write_plan_state(&self.info, &state).await {
                        tracing::warn!(?error, "failed to write plan state");
                    }
                }
                PersistenceMsg::PlanModeState(state) => {
                    if let Err(error) = self.storage.write_plan_mode_state(&self.info, &state).await
                    {
                        tracing::warn!(?error, "failed to write plan mode state");
                    }
                }
                PersistenceMsg::GoalModeState(state) => {
                    if let Err(error) = self.storage.write_goal_mode_state(&self.info, &state).await
                    {
                        tracing::warn!(?error, "failed to write goal mode state");
                    }
                }
                PersistenceMsg::DeleteGoalModeState { respond_to } => {
                    let result = self.storage.delete_goal_mode_state(&self.info).await;
                    if let Err(error) = &result {
                        tracing::warn!(?error, "failed to delete goal mode state");
                    }
                    let _ = respond_to.send(result);
                }
                PersistenceMsg::WorkflowRunState(manifest) => {
                    if let Err(error) = self
                        .storage
                        .write_workflow_run_state(&self.info, &manifest)
                        .await
                    {
                        tracing::warn!(run_id = %manifest.state.run_id, ?error, "failed to write workflow run state");
                    }
                }
                PersistenceMsg::WorkflowRunStateAndAck {
                    manifest,
                    respond_to,
                } => {
                    let result = self
                        .storage
                        .write_workflow_run_state(&self.info, &manifest)
                        .await;
                    if let Err(error) = &result {
                        tracing::warn!(run_id = %manifest.state.run_id, ?error, "failed to write acknowledged workflow run state");
                    }
                    let _ = respond_to.send(result);
                }
                PersistenceMsg::DeleteWorkflowRunState(run_id) => {
                    if let Err(error) = self
                        .storage
                        .delete_workflow_run_state(&self.info, &run_id)
                        .await
                    {
                        tracing::warn!(%run_id, ?error, "failed to delete workflow run state");
                    }
                }
                PersistenceMsg::ContentChunk(content_chunks) => {
                    let content_part = content_chunks
                        .content_chunks
                        .into_iter()
                        .filter_map(|content_chunk| match content_chunk {
                            acp::ContentBlock::Text(text) => Some(text.text),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let summary_provider = self.summary.provider();
                    if summary_provider == self.current_provider
                        || self.summary_cross_provider_allowed
                    {
                        // Before sending content to an explicitly selected
                        // non-xAI helper, close and persist the export boundary.
                        let boundary_ready = if self.summary.is_idle()
                            && !content_part.trim().is_empty()
                            && !summary_provider.profile().allows_xai_services()
                        {
                            self.provider_boundary.observe(summary_provider);
                            self.remote_sync.take();
                            self.relay_sync.take();
                            self.registry_title_sync.take();
                            match self.storage.mark_ever_used_codex(&self.info).await {
                                Ok(()) => true,
                                Err(error) => {
                                    tracing::warn!(
                                        ?error,
                                        "failed to persist title provider boundary"
                                    );
                                    false
                                }
                            }
                        } else {
                            true
                        };
                        if boundary_ready {
                            self.summary.update(content_part);
                        }
                    } else {
                        tracing::debug!(
                            active_provider = ?self.current_provider,
                            summary_provider = ?self.summary.provider(),
                            "session title generation skipped across provider boundary"
                        );
                    }

                    // Notify session search index so this turn becomes searchable
                    crate::session::storage::search::notify_session_updated(
                        &self.info.id.to_string(),
                        &self.info.cwd,
                    );
                }
                PersistenceMsg::LastRecap(recap) => {
                    if let Err(error) = self.storage.set_last_recap(&self.info, recap).await {
                        tracing::warn!(%error, "failed to persist last recap");
                    }
                }
                PersistenceMsg::RegenerateTitle(title) => {
                    match self
                        .storage
                        .regenerate_generated_title(&self.info, title.clone())
                        .await
                    {
                        Ok(true) => self.announce_adopted_title(title),
                        Ok(false) => {}
                        Err(error) => tracing::warn!(%error, "failed to persist refreshed title"),
                    }
                }
                PersistenceMsg::GeneratedTitle(title) => {
                    // Auto-generated titles must never overwrite a title the
                    // user set via `/rename`. `set_generated_title_if_absent`
                    // writes only when the session still has no title (checked
                    // atomically under the summary lock) and reports whether it
                    // did, so a manual rename that raced this generation wins
                    // and its title is not clobbered locally or on remotes.
                    match self
                        .storage
                        .set_generated_title_if_absent(&self.info, title.clone())
                        .await
                    {
                        Ok(true) => self.announce_adopted_title(title),
                        Ok(false) => {
                            tracing::debug!(
                                "session already has a title on disk; discarding generated title"
                            );
                        }
                        Err(error) => {
                            tracing::warn!(?error, "failed to persist generated session title");
                        }
                    }
                }
                PersistenceMsg::ManualTitleRenamed(title) => {
                    if self.provider_boundary.allows_xai_export()
                        && let Some(sync) = &self.remote_sync
                    {
                        sync.set_manual_title(title);
                    }
                }
                PersistenceMsg::ResetTitleToAuto => {
                    self.summary.reset();
                    if self.provider_boundary.allows_xai_export()
                        && let Some(sync) = &self.remote_sync
                    {
                        sync.clear_title();
                    }
                }
                PersistenceMsg::LastTurnSummary(summary) => {
                    if let Err(error) = self
                        .storage
                        .set_last_turn_summary(&self.info, summary)
                        .await
                    {
                        tracing::warn!(?error, "failed to persist last turn summary");
                    }
                }
                PersistenceMsg::RewindPoint(point) => {
                    let result = self.storage.append_rewind_point(&self.info, &point).await;
                    self.observe_io(&result);
                    match result {
                        Ok(()) => self.dirty_files.rewind_points = true,
                        Err(error) => {
                            tracing::warn!(?error, "failed to write rewind point");
                            self.note_write_failure(&error);
                        }
                    }
                }
                PersistenceMsg::TruncateRewindPoints { from_index } => {
                    if let Err(error) = self
                        .storage
                        .truncate_rewind_points_from(&self.info, from_index)
                        .await
                    {
                        tracing::warn!(?error, from_index, "failed to truncate rewind points");
                    }
                }
                PersistenceMsg::MergeRewindPointsFrom { target_index } => {
                    if let Err(error) = self
                        .storage
                        .merge_rewind_points_from(&self.info, target_index)
                        .await
                    {
                        tracing::warn!(?error, target_index, "failed to merge rewind points");
                    }
                }
                PersistenceMsg::CollectionId(collection_id) => {
                    if let Err(error) = self
                        .storage
                        .update_collection_id(&self.info, &collection_id)
                        .await
                    {
                        tracing::warn!(?error, "failed to write collection id");
                    }
                }
                PersistenceMsg::NextTraceTurn {
                    next_trace_turn,
                    request_id,
                } => {
                    if let Err(error) = self
                        .storage
                        .update_next_trace_turn(&self.info, next_trace_turn, request_id.as_deref())
                        .await
                    {
                        tracing::warn!(?error, "failed to write next trace turn");
                    }
                }
                PersistenceMsg::Signals(signals) => {
                    if let Err(error) = self.storage.write_signals(&self.info, &signals).await {
                        tracing::warn!(?error, "failed to write session signals");
                    }
                }
                PersistenceMsg::UsageTurn { turn_number, live } => {
                    if let Err(error) = self.persist_usage_turn(turn_number, &live).await {
                        tracing::warn!(?error, turn_number, "failed to write session usage");
                    }
                }
                PersistenceMsg::AnnouncementState(state) => {
                    if let Err(error) = self
                        .storage
                        .write_announcement_state(&self.info, &state)
                        .await
                    {
                        tracing::warn!(?error, "failed to write announcement state");
                    }
                }
                PersistenceMsg::Feedback(entry) => {
                    if let Err(error) = self.storage.append_feedback(&self.info, &entry).await {
                        tracing::warn!(?error, "failed to write feedback entry");
                    }
                }
                PersistenceMsg::Btw(entry) => {
                    if let Err(error) = self.storage.append_btw(&self.info, &entry).await {
                        tracing::warn!(?error, "failed to write btw entry");
                    }
                }
                PersistenceMsg::GitHead { commit, branch } => {
                    if let Err(error) = self
                        .storage
                        .update_git_head(&self.info, commit, branch)
                        .await
                    {
                        tracing::warn!(?error, "failed to persist git HEAD");
                    }
                }
                PersistenceMsg::CompactionCheckpoint(checkpoint) => {
                    let result = self
                        .storage
                        .write_compaction_checkpoint(&self.info, &checkpoint)
                        .await;
                    self.observe_io(&result);
                    if let Err(error) = result {
                        self.note_write_failure(&error);
                        tracing::warn!(?error, "failed to write compaction checkpoint file");
                    }
                }
                PersistenceMsg::CompactionRequest(request) => {
                    if let Err(error) = self
                        .storage
                        .write_compaction_request(&self.info, &request)
                        .await
                    {
                        tracing::warn!(?error, "failed to write compaction request artifact");
                    }
                }
                PersistenceMsg::RecapRequest(request) => {
                    if let Err(error) = self.storage.write_recap_request(&self.info, &request).await
                    {
                        tracing::warn!(?error, "failed to write recap request artifact");
                    }
                }
                PersistenceMsg::CompactionSegment(segment) => {
                    if let Err(error) = self
                        .storage
                        .write_compaction_segment(&self.info, &segment)
                        .await
                    {
                        tracing::warn!(?error, "failed to write compaction segment");
                    }
                }
                PersistenceMsg::CopyFile { one_shot } => {
                    let _ = self.flush_and_sync_all().await;

                    let result = self.copy_session_dir_to_memory().await;
                    let _ = one_shot.send(result);
                }
            }
        }

        // Drain before compressing; never publish a stale detached snapshot.
        if self.flush_pending().await.is_ok()
            && let Err(error) = self.storage.compress_history(&self.info).await
        {
            tracing::warn!(%error, "failed to gzip closed thread history");
        }
    }

    async fn copy_session_dir_to_memory(&self) -> anyhow::Result<SessionStateCopy> {
        let session_dir = session_dir(&self.info);
        tokio::task::spawn_blocking(move || {
            let mut files = Vec::new();

            if !session_dir.exists() {
                return Ok(SessionStateCopy { files });
            }

            collect_session_files_recursive(&session_dir, &session_dir, &mut files)?;
            collect_mcp_stderr_logs(&mut files);

            Ok(SessionStateCopy { files })
        })
        .await?
    }
}

impl SessionPersistence {
    async fn persist_usage_turn(
        &mut self,
        turn_number: u32,
        live: &crate::session::usage_file::UsageSummary,
    ) -> io::Result<()> {
        let (incoming, written) = self
            .storage
            .record_usage_turn(
                &self.info,
                turn_number,
                Utc::now().to_rfc3339(),
                live,
                self.last_usage_live.as_ref(),
                (self.last_incoming_turn, self.last_usage_turn),
            )
            .await?;
        self.last_usage_live = Some(live.clone());
        self.last_incoming_turn = incoming;
        self.last_usage_turn = written;
        Ok(())
    }
}

#[path = "persistence_archive_logs.rs"]
mod archive_logs;

/// Collect MCP server stderr logs from `~/.opengrok/logs/mcp/` for inclusion in the session archive.
fn collect_mcp_stderr_logs(files: &mut Vec<CopiedSessionFile>) {
    let mcp_log_dir = xai_grok_config::grok_home().join("logs").join("mcp");
    let Ok(entries) = std::fs::read_dir(&mcp_log_dir) else {
        return;
    };
    let artifacts = xai_grok_feedback::FeedbackDraftArtifactSet::for_session(&mcp_log_dir);
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|kind| kind.is_file())
            && path.extension().is_some_and(|ext| ext == "log")
            && let Ok(Some(file)) = artifacts.open_non_artifact(&path)
            && let Ok(data) = archive_logs::read_log_for_archive(file)
            && !data.is_empty()
        {
            let name = format!(
                "mcp_stderr/{}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
            files.push(CopiedSessionFile { name, data });
        }
    }
}

/// Recursively collect all files from `dir` into `files`, using paths relative to `base`.
/// This captures subdirectories like `prompts/` which contain large-prompt files
/// referenced by truncated chat history entries.
/// Queue a fresh session's local-only ACP history to `remote_sync` (xAI updates
/// are never synced), returning the count. Resumed sessions are forward-only:
/// their prior history may already be on the backend (which appends by content,
/// no per-message id), so re-sending would duplicate.
fn backfill_updates_to_sync(
    created_fresh: bool,
    updates: Vec<SessionUpdate>,
    remote_sync: &RemoteSync,
) -> usize {
    if !created_fresh {
        return 0;
    }
    let mut backfilled = 0usize;
    for update in updates {
        if let SessionUpdate::Acp(notification) = update {
            remote_sync.queue(*notification);
            backfilled += 1;
        }
    }
    remote_sync.flush();
    backfilled
}

fn collect_session_files_recursive(
    base: &Path,
    dir: &Path,
    files: &mut Vec<CopiedSessionFile>,
) -> io::Result<()> {
    let artifacts = xai_grok_feedback::FeedbackDraftArtifactSet::for_session(base);
    collect_session_files_recursive_with_artifacts(base, dir, files, &artifacts)?;
    archive_logs::collect_terminal_logs(base, files, &artifacts);
    Ok(())
}

fn collect_session_files_recursive_with_artifacts(
    base: &Path,
    dir: &Path,
    files: &mut Vec<CopiedSessionFile>,
    artifacts: &xai_grok_feedback::FeedbackDraftArtifactSet,
) -> io::Result<()> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => {
            tracing::warn!(?dir, ?e, "Failed to read directory during session copy");
            return Err(e);
        }
    };

    for entry in entries.flatten() {
        if xai_grok_feedback::is_feedback_draft_artifact_name(&entry.file_name()) {
            continue;
        }
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_file() {
            let rel_path = match path.strip_prefix(base) {
                Ok(p) => p,
                Err(_) => continue,
            };
            let Some(name) = rel_path.to_str() else {
                continue;
            };
            let Ok(Some(file)) = artifacts.open_non_artifact(&path) else {
                continue;
            };
            let data = match archive_logs::read_session_file_for_archive(file, &path) {
                Ok(data) => data,
                Err(e) => {
                    if matches!(
                        path.file_name().and_then(|name| name.to_str()),
                        Some("chat_history.jsonl" | "updates.jsonl")
                    ) {
                        return Err(e);
                    }
                    tracing::warn!(?e, "Failed to read session file during copy");
                    continue;
                }
            };
            files.push(CopiedSessionFile {
                name: name.to_string(),
                data,
            });
        } else if file_type.is_dir() && path != base.join(archive_logs::TERMINAL_DIR) {
            collect_session_files_recursive_with_artifacts(base, &path, files, artifacts)?;
        }
    }
    Ok(())
}

fn init_remote_sync(
    summary: &Summary,
    storage_mode: StorageMode,
    auth_manager: Option<Arc<crate::auth::AuthManager>>,
) -> io::Result<Option<RemoteSync>> {
    match storage_mode {
        StorageMode::Local => Ok(None),
        StorageMode::Writeback => {
            let auth_manager = auth_manager.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "Writeback storage mode requires authentication. Run 'open-grok login' first.",
                )
            })?;
            if let Some(auth) = auth_manager.current_or_expired() {
                if auth.is_zdr_team() {
                    tracing::debug!("ZDR team: skipping remote sync");
                    return Ok(None);
                }
            } else {
                tracing::warn!(
                    "writeback: no auth loaded yet, ZDR check skipped (backend enforces server-side)"
                );
            }
            tracing::info!("Writeback mode enabled, syncing to backend");
            let client =
                crate::remote::BackendClient::new().with_auth_manager(auth_manager.clone());
            let metadata = ExportedMetadata::from_summary(summary);
            Ok(Some(RemoteSync::new(
                summary.info.id.to_string(),
                metadata,
                client,
            )))
        }
    }
}

/// Pull a session from the backend if not found locally. Returns the pulled
/// session's [`Info`] (cwd may differ from caller's on different machines),
/// or `None` if not found or on error.
async fn try_pull_from_remote(info: &Info, client: &crate::remote::BackendClient) -> Option<Info> {
    // BackendClient resolves auth internally via its auth_manager.
    client.auth_manager.as_ref()?;

    tracing::info!(session_id = %info.id, "Session not found locally, trying backend");

    match crate::remote::pull_session_to_local(&info.id.0, client).await {
        Ok(crate::remote::PullResult::Hydrated(pulled_info)) => {
            tracing::info!(
                session_id = %info.id,
                pulled_cwd = %pulled_info.cwd,
                "Pulled session from backend"
            );
            Some(pulled_info)
        }
        Ok(crate::remote::PullResult::NotFound) => {
            tracing::debug!(session_id = %info.id, "Session not found on backend either");
            None
        }
        Err(e) => {
            tracing::warn!(session_id = %info.id, error = %e, "Backend pull failed");
            None
        }
    }
}

pub(crate) fn is_disk_full_io_error(e: &io::Error) -> bool {
    if e.kind() == io::ErrorKind::StorageFull {
        return true;
    }
    #[cfg(unix)]
    {
        matches!(
            e.raw_os_error(),
            Some(raw) if raw == libc::ENOSPC || raw == libc::EDQUOT
        )
    }
    #[cfg(windows)]
    {
        const ERROR_DISK_FULL: i32 = 112;
        const ERROR_HANDLE_DISK_FULL: i32 = 39;
        matches!(
            e.raw_os_error(),
            Some(ERROR_DISK_FULL | ERROR_HANDLE_DISK_FULL)
        )
    }
    #[cfg(not(any(unix, windows)))]
    false
}

/// Map a persistence `io::Error` into an `acp::Error` with a human-friendly
/// `message` and a stable `data.code` for log aggregation.
pub(crate) fn io_error_to_acp(e: &io::Error) -> acp::Error {
    let (message, code) = if is_disk_full_io_error(e) {
        ("No space left on device", "FS_DISK_QUOTA_EXCEEDED")
    } else {
        match e.kind() {
            io::ErrorKind::NotFound => ("Path not found.", "FS_NOT_FOUND"),
            io::ErrorKind::PermissionDenied => ("Permission denied.", "FS_PERMISSION_DENIED"),
            _ => {
                tracing::warn!(error = %e, kind = ?e.kind(), raw_os = ?e.raw_os_error(), "unclassified persistence I/O error");
                ("An unexpected I/O error occurred.", "FS_OTHER")
            }
        }
    };
    acp::Error::new(acp::ErrorCode::InternalError.into(), message.to_string()).data(Some(
        serde_json::json!({
            "code": code,
            "detail": e.to_string(),
        }),
    ))
}

#[cfg(test)]
mod io_error_to_acp_tests {
    use super::io_error_to_acp;
    use std::io;

    #[test]
    fn storage_full_maps_to_no_space_left() {
        let io = io::Error::from(io::ErrorKind::StorageFull);
        assert!(super::is_disk_full_io_error(&io));
        let acp_err = io_error_to_acp(&io);
        assert_eq!(acp_err.message, "No space left on device");
        assert_eq!(acp_err.data.unwrap()["code"], "FS_DISK_QUOTA_EXCEEDED");
    }
}

/// Best-effort worktree liveness touch: stamp `last_accessed_at` on the
/// worktree containing this session's cwd so `open-grok worktree gc` expires by
/// last use, not creation time. Lives here — not in a `StorageAdapter` —
/// so every session create/load path shares it regardless of backend.
fn spawn_worktree_touch(info: &Info) -> tokio::task::JoinHandle<()> {
    let cwd = info.cwd.clone();
    tokio::task::spawn_blocking(move || {
        crate::session::worktree::touch_worktree_for_cwd(&cwd);
    })
}

/// Bound on how long session open waits for the liveness touch to commit —
/// generous vs the DB's 5s busy_timeout without letting a pathologically
/// locked worktrees.db stall init.
const WORKTREE_TOUCH_INIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// Touch the worktree and wait (bounded) for the write to commit before the
/// session open completes: a detached touch can land after gc's pre-removal
/// re-check reads the row, letting gc delete a worktree that is actively
/// being opened or resumed. Awaiting a blocking-pool task does not block the
/// runtime; on timeout the task keeps running detached (the old
/// fire-and-forget behavior) and init proceeds.
async fn touch_worktree_for_session(info: &Info) {
    if tokio::time::timeout(WORKTREE_TOUCH_INIT_TIMEOUT, spawn_worktree_touch(info))
        .await
        .is_err()
    {
        tracing::debug!(
            cwd = %info.cwd,
            "worktree liveness touch still pending at session open"
        );
    }
}

/// Floor between activity-driven worktree touches from the persistence actor.
const WORKTREE_TOUCH_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

async fn initialize_provider_boundary(
    storage: &dyn StorageAdapter,
    info: &Info,
    summary: &mut Summary,
    provider: ModelProvider,
) -> io::Result<ProviderBoundary> {
    let boundary = ProviderBoundary::new(summary.ever_used_codex);
    boundary.observe(provider);
    if !provider.profile().allows_xai_services() && !summary.ever_used_codex {
        storage.mark_ever_used_codex(info).await?;
        summary.ever_used_codex = true;
    }
    Ok(boundary)
}

pub(crate) async fn new(
    info: &Info,
    reservation: NewSessionReservation,
    model_id: acp::ModelId,
    current_provider: ModelProvider,
    sampling_client: OaiCompatClient,
    summary_cross_provider_allowed: bool,
    storage_mode: StorageMode,
    auth_manager: Option<Arc<crate::auth::AuthManager>>,
    relay_sync: Option<crate::relay::RelaySync>,
    gateway: Option<GatewaySender>,
    session_summary_model: String,
    registry_title_sync: Option<RegistryGeneratedTitleSync>,
    session_kind: Option<String>,
) -> io::Result<PersistenceHandle> {
    new_with_reserved_root(
        grok_home(),
        info,
        reservation,
        model_id,
        current_provider,
        sampling_client,
        summary_cross_provider_allowed,
        storage_mode,
        auth_manager,
        relay_sync,
        gateway,
        session_summary_model,
        registry_title_sync,
        session_kind,
    )
    .await
}

#[cfg(test)]
async fn new_with_root(
    root_dir: PathBuf,
    info: &Info,
    model_id: acp::ModelId,
    current_provider: ModelProvider,
    sampling_client: OaiCompatClient,
    summary_cross_provider_allowed: bool,
    storage_mode: StorageMode,
    auth_manager: Option<Arc<crate::auth::AuthManager>>,
    relay_sync: Option<crate::relay::RelaySync>,
    gateway: Option<GatewaySender>,
    session_summary_model: String,
    registry_title_sync: Option<RegistryGeneratedTitleSync>,
    session_kind: Option<String>,
) -> io::Result<PersistenceHandle> {
    let reservation = NewSessionReservation::reserve(&root_dir, info)?;
    new_with_reserved_root(
        root_dir,
        info,
        reservation,
        model_id,
        current_provider,
        sampling_client,
        summary_cross_provider_allowed,
        storage_mode,
        auth_manager,
        relay_sync,
        gateway,
        session_summary_model,
        registry_title_sync,
        session_kind,
    )
    .await
}

async fn new_with_reserved_root(
    root_dir: PathBuf,
    info: &Info,
    reservation: NewSessionReservation,
    model_id: acp::ModelId,
    current_provider: ModelProvider,
    sampling_client: OaiCompatClient,
    summary_cross_provider_allowed: bool,
    storage_mode: StorageMode,
    auth_manager: Option<Arc<crate::auth::AuthManager>>,
    relay_sync: Option<crate::relay::RelaySync>,
    gateway: Option<GatewaySender>,
    session_summary_model: String,
    registry_title_sync: Option<RegistryGeneratedTitleSync>,
    session_kind: Option<String>,
) -> io::Result<PersistenceHandle> {
    if reservation.0.as_deref() != Some(session_dir_in(&root_dir, info).as_path()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "session reservation does not match target",
        ));
    }
    let _reservation = reservation;
    let storage: Box<dyn StorageAdapter> = Box::new(JsonlStorageAdapter::with_root(root_dir));

    // Initialize session in storage
    let mut summary = storage.init_session(info, model_id.clone()).await?;
    touch_worktree_for_session(info).await;

    if summary.session_kind.is_none()
        && let Some(kind) = session_kind
    {
        storage.set_session_kind_if_absent(info, kind).await?;
        summary = storage.load_summary(info).await?;
    }

    // Update model if different
    if summary.current_model_id != model_id {
        storage.update_current_model(info, &model_id).await?;
        summary.current_model_id = model_id;
    }

    let storage: Arc<dyn StorageAdapter> = Arc::from(storage);
    let provider_boundary =
        initialize_provider_boundary(storage.as_ref(), info, &mut summary, current_provider)
            .await?;
    let remote_sync = if provider_boundary.allows_xai_export() {
        init_remote_sync(&summary, storage_mode, auth_manager)?
    } else {
        None
    };
    let relay_sync = provider_boundary
        .allows_xai_export()
        .then_some(relay_sync)
        .flatten();
    let registry_title_sync = provider_boundary
        .allows_xai_export()
        .then_some(registry_title_sync)
        .flatten();

    let (handle, rx, summary_tx, disk_full_tx) = actor_channel(provider_boundary.clone());
    let info_clone = info.clone();

    tokio::task::spawn(async move {
        let persistence = SessionPersistence {
            info: info_clone,
            storage: storage.clone(),
            pending_notification: None,
            rx,
            provider_boundary,
            current_provider,
            remote_sync: remote_sync.clone(),
            created_fresh: true,
            relay_sync,
            summary: crate::session::summary::SummaryGenerator::new(
                crate::session::summary::SummaryConfig {
                    sampling_client,
                    model: session_summary_model,
                    persistence_tx: summary_tx,
                },
            ),
            summary_cross_provider_allowed,
            parent_export: None,
            registry_title_sync,
            gateway,
            disk_full_tx,
            disk_full_notified: false,
            dirty_files: Default::default(),
            pending_write_error: None,
            last_usage_live: None,
            last_usage_turn: None,
            last_incoming_turn: None,
        };
        persistence.run().await;
    });

    Ok(handle)
}

/// Create a persistence handle that writes to an explicit directory on disk.
///
/// Used for subagent child sessions whose files live under the parent's
/// session directory: `{parent_session_dir}/subagents/{subagent_id}/`.
///
/// Unlike [`new()`], this:
/// - Uses `JsonlStorageAdapter::with_explicit_session_dir()` to bypass
///   the standard `{root}/sessions/{cwd}/{id}/` path computation.
/// - Skips remote sync (subagent sessions are not synced to cloud).
/// - Skips relay sync (subagent sessions are not shared).
/// - Skips gateway (lifecycle notifications are handled by the coordinator).
pub(crate) async fn new_with_explicit_dir(
    info: &Info,
    target_dir: PathBuf,
    model_id: acp::ModelId,
    sampling_client: OaiCompatClient,
    session_summary_model: String,
) -> io::Result<PersistenceHandle> {
    new_with_explicit_dir_inner(
        info,
        target_dir,
        model_id,
        sampling_client,
        session_summary_model,
        None,
    )
    .await
}

pub(crate) async fn new_with_explicit_dir_and_parent(
    info: &Info,
    target_dir: PathBuf,
    model_id: acp::ModelId,
    sampling_client: OaiCompatClient,
    session_summary_model: String,
    parent_boundary: ProviderBoundary,
    parent_persistence_tx: Option<mpsc::UnboundedSender<PersistenceMsg>>,
) -> io::Result<PersistenceHandle> {
    new_with_explicit_dir_inner(
        info,
        target_dir,
        model_id,
        sampling_client,
        session_summary_model,
        Some((parent_boundary, parent_persistence_tx)),
    )
    .await
}

async fn new_with_explicit_dir_inner(
    info: &Info,
    target_dir: PathBuf,
    model_id: acp::ModelId,
    sampling_client: OaiCompatClient,
    session_summary_model: String,
    parent: Option<(
        ProviderBoundary,
        Option<mpsc::UnboundedSender<PersistenceMsg>>,
    )>,
) -> io::Result<PersistenceHandle> {
    let summary_path = target_dir.join("summary.json");
    let storage: Box<dyn StorageAdapter> =
        Box::new(JsonlStorageAdapter::with_explicit_session_dir(target_dir));

    let mut summary = storage.init_session(info, model_id.clone()).await?;
    touch_worktree_for_session(info).await;
    if summary
        .session_kind
        .as_deref()
        .is_none_or(|kind| kind == WORKTREE_SESSION_KIND)
    {
        summary.session_kind = Some("subagent".to_string());
        summary.source_workspace_dir = None;
    }
    let summary_json = serde_json::to_vec_pretty(&summary)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    std::fs::write(&summary_path, summary_json)?;

    if summary.current_model_id != model_id {
        storage.update_current_model(info, &model_id).await?;
        summary.current_model_id = model_id;
    }

    let storage: Arc<dyn StorageAdapter> = Arc::from(storage);
    let current_provider = sampling_client.provider();
    let mut provider_boundary =
        initialize_provider_boundary(storage.as_ref(), info, &mut summary, current_provider)
            .await?;
    let parent_export = parent.and_then(|(parent_boundary, tx)| {
        provider_boundary = provider_boundary.clone().with_parent(&parent_boundary);
        (!parent_boundary.is_ephemeral()).then_some(tx)
    });
    if !provider_boundary.allows_xai_export() && !summary.ever_used_codex {
        storage.mark_ever_used_codex(info).await?;
    }

    let (handle, rx, summary_tx, disk_full_tx) = actor_channel(provider_boundary.clone());
    let info_clone = info.clone();

    tokio::task::spawn(async move {
        let persistence = SessionPersistence {
            info: info_clone,
            storage: storage.clone(),
            pending_notification: None,
            rx,
            provider_boundary,
            current_provider,
            remote_sync: None,
            created_fresh: false,
            relay_sync: None,
            summary: crate::session::summary::SummaryGenerator::new(
                crate::session::summary::SummaryConfig {
                    sampling_client,
                    model: session_summary_model,
                    persistence_tx: summary_tx,
                },
            ),
            summary_cross_provider_allowed: false,
            parent_export,
            registry_title_sync: None,
            gateway: None,
            disk_full_tx,
            disk_full_notified: false,
            dirty_files: Default::default(),
            pending_write_error: None,
            last_usage_live: None,
            last_usage_turn: None,
            last_incoming_turn: None,
        };
        persistence.run().await;
    });

    Ok(handle)
}

pub struct PersistedInfo {
    pub summary: Summary,
    pub chat_history: Vec<ConversationItem>,
    /// All session updates (ACP updates and xAI extension updates) in chronological order
    pub updates: Vec<SessionUpdate>,
    pub plan_state: Option<TodoState>,
    pub rewind_points: Vec<RewindPoint>,
    /// Persisted session signals (None for old sessions without signals file)
    pub signals: Option<SessionSignals>,
    pub workflow_runs: Vec<crate::session::workflow::store::RestoredWorkflowRun>,
}

/// Same as PersistedInfo but without updates - for memory efficiency when streaming
pub struct PersistedInfoLight {
    pub summary: Summary,
    pub chat_history: Vec<ConversationItem>,
    pub plan_state: Option<TodoState>,
    pub plan_mode_state: Option<crate::session::plan_mode::PlanModeSnapshot>,
    /// Path to updates file for streaming reads
    pub updates_file_path: Option<std::path::PathBuf>,
    /// Adapter-owned path to `rewind_points.jsonl` for the session's
    /// `FileStateTracker` to load lazily. `None` if the backend doesn't persist
    /// rewind points to a streamable file.
    pub rewind_points_file_path: Option<std::path::PathBuf>,
    /// Persisted session signals (None for old sessions without signals file)
    pub signals: Option<SessionSignals>,
    /// Persisted announcement tracking state (None for sessions before this feature)
    pub announcement_state: Option<crate::session::announcement_state::AnnouncementState>,
    /// Persisted goal mode orchestration state (None for sessions without goal mode)
    pub goal_mode_state: Option<crate::session::goal_tracker::GoalOrchestration>,
    pub workflow_runs: Vec<crate::session::workflow::store::RestoredWorkflowRun>,
}

/// On NotFound, try pulling from backend. Returns pulled info or the original error.
async fn pull_on_miss(
    info: &Info,
    client: &crate::remote::BackendClient,
    err: io::Error,
) -> io::Result<Info> {
    if err.kind() != io::ErrorKind::NotFound {
        return Err(err);
    }
    try_pull_from_remote(info, client).await.ok_or(err)
}

#[expect(dead_code, reason = "wired when session restore flow calls load")]
pub(crate) async fn load(
    info: &Info,
    current_provider: ModelProvider,
    sampling_client: OaiCompatClient,
    storage_mode: StorageMode,
    auth_manager: Option<Arc<crate::auth::AuthManager>>,
    backend: Option<&crate::remote::BackendClient>,
    relay_sync: Option<crate::relay::RelaySync>,
    gateway: Option<GatewaySender>,
    session_summary_model: String,
    registry_title_sync: Option<RegistryGeneratedTitleSync>,
) -> io::Result<(PersistedInfo, PersistenceHandle)> {
    let root_dir = grok_home();
    let storage: Box<dyn StorageAdapter> = Box::new(JsonlStorageAdapter::with_root(root_dir));

    let (persisted, loaded_info) = match storage.load_session(info).await {
        Ok(p) => (p, info.clone()),
        Err(e) => match backend {
            Some(client) => {
                let pulled = pull_on_miss(info, client, e).await?;
                let p = storage.load_session(&pulled).await?;
                (p, pulled)
            }
            None => return Err(e),
        },
    };
    // Touch on load too: resuming must reset the worktree's gc expiry clock.
    touch_worktree_for_session(&loaded_info).await;

    let mut persisted_info = PersistedInfo {
        summary: persisted.summary,
        chat_history: persisted.chat_history,
        updates: persisted.updates,
        plan_state: persisted.plan_state,
        rewind_points: persisted.rewind_points,
        signals: persisted.signals,
        workflow_runs: persisted.workflow_runs,
    };

    let storage: Arc<dyn StorageAdapter> = Arc::from(storage);
    let provider_boundary = initialize_provider_boundary(
        storage.as_ref(),
        &loaded_info,
        &mut persisted_info.summary,
        current_provider,
    )
    .await?;
    let remote_sync = if provider_boundary.allows_xai_export() {
        init_remote_sync(&persisted_info.summary, storage_mode, auth_manager)?
    } else {
        None
    };
    let relay_sync = provider_boundary
        .allows_xai_export()
        .then_some(relay_sync)
        .flatten();
    let registry_title_sync = provider_boundary
        .allows_xai_export()
        .then_some(registry_title_sync)
        .flatten();

    let (handle, rx, summary_tx, disk_full_tx) = actor_channel(provider_boundary.clone());

    let has_title = !persisted_info.summary.display_title().is_empty();
    tokio::task::spawn(async move {
        let mut summary_gen = crate::session::summary::SummaryGenerator::new(
            crate::session::summary::SummaryConfig {
                sampling_client,
                model: session_summary_model,
                persistence_tx: summary_tx,
            },
        );
        if has_title {
            summary_gen.mark_done();
        }
        let persistence = SessionPersistence {
            info: loaded_info,
            storage: storage.clone(),
            pending_notification: None,
            rx,
            provider_boundary,
            current_provider,
            remote_sync: remote_sync.clone(),
            created_fresh: false,
            relay_sync,
            summary: summary_gen,
            summary_cross_provider_allowed: false,
            parent_export: None,
            registry_title_sync,
            gateway,
            disk_full_tx,
            disk_full_notified: false,
            dirty_files: Default::default(),
            pending_write_error: None,
            last_usage_live: None,
            last_usage_turn: None,
            last_incoming_turn: None,
        };
        persistence.run().await;
    });

    Ok((persisted_info, handle))
}

/// Like `load`, but doesn't load updates into memory.
/// Instead, provides the path to the updates file for streaming reads.
/// Use this for memory-efficient session loading when replaying updates.
pub(crate) async fn load_light(
    info: &Info,
    route_for_summary: impl FnOnce(
        &Summary,
    ) -> io::Result<(
        ModelProvider,
        Option<ModelProvider>,
        OaiCompatClient,
        String,
        bool,
    )>,
    storage_mode: StorageMode,
    auth_manager: Option<Arc<crate::auth::AuthManager>>,
    backend: Option<&crate::remote::BackendClient>,
    relay_sync: Option<crate::relay::RelaySync>,
    gateway: Option<GatewaySender>,
    registry_title_sync: Option<RegistryGeneratedTitleSync>,
) -> io::Result<(PersistedInfoLight, PersistenceHandle)> {
    load_light_with_root(
        grok_home(),
        info,
        route_for_summary,
        storage_mode,
        auth_manager,
        backend,
        relay_sync,
        gateway,
        registry_title_sync,
    )
    .await
}

async fn load_light_with_root(
    root_dir: PathBuf,
    info: &Info,
    route_for_summary: impl FnOnce(
        &Summary,
    ) -> io::Result<(
        ModelProvider,
        Option<ModelProvider>,
        OaiCompatClient,
        String,
        bool,
    )>,
    storage_mode: StorageMode,
    auth_manager: Option<Arc<crate::auth::AuthManager>>,
    backend: Option<&crate::remote::BackendClient>,
    relay_sync: Option<crate::relay::RelaySync>,
    gateway: Option<GatewaySender>,
    registry_title_sync: Option<RegistryGeneratedTitleSync>,
) -> io::Result<(PersistedInfoLight, PersistenceHandle)> {
    let storage: Box<dyn StorageAdapter> =
        Box::new(JsonlStorageAdapter::with_root(root_dir.clone()));

    let (persisted, loaded_info) = match storage.load_session_without_updates(info).await {
        Ok(p) => (p, info.clone()),
        Err(e) => match backend {
            Some(client) => {
                let pulled = pull_on_miss(info, client, e).await?;
                let p = storage.load_session_without_updates(&pulled).await?;
                (p, pulled)
            }
            None => return Err(e),
        },
    };
    // Touch on load too: resuming must reset the worktree's gc expiry clock.
    touch_worktree_for_session(&loaded_info).await;

    let updates_file_path = storage.updates_file_path(&loaded_info);
    let rewind_points_file_path = storage.rewind_points_file_path(&loaded_info);

    let mut persisted_info = PersistedInfoLight {
        summary: persisted.summary,
        chat_history: persisted.chat_history,
        plan_state: persisted.plan_state,
        plan_mode_state: persisted.plan_mode_state,
        updates_file_path,
        rewind_points_file_path,
        signals: persisted.signals,
        announcement_state: persisted.announcement_state,
        goal_mode_state: persisted.goal_mode_state,
        workflow_runs: persisted.workflow_runs,
    };

    let storage: Arc<dyn StorageAdapter> = Arc::from(storage);
    let (
        current_provider,
        persisted_provider,
        sampling_client,
        session_summary_model,
        summary_cross_provider_allowed,
    ) = route_for_summary(&persisted_info.summary)?;
    // A legacy summary may lack the monotonic marker. Preserve the persisted
    // route's boundary even when the caller selects a different startup model;
    // an unknown persisted route is insufficient provenance for export.
    if !persisted_provider.is_some_and(|provider| provider.profile().allows_xai_services())
        && !persisted_info.summary.ever_used_codex
    {
        storage.mark_ever_used_codex(&loaded_info).await?;
        persisted_info.summary.ever_used_codex = true;
    }
    let provider_boundary = initialize_provider_boundary(
        storage.as_ref(),
        &loaded_info,
        &mut persisted_info.summary,
        current_provider,
    )
    .await?;
    let remote_sync = if provider_boundary.allows_xai_export() {
        init_remote_sync(&persisted_info.summary, storage_mode, auth_manager)?
    } else {
        None
    };
    let relay_sync = provider_boundary
        .allows_xai_export()
        .then_some(relay_sync)
        .flatten();
    let registry_title_sync = provider_boundary
        .allows_xai_export()
        .then_some(registry_title_sync)
        .flatten();

    let (handle, rx, summary_tx, disk_full_tx) = actor_channel(provider_boundary.clone());

    let has_title = !persisted_info.summary.display_title().is_empty();
    tokio::task::spawn(async move {
        let mut summary_gen = crate::session::summary::SummaryGenerator::new(
            crate::session::summary::SummaryConfig {
                sampling_client,
                model: session_summary_model,
                persistence_tx: summary_tx,
            },
        );
        if has_title {
            summary_gen.mark_done();
        }
        let persistence = SessionPersistence {
            info: loaded_info,
            storage: storage.clone(),
            pending_notification: None,
            rx,
            provider_boundary,
            current_provider,
            remote_sync: remote_sync.clone(),
            created_fresh: false,
            relay_sync,
            summary: summary_gen,
            summary_cross_provider_allowed,
            parent_export: None,
            registry_title_sync,
            gateway,
            disk_full_tx,
            disk_full_notified: false,
            dirty_files: Default::default(),
            pending_write_error: None,
            last_usage_live: None,
            last_usage_turn: None,
            last_incoming_turn: None,
        };
        persistence.run().await;
    });

    Ok((persisted_info, handle))
}

/// List session summaries, optionally filtered by cwd (absolute path string).
/// Returns summaries sorted by `last_active_at` (else `updated_at`) descending.
fn recover_session_relocations_in(root: &Path) -> crate::session::storage::relocation::Result<()> {
    crate::session::storage::relocation::RelocationStorage::new(root.into()).recover_all()
}

pub async fn list_summaries(cwd: Option<&str>) -> io::Result<Vec<Summary>> {
    list_summaries_with_completeness(cwd)
        .await
        .map(|(summaries, _)| summaries)
}

/// Mutations and exports must not interpret a partial listing as a unique
/// match or a missing session.
pub async fn list_summaries_for_mutation(cwd: Option<&str>) -> io::Result<Vec<Summary>> {
    let (summaries, complete) = list_summaries_with_completeness(cwd).await?;
    if !complete {
        return Err(io::Error::other("local session discovery is incomplete"));
    }
    Ok(summaries)
}

pub(crate) async fn list_summaries_with_completeness(
    cwd: Option<&str>,
) -> io::Result<(Vec<Summary>, bool)> {
    let root_dir = crate::util::grok_home::grok_home();
    let recovery_root = root_dir.clone();
    let excluded = tokio::task::spawn_blocking(move || {
        crate::session::storage::relocation::RelocationStorage::new(recovery_root)
            .recover_all_for_listing()
    })
    .await
    .map_err(io::Error::other)?
    .map_err(io::Error::other)?;
    JsonlStorageAdapter::with_root(root_dir)
        .list_sessions_with_completeness(cwd, excluded)
        .await
}

/// Failure modes of [`delete_session_history`].
///
/// Kept distinct so callers can surface a precise message: a remote
/// failure is reported separately from a local-disk failure because the
/// remote delete runs first and aborts the whole operation (see the doc
/// on [`delete_session_history`]).
#[derive(Debug, thiserror::Error)]
pub enum DeleteSessionError {
    /// Listing local summaries (to resolve the on-disk session dir) failed.
    #[error("failed to list sessions: {0}")]
    List(#[source] io::Error),
    /// The remote (writeback) copy could not be deleted; local bits were
    /// left untouched so the operation can be retried.
    #[error("failed to delete remote session data: {0}")]
    Remote(#[source] crate::remote::client::BackendError),
    /// The local on-disk session directory could not be removed.
    #[error("failed to delete session: {0}")]
    Local(#[source] io::Error),
}

/// Where a session copy was actually removed by [`delete_session_history`].
///
/// Both fields are `false` when nothing existed to delete (still a
/// success). Callers use [`Self::any_removed`] to decide between a
/// "deleted" and a "not found" message without conflating a remote-only
/// delete with a no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SessionDeletion {
    /// A local on-disk session directory was found and removed.
    pub local_removed: bool,
    /// A remote (writeback) copy was found and removed. `false` when
    /// `needs_remote` was not set, or the remote copy was already absent
    /// (the backend returned `404`).
    pub remote_removed: bool,
}

impl SessionDeletion {
    /// `true` when a copy was removed from at least one location.
    pub fn any_removed(self) -> bool {
        self.local_removed || self.remote_removed
    }
}

/// Permanently delete a session's history: the remote (writeback) copy
/// when `needs_remote`, the local on-disk session directory, and the
/// FTS search-index entry.
///
/// Idempotent: a session that is missing locally (e.g. remote-only)
/// still succeeds, and a remote `404` (copy already gone) is treated as
/// success rather than an error. When `needs_remote` is set the remote
/// delete runs *first* and is authoritative — only on its success (or a
/// `404`) are the local bits removed. This ordering prevents a partial
/// delete where the local copy is nuked but the remote copy lingers and
/// re-appears on the next session list.
///
/// Returns a [`SessionDeletion`] recording which copies (local / remote)
/// were actually removed; both fields `false` means nothing existed
/// (still `Ok`).
pub async fn delete_session_history(
    session_id: &str,
    cwd: Option<&str>,
    needs_remote: bool,
    auth_manager: Arc<crate::auth::AuthManager>,
) -> Result<SessionDeletion, DeleteSessionError> {
    let sid = acp::SessionId::new(Arc::from(session_id));

    // Resolve the local session info, scoping to cwd if provided. A
    // remote-only session won't be found here — that's fine, the remote
    // delete (if applicable) still runs.
    let summaries = list_summaries_for_mutation(cwd)
        .await
        .map_err(DeleteSessionError::List)?;
    let local_info = summaries
        .iter()
        .find(|s| s.info.id == sid)
        .map(|s| s.info.clone());

    // Remote delete first (authoritative for cloud history). A genuine
    // failure aborts before any local mutation so the row does not
    // reappear; a `404` means the copy is already gone, so deletion stays
    // idempotent and falls through to local cleanup.
    let remote_removed = if needs_remote {
        let result = crate::remote::client::BackendClient::new()
            .with_auth_manager(auth_manager)
            .delete_session_data(session_id)
            .await;
        classify_remote_delete(result)?
    } else {
        false
    };

    let removed = match local_info {
        Some(info) => {
            JsonlStorageAdapter::default()
                .delete_session(&info)
                .await
                .map_err(DeleteSessionError::Local)?;
            Some(info)
        }
        None => None,
    };
    let local_removed = removed.is_some();

    // Evict whenever this delete removed the session, and also when no workspace was named, since
    // that row outlives the directory and nothing else prunes it while search is off. A delete
    // scoped to a workspace that held nothing leaves the row alone, because the session lives in
    // another workspace.
    if local_removed || cwd.is_none() {
        crate::session::storage::search::evict_session(
            &crate::util::grok_home::grok_home(),
            session_id,
        )
        .await;
    }
    // The eviction above is a point in time. Queue the indexer as well so an upsert already under
    // way, which would otherwise write the row back, is followed by a re-read that finds nothing.
    if let Some(info) = removed {
        crate::session::storage::search::notify_session_updated(&info.id.to_string(), &info.cwd);
    }

    Ok(SessionDeletion {
        local_removed,
        remote_removed,
    })
}

/// Classify a remote `delete_session_data` result, reporting whether a
/// remote copy was actually removed: a `2xx` means a copy was deleted
/// (`Ok(true)`), a `404` means it was already gone so deletion stays
/// idempotent (`Ok(false)`), and any other backend error aborts the
/// delete (`Err`) so local bits are left untouched and it can be retried.
fn classify_remote_delete(
    result: Result<(), crate::remote::client::BackendError>,
) -> Result<bool, DeleteSessionError> {
    use crate::remote::client::BackendError;
    match result {
        Ok(()) => Ok(true),
        Err(BackendError::RequestFailed { status: 404, .. }) => Ok(false),
        Err(e) => Err(DeleteSessionError::Remote(e)),
    }
}

#[cfg(test)]
#[path = "persistence_tests.rs"]
mod durable_update_tests;

#[cfg(test)]
mod delete_session_history_tests {
    use super::{DeleteSessionError, SessionDeletion, classify_remote_delete};
    use crate::remote::client::BackendError;

    #[test]
    fn remote_ok_reports_removed() {
        assert!(
            classify_remote_delete(Ok(())).unwrap(),
            "a 2xx delete must report that a remote copy was removed"
        );
    }

    #[test]
    fn remote_404_is_treated_as_already_deleted() {
        let removed = classify_remote_delete(Err(BackendError::RequestFailed {
            status: 404,
            body: "not found".into(),
        }))
        .expect("a 404 means the remote copy is gone — deletion must stay idempotent");
        assert!(
            !removed,
            "a 404 must report that nothing was removed remotely"
        );
    }

    #[test]
    fn remote_non_404_request_failure_aborts() {
        let res = classify_remote_delete(Err(BackendError::RequestFailed {
            status: 500,
            body: "boom".into(),
        }));
        assert!(matches!(res, Err(DeleteSessionError::Remote(_))));
    }

    #[test]
    fn remote_auth_failure_aborts() {
        let res = classify_remote_delete(Err(BackendError::Auth("denied".into())));
        assert!(matches!(res, Err(DeleteSessionError::Remote(_))));
    }

    #[test]
    fn any_removed_reflects_either_location() {
        assert!(!SessionDeletion::default().any_removed());
        assert!(
            SessionDeletion {
                local_removed: true,
                remote_removed: false,
            }
            .any_removed()
        );
        assert!(
            SessionDeletion {
                local_removed: false,
                remote_removed: true,
            }
            .any_removed(),
            "a remote-only delete must count as removed"
        );
    }
}

/// List the `limit` most recently modified session summaries across all
/// workspaces. Uses stat-based mtime sorting to avoid reading every
/// summary file on disk; final order uses `last_active_at` else `updated_at`.
pub async fn list_recent_summaries(limit: usize) -> io::Result<Vec<Summary>> {
    let root_dir = crate::util::grok_home::grok_home();
    let recovery_root = root_dir.clone();
    let excluded = tokio::task::spawn_blocking(move || {
        crate::session::storage::relocation::RelocationStorage::new(recovery_root)
            .recover_all_for_listing()
    })
    .await
    .map_err(io::Error::other)?
    .map_err(io::Error::other)?;
    JsonlStorageAdapter::with_root(root_dir)
        .list_sessions_recent_with_exclusions(limit, excluded)
        .await
}

// Session folder TTL cleanup

/// Guard ensuring session cleanup runs at most once per process.
static CLEANUP_SESSIONS_ONCE: std::sync::Once = std::sync::Once::new();

/// Walk `~/.opengrok/sessions/` and delete files with mtime older than `ttl_days`.
/// Removes empty session directories after file cleanup.
/// Skips `skip_session_dir` if provided (current session).
///
/// This is a **synchronous** function intended to be called via
/// `tokio::task::spawn_blocking` so it runs on the thread pool and
/// never competes with the agent's single-threaded `LocalSet`.
pub(crate) fn cleanup_stale_sessions(skip_session_dir: Option<&Path>) {
    CLEANUP_SESSIONS_ONCE.call_once(|| {
        let Some(ttl_days) = resolve_cleanup_ttl_days() else {
            return;
        };
        let root = grok_home();
        if let Err(error) = recover_session_relocations_in(&root) {
            tracing::error!(%error, "session relocation recovery failed before TTL cleanup");
            return;
        }
        let sessions_root = root.join("sessions");
        let relocation_view = match storage_view(&sessions_root) {
            Ok(view) => view,
            Err(error) => {
                tracing::error!(%error, "session relocation snapshot failed before TTL cleanup");
                return;
            }
        };

        tracing::info!(
            target: "xai_grok_shell::session::persistence",
            sessions_root = %sessions_root.display(),
            ttl_days,
            skip = ?skip_session_dir.map(|p| p.display().to_string()),
            "SESSION_CLEANUP_START: scanning for stale session files"
        );

        let stats = cleanup_stale_sessions_inner(
            &sessions_root,
            ttl_days,
            skip_session_dir,
            &relocation_view,
            &root,
            CleanupLevel::SessionsRoot,
        );

        tracing::info!(
            target: "xai_grok_shell::session::persistence",
            sessions_root = %sessions_root.display(),
            files_deleted = stats.files_deleted,
            dirs_removed = stats.dirs_removed,
            errors = stats.errors,
            "SESSION_CLEANUP_DONE"
        );
    });
}

pub(crate) fn session_sweep_done() -> bool {
    CLEANUP_SESSIONS_ONCE.is_completed()
}

/// Bumps `summary.json`'s mtime so `session_last_activity` sees the attach that is about to
/// read this dir. Must run synchronously before the sweep is spawned: the sweep's live-dir
/// exclusion only covers one dir in one process, and neither `load_light` nor `init_session`
/// rewrites the summary. A dir without a summary (fresh `session/new`, stub) has nothing to bump.
pub(crate) fn mark_session_live(session_dir: &Path) {
    let summary = session_dir.join("summary.json");
    let Ok(metadata) = std::fs::symlink_metadata(&summary) else {
        return;
    };
    if !metadata.file_type().is_file() {
        return;
    }
    // Write access is required for `set_modified` on Windows; nothing is written
    let touched = std::fs::OpenOptions::new()
        .write(true)
        .open(&summary)
        .and_then(|file| file.set_modified(std::time::SystemTime::now()));
    if let Err(error) = touched {
        tracing::debug!(
            target: "xai_grok_shell::session::persistence",
            file = %summary.display(),
            %error,
            "SESSION_MARK_LIVE_ERROR"
        );
    }
}

/// Config load failure is `None` (no sweep), not a fallback TTL.
fn resolve_cleanup_ttl_days() -> Option<u32> {
    match crate::config::ConfigLayers::load() {
        Ok(layers) => {
            let ttl = cleanup_ttl_days_from_effective(&layers.effective_config_disk_only());
            if ttl.is_none() {
                tracing::info!(
                    target: "xai_grok_shell::session::persistence",
                    "SESSION_CLEANUP_SKIPPED: no positive [storage] cleanup_ttl_days"
                );
            }
            ttl
        }
        Err(error) => {
            tracing::info!(
                target: "xai_grok_shell::session::persistence",
                %error,
                "SESSION_CLEANUP_SKIPPED: config load failed"
            );
            None
        }
    }
}

fn cleanup_ttl_days_from_effective(effective: &toml::Value) -> Option<u32> {
    effective
        .get("storage")
        .and_then(|storage| storage.get("cleanup_ttl_days"))
        .and_then(toml::Value::as_integer)
        .and_then(|days| u32::try_from(days).ok())
        .filter(|&days| days > 0)
}

#[cfg(test)]
mod cleanup_ttl_tests {
    use super::cleanup_ttl_days_from_effective;

    fn storage_ttl(value: toml::Value) -> toml::Value {
        let mut storage = toml::map::Map::new();
        storage.insert("cleanup_ttl_days".to_string(), value);
        let mut root = toml::map::Map::new();
        root.insert("storage".to_string(), toml::Value::Table(storage));
        toml::Value::Table(root)
    }

    #[test]
    fn cleanup_ttl_days_from_effective_requires_a_positive_integer() {
        let empty = toml::Value::Table(toml::map::Map::new());
        for (cfg, expected) in [
            (empty, None),
            (storage_ttl(toml::Value::Integer(0)), None),
            (storage_ttl(toml::Value::Integer(-1)), None),
            (storage_ttl(toml::Value::Integer(30)), Some(30)),
        ] {
            assert_eq!(expected, cleanup_ttl_days_from_effective(&cfg), "{cfg}");
        }
    }
}

#[derive(Default)]
struct CleanupStats {
    files_deleted: u32,
    dirs_removed: u32,
    errors: u32,
}

#[derive(Clone, Copy)]
enum CleanupLevel {
    SessionsRoot,
    Cwd,
    Session,
}

/// Recursive cleanup: delete stale files, then rmdir empty dirs (post-order).
fn cleanup_stale_sessions_inner(
    root: &Path,
    ttl_days: u32,
    skip: Option<&Path>,
    relocation_view: &crate::session::storage::relocation::RelocationView,
    grok_home: &Path,
    level: CleanupLevel,
) -> CleanupStats {
    let mut stats = CleanupStats::default();

    if root
        .file_name()
        .is_some_and(|name| name.to_string_lossy().starts_with('.'))
    {
        return stats;
    }
    if let Some(skip_dir) = skip
        && root == skip_dir
    {
        return stats;
    }

    let Ok(entries) = std::fs::read_dir(root) else {
        return stats;
    };

    for entry_result in entries {
        let entry = match entry_result {
            Ok(e) => e,
            Err(e) => {
                tracing::debug!(
                    target: "xai_grok_shell::session::persistence",
                    error = %e,
                    "SESSION_CLEANUP_READ_ERROR"
                );
                stats.errors += 1;
                continue;
            }
        };
        let path = entry.path();

        if let Some(skip_dir) = skip
            && path == skip_dir
        {
            continue;
        }

        let metadata = match std::fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(_) => {
                stats.errors += 1;
                continue;
            }
        };
        if metadata.file_type().is_dir() && !metadata.file_type().is_symlink() {
            if matches!(level, CleanupLevel::SessionsRoot)
                && relocation_view.protects_cwd_dir(&path)
            {
                continue;
            }
            let lease = if matches!(level, CleanupLevel::Cwd) {
                let summary = path.join("summary.json");
                let summary_type = match std::fs::symlink_metadata(&summary) {
                    Ok(metadata) => metadata,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        let child_stats = cleanup_stale_sessions_inner(
                            &path,
                            ttl_days,
                            skip,
                            relocation_view,
                            grok_home,
                            CleanupLevel::Session,
                        );
                        stats.files_deleted += child_stats.files_deleted;
                        stats.dirs_removed += child_stats.dirs_removed;
                        stats.errors += child_stats.errors;
                        if child_stats.files_deleted > 0 && std::fs::remove_dir(&path).is_ok() {
                            stats.dirs_removed += 1;
                        }
                        continue;
                    }
                    Err(error) => {
                        stats.errors += 1;
                        tracing::debug!(
                            target: "xai_grok_shell::session::persistence",
                            path = %summary.display(),
                            %error,
                            "SESSION_CLEANUP_METADATA_ERROR"
                        );
                        continue;
                    }
                };
                if !summary_type.file_type().is_file() || summary_type.file_type().is_symlink() {
                    continue;
                }
                let Some(id) = path.file_name().and_then(|name| name.to_str()) else {
                    continue;
                };
                let storage = crate::session::storage::relocation::RelocationStorage::new(
                    grok_home.to_path_buf(),
                );
                let Ok(lease) = storage.acquire(id) else {
                    continue;
                };
                match storage.read_journal(id) {
                    Err(crate::session::storage::relocation::RelocationError::JournalMissing(
                        _,
                    )) => Some(lease),
                    _ => continue,
                }
            } else {
                None
            };
            let next = match level {
                CleanupLevel::SessionsRoot => CleanupLevel::Cwd,
                CleanupLevel::Cwd | CleanupLevel::Session => CleanupLevel::Session,
            };
            let child_stats = cleanup_stale_sessions_inner(
                &path,
                ttl_days,
                skip,
                relocation_view,
                grok_home,
                next,
            );
            stats.files_deleted += child_stats.files_deleted;
            stats.dirs_removed += child_stats.dirs_removed;
            stats.errors += child_stats.errors;

            // Only attempt remove_dir if this subtree actually had stale
            // files deleted in this pass. Otherwise we risk removing dirs
            // that were deliberately created for use by concurrent sessions.
            if child_stats.files_deleted > 0 && std::fs::remove_dir(&path).is_ok() {
                stats.dirs_removed += 1;
                tracing::debug!(
                    target: "xai_grok_shell::session::persistence",
                    dir = %path.display(),
                    "SESSION_CLEANUP_RMDIR"
                );
            }
            drop(lease);
        } else if let Ok(mtime) = metadata.modified()
            && is_stale(mtime, ttl_days)
        {
            if std::fs::remove_file(&path).is_ok() {
                stats.files_deleted += 1;
                tracing::debug!(
                    target: "xai_grok_shell::session::persistence",
                    file = %path.display(),
                    "SESSION_CLEANUP_DELETE"
                );
            } else {
                stats.errors += 1;
            }
        }
    }

    stats
}

fn is_stale(mtime: std::time::SystemTime, ttl_days: u32) -> bool {
    let ttl = std::time::Duration::from_secs(u64::from(ttl_days) * 86400);
    mtime.elapsed().is_ok_and(|age| age > ttl)
}

#[cfg(test)]
mod agent_name_persistence_tests {
    use super::*;

    #[test]
    fn summary_round_trips_agent_name_through_json() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.set_agent(PersistedAgent::Named("cursor".into()));

        let json = serde_json::to_string(&summary).unwrap();
        let deserialized: Summary = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.agent_name(), Some("cursor"));
    }

    #[test]
    fn summary_deserializes_without_agent_name_backward_compat() {
        // Simulate an old summary.json that lacks agent_name — must still
        // deserialize successfully (serde default → None).
        let json = r#"{
            "info": { "id": "old-session", "cwd": "/tmp" },
            "session_summary": "",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 0,
            "num_chat_messages": 0,
            "current_model_id": "test-model"
        }"#;
        let summary: Summary = serde_json::from_str(json).unwrap();
        assert!(
            summary.agent_name().is_none(),
            "old summaries without agent_name should deserialize as None"
        );
    }

    #[test]
    fn summary_skips_none_agent_name_in_serialized_json() {
        let summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        let json = serde_json::to_string(&summary).unwrap();
        assert!(
            !json.contains("agent_name"),
            "None agent_name should not appear in serialized JSON"
        );
    }

    #[test]
    fn summary_includes_agent_name_when_set() {
        let mut summary = Summary::new(
            &Info {
                id: acp::SessionId::new("test"),
                cwd: "/tmp".into(),
            },
            default_model_id(),
        )
        .unwrap();
        summary.set_agent(PersistedAgent::Named("cursor".into()));
        let json = serde_json::to_string(&summary).unwrap();
        assert!(json.contains("agent_name"));
        assert!(json.contains("cursor"));
    }

    #[test]
    fn summary_round_trips_various_agent_names() {
        for name in [
            "cursor",
            "grok-build",
            "grok-build-plan",
            "codex",
            "browser-use",
        ] {
            let mut summary = Summary::new(
                &Info {
                    id: acp::SessionId::new("test"),
                    cwd: "/tmp".into(),
                },
                default_model_id(),
            )
            .unwrap();
            summary.set_agent(PersistedAgent::Named(name.into()));

            let json = serde_json::to_string(&summary).unwrap();
            let deserialized: Summary = serde_json::from_str(&json).unwrap();
            assert_eq!(
                deserialized.agent_name(),
                Some(name),
                "round-trip failed for agent_name={name}"
            );
        }
    }

    #[test]
    fn summary_with_agent_name_in_full_json() {
        // Verify agent_name deserializes correctly alongside all other fields.
        let json = r#"{
            "info": { "id": "full-session", "cwd": "/tmp" },
            "session_summary": "test session",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 10,
            "num_chat_messages": 5,
            "current_model_id": "cursor-model",
            "agent_name": "cursor",
            "generated_title": "Fix editor mode",
            "head_branch": "main"
        }"#;
        let summary: Summary = serde_json::from_str(json).unwrap();
        assert_eq!(summary.agent_name(), Some("cursor"));
        assert_eq!(summary.current_model_id.0.as_ref(), "cursor-model");
        assert_eq!(summary.generated_title.as_deref(), Some("Fix editor mode"));
    }
}

#[cfg(test)]
mod collect_session_files_tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn collects_top_level_files_with_flat_names() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("chat_history.jsonl"), b"line1\nline2").unwrap();
        fs::write(dir.path().join("summary.json"), b"{}").unwrap();

        let mut files = Vec::new();
        collect_session_files_recursive(dir.path(), dir.path(), &mut files).unwrap();

        files.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].name, "chat_history.jsonl");
        assert_eq!(files[0].data, b"line1\nline2");
        assert_eq!(files[1].name, "summary.json");
        assert_eq!(files[1].data, b"{}");
    }

    #[test]
    fn trims_oversized_terminal_logs_to_both_ends_but_never_caps_other_files() {
        let dir = TempDir::new().unwrap();
        let cap = archive_logs::MAX_ARCHIVED_LOG_BYTES as usize;
        fs::create_dir(dir.path().join("terminal")).unwrap();
        fs::create_dir(dir.path().join("images")).unwrap();
        let big_log = [vec![b'h'; cap], vec![b't'; cap]].concat();
        fs::write(dir.path().join("terminal/big.log"), &big_log).unwrap();
        fs::write(dir.path().join("terminal/small.log"), b"ok").unwrap();
        for name in ["images/big.png", "chat_history.jsonl"] {
            fs::File::create(dir.path().join(name))
                .unwrap()
                .set_len(cap as u64 + 1)
                .unwrap();
        }

        let mut files = Vec::new();
        collect_session_files_recursive(dir.path(), dir.path(), &mut files).unwrap();
        files.sort_by(|a, b| a.name.cmp(&b.name));

        let sizes: Vec<_> = files
            .iter()
            .map(|f| (f.name.as_str(), f.data.len()))
            .collect();
        assert_eq!(
            sizes,
            [
                ("chat_history.jsonl", cap + 1),
                ("images/big.png", cap + 1),
                ("terminal/big.log", cap + archive_logs::TRIM_MARKER.len()),
                ("terminal/small.log", 2),
            ]
        );
        let trimmed = &files[2].data;
        assert!(trimmed.starts_with(&vec![b'h'; cap / 2]));
        assert!(trimmed.ends_with(&vec![b't'; cap / 2]));
    }

    #[cfg(unix)]
    #[test]
    fn ignores_a_symlinked_terminal_dir() {
        let dir = TempDir::new().unwrap();
        let elsewhere = TempDir::new().unwrap();
        fs::write(elsewhere.path().join("outside.log"), b"not session data").unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), dir.path().join("terminal")).unwrap();
        fs::write(dir.path().join("summary.json"), b"{}").unwrap();

        let mut files = Vec::new();
        collect_session_files_recursive(dir.path(), dir.path(), &mut files).unwrap();

        let names: Vec<_> = files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["summary.json"]);
    }

    #[cfg(unix)]
    #[test]
    fn excludes_draft_hardlinks_and_symlinked_files_from_archives() {
        let dir = TempDir::new().unwrap();
        let elsewhere = TempDir::new().unwrap();
        let draft = dir.path().join("feedback_drafts.json");
        fs::write(&draft, b"private draft").unwrap();
        fs::hard_link(&draft, dir.path().join("innocent.json")).unwrap();
        fs::create_dir(dir.path().join("terminal")).unwrap();
        fs::hard_link(&draft, dir.path().join("terminal/copy.log")).unwrap();
        fs::write(elsewhere.path().join("outside"), b"outside").unwrap();
        std::os::unix::fs::symlink(elsewhere.path().join("outside"), dir.path().join("link"))
            .unwrap();
        fs::write(dir.path().join("summary.json"), b"{}").unwrap();

        let mut files = Vec::new();
        collect_session_files_recursive(dir.path(), dir.path(), &mut files).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].name, "summary.json");
    }

    #[test]
    fn admits_newest_terminal_logs_until_the_copy_budget_is_spent() {
        use std::time::{Duration, SystemTime};

        let dir = TempDir::new().unwrap();
        let terminal = dir.path().join("terminal");
        fs::create_dir(&terminal).unwrap();
        let per_log = archive_logs::MAX_ARCHIVED_LOG_BYTES;
        let fits = (archive_logs::MAX_ARCHIVED_TERMINAL_BYTES / per_log) as usize;
        let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        for i in 0..=fits {
            let log = fs::File::create(terminal.join(format!("{i:02}.log"))).unwrap();
            log.set_len(per_log).unwrap();
            log.set_modified(t0 + Duration::from_secs(i as u64))
                .unwrap();
        }

        let mut files = Vec::new();
        collect_session_files_recursive(dir.path(), dir.path(), &mut files).unwrap();

        let mut names: Vec<_> = files.iter().map(|f| f.name.clone()).collect();
        names.sort_unstable();
        let newest: Vec<_> = (1..=fits).map(|i| format!("terminal/{i:02}.log")).collect();
        assert_eq!(names, newest, "the oldest log is the one left out");
    }

    #[test]
    fn collects_subdirectory_files_with_relative_paths() {
        let dir = TempDir::new().unwrap();
        let prompts_dir = dir.path().join("prompts");
        fs::create_dir(&prompts_dir).unwrap();
        fs::write(prompts_dir.join("prompt_0.txt"), b"long prompt content").unwrap();
        fs::write(prompts_dir.join("prompt_1.txt"), b"another long prompt").unwrap();
        fs::write(dir.path().join("summary.json"), b"{}").unwrap();

        let mut files = Vec::new();
        collect_session_files_recursive(dir.path(), dir.path(), &mut files).unwrap();

        files.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(files.len(), 3);
        assert_eq!(files[0].name, "prompts/prompt_0.txt");
        assert_eq!(files[0].data, b"long prompt content");
        assert_eq!(files[1].name, "prompts/prompt_1.txt");
        assert_eq!(files[2].name, "summary.json");
    }

    #[test]
    fn collects_nested_subdirectories() {
        let dir = TempDir::new().unwrap();
        let deep = dir.path().join("a").join("b");
        fs::create_dir_all(&deep).unwrap();
        fs::write(deep.join("deep.txt"), b"deep").unwrap();
        fs::write(dir.path().join("top.txt"), b"top").unwrap();

        let mut files = Vec::new();
        collect_session_files_recursive(dir.path(), dir.path(), &mut files).unwrap();

        files.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].name, "a/b/deep.txt");
        assert_eq!(files[1].name, "top.txt");
    }

    #[test]
    fn nonexistent_directory_returns_empty() {
        let dir = TempDir::new().unwrap();
        let missing = dir.path().join("does_not_exist");

        let mut files = Vec::new();
        collect_session_files_recursive(&missing, &missing, &mut files).unwrap();

        assert!(files.is_empty());
    }

    #[test]
    fn empty_directory_returns_empty() {
        let dir = TempDir::new().unwrap();

        let mut files = Vec::new();
        collect_session_files_recursive(dir.path(), dir.path(), &mut files).unwrap();

        assert!(files.is_empty());
    }

    #[test]
    fn skips_empty_subdirectories() {
        let dir = TempDir::new().unwrap();
        fs::create_dir(dir.path().join("empty_subdir")).unwrap();
        fs::write(dir.path().join("file.txt"), b"data").unwrap();

        let mut files = Vec::new();
        collect_session_files_recursive(dir.path(), dir.path(), &mut files).unwrap();

        assert_eq!(files.len(), 1);
        assert_eq!(files[0].name, "file.txt");
    }
}

#[cfg(test)]
mod session_exists_tests {
    use super::session_exists_in_root;
    use std::fs;
    use tempfile::TempDir;

    fn make_root() -> TempDir {
        TempDir::new().unwrap()
    }

    #[test]
    fn returns_false_when_root_does_not_exist() {
        let root = std::path::PathBuf::from("/nonexistent/grok/sessions");
        assert!(!session_exists_in_root("any-id", &root));
    }

    #[test]
    fn returns_false_when_root_is_empty() {
        let tmp = make_root();
        let root = tmp.path().join("sessions");
        fs::create_dir_all(&root).unwrap();
        assert!(!session_exists_in_root("my-session", &root));
    }

    #[test]
    fn returns_true_when_session_dir_exists_under_any_cwd() {
        let tmp = make_root();
        let root = tmp.path().join("sessions");
        // Simulate sessions/<encoded-cwd>/<session-id>/
        let session_dir = root.join("some_cwd_dir").join("my-session-id");
        fs::create_dir_all(&session_dir).unwrap();
        fs::write(session_dir.join("summary.json"), b"{}").unwrap();

        assert!(session_exists_in_root("my-session-id", &root));
    }

    #[test]
    fn returns_false_when_session_id_is_a_file_not_a_dir() {
        let tmp = make_root();
        let root = tmp.path().join("sessions");
        let cwd_dir = root.join("some_cwd_dir");
        fs::create_dir_all(&cwd_dir).unwrap();
        // Create a file instead of a directory with the session id name
        fs::write(cwd_dir.join("my-session-id"), b"").unwrap();

        assert!(!session_exists_in_root("my-session-id", &root));
    }

    #[test]
    fn returns_false_for_different_session_id() {
        let tmp = make_root();
        let root = tmp.path().join("sessions");
        let session_dir = root.join("some_cwd_dir").join("session-a");
        fs::create_dir_all(&session_dir).unwrap();

        assert!(!session_exists_in_root("session-b", &root));
    }

    #[test]
    fn finds_session_across_multiple_cwd_dirs() {
        let tmp = make_root();
        let root = tmp.path().join("sessions");
        // Two persisted sessions under different cwd directories.
        let other = root.join("cwd1").join("other-session");
        let target = root.join("cwd2").join("target-session");
        fs::create_dir_all(&other).unwrap();
        fs::create_dir_all(&target).unwrap();
        fs::write(other.join("summary.json"), b"{}").unwrap();
        fs::write(target.join("summary.json"), b"{}").unwrap();

        assert!(session_exists_in_root("target-session", &root));
        assert!(!session_exists_in_root("missing-session", &root));
    }
}

#[cfg(test)]
mod find_summary_by_session_id_tests {
    use super::find_summary_by_session_id_in_root;
    use std::fs;
    use tempfile::TempDir;

    fn write_summary(root: &std::path::Path, cwd_dir: &str, session_id: &str, json: &str) {
        let dir = root.join(cwd_dir).join(session_id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("summary.json"), json).unwrap();
    }

    fn minimal_summary(head_commit: &str, head_branch: &str) -> String {
        serde_json::json!({
            "info": { "id": "test-session", "cwd": "/tmp" },
            "session_summary": "",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 0,
            "current_model_id": "grok-3",
            "head_commit": head_commit,
            "head_branch": head_branch
        })
        .to_string()
    }

    #[test]
    fn returns_none_when_root_missing() {
        let result =
            find_summary_by_session_id_in_root("any", &std::path::PathBuf::from("/nonexistent"));
        assert!(result.is_none());
    }

    #[test]
    fn returns_none_when_no_matching_session() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        write_summary(&root, "cwd1", "other-id", &minimal_summary("abc", "main"));
        assert!(find_summary_by_session_id_in_root("missing-id", &root).is_none());
    }

    #[test]
    fn finds_summary_across_cwd_dirs() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        write_summary(
            &root,
            "encoded_cwd",
            "target-session",
            &minimal_summary("deadbeef", "feature/x"),
        );

        let found = find_summary_by_session_id_in_root("target-session", &root).unwrap();
        assert_eq!(found.head_commit.as_deref(), Some("deadbeef"));
        assert_eq!(found.head_branch.as_deref(), Some("feature/x"));
    }

    #[test]
    fn skips_malformed_summary() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        // Write invalid JSON
        let dir = root.join("cwd1").join("bad-session");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("summary.json"), b"not-json").unwrap();

        assert!(find_summary_by_session_id_in_root("bad-session", &root).is_none());
    }
}

#[cfg(test)]
mod resumed_sandbox_profile_tests {
    use super::{
        RecentSessionSelection, RelocationError, RelocationView,
        most_recent_local_summary_for_cwd_in_root, most_recent_local_summary_for_cwd_in_view,
        read_summary_from_dir, resumed_session_sandbox_profile_in_root,
    };
    use std::{fs, io};
    use tempfile::TempDir;

    /// Write a session summary under the *encoded* cwd dir (matching how the
    /// resume helpers locate sessions). `sandbox_profile` is included only when
    /// `Some`, mirroring older summaries that predate the field.
    fn write_session(
        root: &std::path::Path,
        cwd: &str,
        session_id: &str,
        updated_at: &str,
        last_active_at: Option<&str>,
        sandbox_profile: Option<&str>,
        hidden: bool,
    ) {
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let dir = root.join(&encoded).join(session_id);
        fs::create_dir_all(&dir).unwrap();
        let mut summary = serde_json::json!({
            "info": { "id": session_id, "cwd": cwd },
            "session_summary": "",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": updated_at,
            "num_messages": 0,
            "current_model_id": "grok-3",
        });
        if let Some(la) = last_active_at {
            summary["last_active_at"] = serde_json::Value::String(la.to_string());
        }
        if let Some(profile) = sandbox_profile {
            summary["sandbox_profile"] = serde_json::Value::String(profile.to_string());
        }
        if hidden {
            summary["hidden"] = serde_json::Value::Bool(true);
        }
        fs::write(dir.join("summary.json"), summary.to_string()).unwrap();
    }

    #[test]
    fn explicit_id_returns_persisted_profile() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        write_session(
            &root,
            "/work/a",
            "sess-1",
            "2026-01-01T00:00:00Z",
            None,
            Some("strict"),
            false,
        );

        assert_eq!(
            resumed_session_sandbox_profile_in_root(Some("sess-1"), None, &root),
            Some("strict".to_string())
        );
    }

    #[test]
    fn explicit_id_without_persisted_profile_is_none() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        // Older session, created before the field existed.
        write_session(
            &root,
            "/work/a",
            "sess-old",
            "2026-01-01T00:00:00Z",
            None,
            None,
            false,
        );

        assert_eq!(
            resumed_session_sandbox_profile_in_root(Some("sess-old"), None, &root),
            None
        );
    }

    #[test]
    fn explicit_remote_id_resolves_local_child_profile() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/work/remote";
        // A remote session restored into a local child: the child has a fresh
        // id and records `parent_session_id` = the remote id.
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let dir = root.join(&encoded).join("local-child");
        fs::create_dir_all(&dir).unwrap();
        let summary = serde_json::json!({
            "info": { "id": "local-child", "cwd": cwd },
            "session_summary": "",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "num_messages": 0,
            "current_model_id": "grok-3",
            "parent_session_id": "remote-xyz",
            "sandbox_profile": "workspace",
        });
        fs::write(dir.join("summary.json"), summary.to_string()).unwrap();

        // No session dir is named "remote-xyz"; resolve via the child (cwd-scoped).
        assert_eq!(
            resumed_session_sandbox_profile_in_root(Some("remote-xyz"), Some(cwd), &root),
            Some("workspace".to_string())
        );
        // Without a cwd the child can't be located -> None.
        assert_eq!(
            resumed_session_sandbox_profile_in_root(Some("remote-xyz"), None, &root),
            None
        );
    }

    #[test]
    fn empty_or_missing_id_and_no_cwd_is_none() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        assert_eq!(
            resumed_session_sandbox_profile_in_root(Some(""), None, &root),
            None
        );
        assert_eq!(
            resumed_session_sandbox_profile_in_root(None, None, &root),
            None
        );
    }

    #[test]
    fn most_recent_cwd_picks_latest_session_profile() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/work/proj";
        write_session(
            &root,
            cwd,
            "older",
            "2026-01-01T00:00:00Z",
            None,
            Some("workspace"),
            false,
        );
        write_session(
            &root,
            cwd,
            "newer",
            "2026-06-01T00:00:00Z",
            None,
            Some("off"),
            false,
        );

        assert_eq!(
            most_recent_local_summary_for_cwd_in_root(cwd, &root)
                .unwrap()
                .info
                .id
                .0
                .to_string(),
            "newer"
        );
        assert_eq!(
            resumed_session_sandbox_profile_in_root(None, Some(cwd), &root),
            Some("off".to_string())
        );
    }

    #[test]
    fn most_recent_cwd_skips_corrupt_summary() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/work/proj";
        write_session(
            &root,
            cwd,
            "valid",
            "2026-06-01T00:00:00Z",
            None,
            Some("workspace"),
            false,
        );
        let corrupt_dir = root
            .join(crate::util::grok_home::encode_cwd_dirname(cwd))
            .join("corrupt");
        fs::create_dir_all(&corrupt_dir).unwrap();
        fs::write(corrupt_dir.join("summary.json"), b"not-json").unwrap();

        let picked = most_recent_local_summary_for_cwd_in_root(cwd, &root).unwrap();
        assert_eq!(picked.info.id.0.as_ref(), "valid");
    }

    #[test]
    fn most_recent_cwd_skips_raced_not_found() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/work/proj";
        write_session(
            &root,
            cwd,
            "valid",
            "2026-06-01T00:00:00Z",
            None,
            Some("workspace"),
            false,
        );
        write_session(
            &root,
            cwd,
            "removed",
            "2026-07-01T00:00:00Z",
            None,
            Some("strict"),
            false,
        );
        let view = RelocationView::load_for_sessions_root(&root).unwrap();

        let picked = most_recent_local_summary_for_cwd_in_view(
            cwd,
            &view,
            |session_dir| {
                if session_dir.ends_with("removed") {
                    Err(RelocationError::Io {
                        operation: "read",
                        path: session_dir.join("summary.json"),
                        source: io::Error::new(io::ErrorKind::NotFound, "injected"),
                    })
                } else {
                    read_summary_from_dir(session_dir)
                }
            },
            RecentSessionSelection::Interactive,
        )
        .unwrap()
        .unwrap();
        assert_eq!(picked.info.id.0.as_ref(), "valid");
    }

    #[test]
    fn most_recent_cwd_skips_unreadable_summary() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/work/proj";
        write_session(
            &root,
            cwd,
            "older",
            "2026-01-01T00:00:00Z",
            None,
            Some("workspace"),
            false,
        );
        write_session(
            &root,
            cwd,
            "unreadable-newer",
            "2026-06-01T00:00:00Z",
            None,
            Some("strict"),
            false,
        );
        let view = RelocationView::load_for_sessions_root(&root).unwrap();

        let picked = most_recent_local_summary_for_cwd_in_view(
            cwd,
            &view,
            |session_dir| {
                if session_dir.ends_with("unreadable-newer") {
                    Err(RelocationError::Io {
                        operation: "read",
                        path: session_dir.join("summary.json"),
                        source: io::Error::new(io::ErrorKind::PermissionDenied, "injected"),
                    })
                } else {
                    read_summary_from_dir(session_dir)
                }
            },
            RecentSessionSelection::Interactive,
        )
        .unwrap()
        .unwrap();
        assert_eq!(picked.info.id.0.as_ref(), "older");
    }

    #[test]
    fn most_recent_cwd_prefers_last_active_at_over_updated_at() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/work/proj";
        write_session(
            &root,
            cwd,
            "recent_activity",
            "2026-02-01T00:00:00Z",
            Some("2026-05-01T00:00:00Z"),
            Some("workspace"),
            false,
        );
        write_session(
            &root,
            cwd,
            "stale_activity",
            "2026-04-01T00:00:00Z",
            Some("2026-01-01T00:00:00Z"),
            Some("off"),
            false,
        );

        let picked = most_recent_local_summary_for_cwd_in_root(cwd, &root).unwrap();
        assert_eq!(picked.info.id.0.as_ref(), "recent_activity");
        assert_eq!(
            resumed_session_sandbox_profile_in_root(None, Some(cwd), &root),
            Some("workspace".to_string())
        );
    }

    #[test]
    fn most_recent_cwd_skips_hidden_session() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/work/proj";
        // Older, visible session.
        write_session(
            &root,
            cwd,
            "visible",
            "2026-01-01T00:00:00Z",
            None,
            Some("workspace"),
            false,
        );
        // Newer, hidden (e.g. subagent) session — the most-recent peek must
        // ignore it, matching what `list_sessions` resumes.
        write_session(
            &root,
            cwd,
            "hidden-newer",
            "2026-06-01T00:00:00Z",
            None,
            Some("off"),
            true,
        );

        assert_eq!(
            most_recent_local_summary_for_cwd_in_root(cwd, &root)
                .unwrap()
                .info
                .id
                .0
                .to_string(),
            "visible"
        );
        assert_eq!(
            resumed_session_sandbox_profile_in_root(None, Some(cwd), &root),
            Some("workspace".to_string())
        );
    }

    #[test]
    fn most_recent_cwd_with_no_sessions_is_none() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        assert_eq!(
            resumed_session_sandbox_profile_in_root(None, Some("/empty/cwd"), &root),
            None
        );
    }
}

#[cfg(test)]
mod exact_title_discovery_tests {
    use super::*;

    #[test]
    fn title_discovery_rejects_corrupt_and_ambiguous_candidates() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("sessions");
        let cwd = "/project/title";
        let dir = root
            .join(crate::util::grok_home::encode_cwd_dirname(cwd))
            .join("good");
        std::fs::create_dir_all(&dir).unwrap();
        let summary = Summary::new(
            &Info {
                id: acp::SessionId::new("good"),
                cwd: cwd.into(),
            },
            acp::ModelId::new("test"),
        )
        .unwrap();
        std::fs::write(
            dir.join("summary.json"),
            serde_json::to_vec(&summary).unwrap(),
        )
        .unwrap();
        assert_eq!(
            local_summaries_for_cwd_sync_in_root(cwd, RecentSessionSelection::Any, &root)
                .unwrap()
                .len(),
            1
        );
        let bad = root
            .join(crate::util::grok_home::encode_cwd_dirname(cwd))
            .join("bad");
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::write(bad.join("summary.json"), b"{").unwrap();
        assert!(
            local_summaries_for_cwd_sync_in_root(cwd, RecentSessionSelection::Any, &root).is_err()
        );
        std::fs::remove_dir_all(&bad).unwrap();
        let duplicate = root
            .join(crate::util::grok_home::encode_cwd_dirname("/elsewhere"))
            .join("good");
        std::fs::create_dir_all(&duplicate).unwrap();
        std::fs::write(
            duplicate.join("summary.json"),
            serde_json::to_vec(&summary).unwrap(),
        )
        .unwrap();
        assert!(
            local_summaries_for_cwd_sync_in_root(cwd, RecentSessionSelection::Any, &root).is_err()
        );
    }
}

#[cfg(test)]
mod session_exists_for_cwd_tests {
    use super::{
        resolve_local_session_any_cwd_in_root, session_exists_for_cwd_in_root,
        session_exists_in_root,
    };
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn any_cwd_resolution_reports_duplicate_ids_instead_of_a_miss() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        for cwd in ["/project/a", "/project/b"] {
            let dir = root
                .join(crate::util::grok_home::encode_cwd_dirname(cwd))
                .join("same-id");
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("summary.json"), b"{}").unwrap();
        }
        assert!(resolve_local_session_any_cwd_in_root("same-id", &root).is_err());
        assert_eq!(
            resolve_local_session_any_cwd_in_root("missing", &root).unwrap(),
            None
        );
    }

    #[test]
    fn returns_true_when_session_exists_under_matching_cwd() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/project/alpha";
        let session_id = "my-session";

        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let dir = root.join(&encoded).join(session_id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("summary.json"), b"{}").unwrap();

        assert!(session_exists_for_cwd_in_root(session_id, cwd, &root));
    }

    #[test]
    fn returns_false_when_session_absent_under_cwd() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        fs::create_dir_all(&root).unwrap();

        assert!(!session_exists_for_cwd_in_root(
            "missing",
            "/project/alpha",
            &root
        ));
    }

    /// Regression test for the cross-cwd false-positive.
    ///
    /// Before the fix, `restore_if_not_local` used `session_exists_by_id` which
    /// scanned ALL cwd directories.  A session present only under cwd-A would cause
    /// it to skip remote restore when the user resumed from cwd-B — then the
    /// `LoadSession` call would fail because the session directory did not exist
    /// under cwd-B.
    ///
    /// The cwd-specific check (`session_exists_for_cwd`) must return `false` for
    /// cwd-B even when the global scan returns `true` (because it finds cwd-A).
    #[test]
    fn session_under_different_cwd_is_not_considered_present() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let session_id = "cross-cwd-session";

        // Create the session only under cwd-A (a real session has a summary.json).
        let encoded_a = crate::util::grok_home::encode_cwd_dirname("/project/alpha");
        let dir_a = root.join(&encoded_a).join(session_id);
        fs::create_dir_all(&dir_a).unwrap();
        fs::write(dir_a.join("summary.json"), b"{}").unwrap();

        // Global scan (old behaviour) finds it — this is the incorrect check
        assert!(
            session_exists_in_root(session_id, &root),
            "global scan must find the session under cwd-A"
        );

        // Cwd-specific check must return false for cwd-B
        assert!(
            !session_exists_for_cwd_in_root(session_id, "/project/beta", &root),
            "cwd-specific check must return false for cwd-B; remote restore must not be skipped"
        );

        // And true for cwd-A (sanity)
        assert!(
            session_exists_for_cwd_in_root(session_id, "/project/alpha", &root),
            "cwd-specific check must return true for the matching cwd-A"
        );
    }

    /// An `images/`-only stub (no `summary.json`) is not a resumable session.
    #[test]
    fn images_only_stub_is_not_a_session() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/project/alpha";
        let session_id = "stub-session";

        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let images = root.join(&encoded).join(session_id).join("images");
        fs::create_dir_all(&images).unwrap();
        fs::write(images.join("image-1.png"), b"png").unwrap();

        assert!(
            !session_exists_for_cwd_in_root(session_id, cwd, &root),
            "an images-only stub (no summary.json) must not be a resumable session"
        );
    }

    /// The all-cwd scan skips a stub and returns the real session's cwd.
    #[test]
    fn resolve_local_session_any_cwd_skips_stub_and_finds_real() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let session_id = "real-session";

        // Real session under cwd-A.
        let cwd_a = "/project/alpha";
        let encoded_a = crate::util::grok_home::encode_cwd_dirname(cwd_a);
        let dir_a = root.join(&encoded_a).join(session_id);
        fs::create_dir_all(&dir_a).unwrap();
        fs::write(dir_a.join("summary.json"), b"{}").unwrap();

        // Images-only stub for the SAME id under cwd-B.
        let cwd_b = "/project/beta";
        let encoded_b = crate::util::grok_home::encode_cwd_dirname(cwd_b);
        let images_b = root.join(&encoded_b).join(session_id).join("images");
        fs::create_dir_all(&images_b).unwrap();
        fs::write(images_b.join("image-1.png"), b"png").unwrap();

        assert_eq!(
            resolve_local_session_any_cwd_in_root(session_id, &root)
                .unwrap()
                .as_deref(),
            Some(cwd_a),
            "must anchor to the real session's cwd, not the stub's"
        );
    }

    #[test]
    fn find_summary_by_session_id_reads_cross_cwd_uuid() {
        use super::find_summary_by_session_id_in_root;

        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let session_id = "019f870d-6976-7d73-a12a-52e9d4aebcd4";
        let cwd = "/project/elsewhere";
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let dir = root.join(&encoded).join(session_id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("summary.json"),
            serde_json::json!({
                "info": { "id": session_id, "cwd": cwd },
                "session_summary": "cross-cwd hit",
                "created_at": "2026-03-01T00:00:00Z",
                "updated_at": "2026-03-01T00:00:00Z",
                "num_messages": 2,
                "num_chat_messages": 1,
                "current_model_id": "test",
            })
            .to_string(),
        )
        .unwrap();

        let summary = find_summary_by_session_id_in_root(session_id, &root)
            .expect("CLI --resume finds this summary by id across cwds");
        assert_eq!(summary.info.id.0.as_ref(), session_id);
        assert_eq!(summary.info.cwd, cwd);
        assert_eq!(summary.session_summary, "cross-cwd hit");
    }
}

#[cfg(test)]
mod find_local_child_tests {
    use super::find_local_child_for_remote_in_root;
    use filetime::{self, FileTime};
    use std::fs;
    use tempfile::TempDir;

    fn make_session_with_parent(
        root: &std::path::Path,
        cwd: &str,
        session_id: &str,
        parent_id: &str,
    ) {
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let dir = root.join(&encoded).join(session_id);
        fs::create_dir_all(&dir).unwrap();
        let summary = serde_json::json!({ "parent_session_id": parent_id });
        fs::write(dir.join("summary.json"), summary.to_string()).unwrap();
    }

    #[test]
    fn returns_child_id_when_parent_matches() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        make_session_with_parent(root.as_path(), "/work", "local-child-uuid", "remote-abc");

        let found = find_local_child_for_remote_in_root("remote-abc", "/work", &root);
        assert_eq!(found.as_deref(), Some("local-child-uuid"));
    }

    #[test]
    fn returns_none_when_no_child_exists() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let encoded = crate::util::grok_home::encode_cwd_dirname("/work");
        fs::create_dir_all(root.join(&encoded)).unwrap();

        let found = find_local_child_for_remote_in_root("remote-abc", "/work", &root);
        assert!(found.is_none());
    }

    #[test]
    fn returns_none_for_different_parent() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        make_session_with_parent(root.as_path(), "/work", "local-child-uuid", "remote-xyz");

        let found = find_local_child_for_remote_in_root("remote-abc", "/work", &root);
        assert!(found.is_none());
    }

    /// Regression: a second `open-grok -r <remote_id>` must return the existing child
    /// without creating a new restore, not return `None`.
    #[test]
    fn repeated_resume_returns_existing_child() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        make_session_with_parent(root.as_path(), "/project", "child-1", "remote-parent");

        let first = find_local_child_for_remote_in_root("remote-parent", "/project", &root);
        let second = find_local_child_for_remote_in_root("remote-parent", "/project", &root);
        assert_eq!(first, second);
        assert_eq!(first.as_deref(), Some("child-1"));
    }

    /// With multiple pre-existing children, the function must return the newest
    /// one deterministically rather than picking an arbitrary filesystem order.
    #[test]
    fn duplicate_children_returns_newest_by_updated_at() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/project";
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);

        // Older child — earlier timestamp.
        let old_dir = root.join(&encoded).join("old-child");
        fs::create_dir_all(&old_dir).unwrap();
        fs::write(
            old_dir.join("summary.json"),
            r#"{"parent_session_id":"remote-parent","updated_at":"2026-01-01T10:00:00Z"}"#,
        )
        .unwrap();

        // Newer child — later timestamp.
        let new_dir = root.join(&encoded).join("new-child");
        fs::create_dir_all(&new_dir).unwrap();
        fs::write(
            new_dir.join("summary.json"),
            r#"{"parent_session_id":"remote-parent","updated_at":"2026-06-01T10:00:00Z"}"#,
        )
        .unwrap();

        let found = find_local_child_for_remote_in_root("remote-parent", cwd, &root);
        assert_eq!(
            found.as_deref(),
            Some("new-child"),
            "must return the newest child by updated_at"
        );
    }

    /// When two children share the same `updated_at` the tie must be broken
    /// deterministically, not by filesystem enumeration order.
    /// The lexicographically largest session id is the final stable tie-breaker.
    #[test]
    fn duplicate_children_equal_timestamps_stable_tiebreak() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/project-tie";
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let same_ts = "2026-03-15T12:00:00Z";

        let mut dirs = Vec::new();
        for name in ["aaaa-uuid", "zzzz-uuid", "mmmm-uuid"] {
            let dir = root.join(&encoded).join(name);
            fs::create_dir_all(&dir).unwrap();
            fs::write(
                dir.join("summary.json"),
                format!(r#"{{"parent_session_id":"remote-tie","updated_at":"{same_ts}"}}"#),
            )
            .unwrap();
            dirs.push(dir);
        }

        // Force all directories to have *exactly* the same mtime so the
        // lexicographic session_id comparison is the actual tie-breaker.
        // Without this, nanosecond-precision filesystem mtimes can differ.
        let fixed_mtime = FileTime::from_unix_time(1700000000, 0);
        for dir in &dirs {
            filetime::set_file_mtime(dir, fixed_mtime).unwrap();
        }

        let found = find_local_child_for_remote_in_root("remote-tie", cwd, &root);
        // All share the same updated_at and mtime.
        // The lexicographic tie-breaker must always pick "zzzz-uuid".
        assert_eq!(
            found.as_deref(),
            Some("zzzz-uuid"),
            "lexicographically largest id must win the three-way tie"
        );
    }
}

#[cfg(test)]
mod resolve_local_session_tests {
    use super::{find_local_child_for_remote_in_root, session_exists_for_cwd_in_root};
    use std::fs;
    use tempfile::TempDir;

    // resolve_local_session delegates to the same _in_root helpers tested above,
    // so we test the composition logic via the public function indirectly by
    // setting up the on-disk structures under a fake grok home.
    // For unit isolation, we test the equivalent logic via the inner helpers.

    fn setup_session(root: &std::path::Path, cwd: &str, session_id: &str) {
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let dir = root.join(&encoded).join(session_id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("summary.json"), b"{}").unwrap();
    }

    fn setup_child_session(root: &std::path::Path, cwd: &str, child_id: &str, parent_id: &str) {
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let dir = root.join(&encoded).join(child_id);
        fs::create_dir_all(&dir).unwrap();
        let summary = serde_json::json!({ "parent_session_id": parent_id });
        fs::write(dir.join("summary.json"), summary.to_string()).unwrap();
    }

    #[test]
    fn exact_match_returns_original_id() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/project/alpha";
        let sid = "sess-123";

        setup_session(&root, cwd, sid);

        // Exact match: session_exists_for_cwd → true
        assert!(session_exists_for_cwd_in_root(sid, cwd, &root));
        // The composed function should return the original id.
        // (We can't call resolve_local_session directly because it uses grok_home(),
        //  but the logic is: if session_exists → Some(session_id.to_string()),
        //  else find_local_child → child_id. Tested via inner helpers.)
        assert_eq!(
            Some(sid.to_string()),
            if session_exists_for_cwd_in_root(sid, cwd, &root) {
                Some(sid.to_string())
            } else {
                find_local_child_for_remote_in_root(sid, cwd, &root)
            }
        );
    }

    #[test]
    fn child_match_returns_child_id() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/project/beta";
        let remote_id = "remote-abc";
        let child_id = "local-child-xyz";

        setup_child_session(&root, cwd, child_id, remote_id);

        assert!(!session_exists_for_cwd_in_root(remote_id, cwd, &root));
        assert_eq!(
            Some(child_id.to_string()),
            find_local_child_for_remote_in_root(remote_id, cwd, &root)
        );
    }

    #[test]
    fn no_match_returns_none() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/project/gamma";
        fs::create_dir_all(root.join(crate::util::grok_home::encode_cwd_dirname(cwd))).unwrap();

        assert!(!session_exists_for_cwd_in_root("missing", cwd, &root));
        assert_eq!(
            None,
            find_local_child_for_remote_in_root("missing", cwd, &root)
        );
    }

    #[test]
    fn exact_match_takes_priority_over_child() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("sessions");
        let cwd = "/project/delta";
        let sid = "sess-both";

        // Create both an exact session and a child of the same remote id.
        setup_session(&root, cwd, sid);
        setup_child_session(&root, cwd, "local-child-from-same", sid);

        // Exact match should take priority.
        assert!(session_exists_for_cwd_in_root(sid, cwd, &root));
    }
}

#[cfg(test)]
mod repo_wide_resolution_tests {
    use super::*;
    use std::fs;

    fn setup_session(root: &Path, cwd: &str, session_id: &str) {
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let dir = root.join(&encoded).join(session_id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("summary.json"), b"{}").unwrap();
    }

    fn setup_child_session(root: &Path, cwd: &str, child_id: &str, parent_id: &str) {
        let encoded = crate::util::grok_home::encode_cwd_dirname(cwd);
        let dir = root.join(&encoded).join(child_id);
        fs::create_dir_all(&dir).unwrap();
        let summary = format!(
            r#"{{"session_id":"{child_id}","parent_session_id":"{parent_id}","updated_at":"2024-01-01T00:00:00Z"}}"#
        );
        fs::write(dir.join("summary.json"), summary).unwrap();
    }

    #[test]
    fn exact_cwd_takes_priority_over_same_repo() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let exact_cwd = "/repo/main";
        let other_cwd = "/repo/worktree-1";

        setup_session(&root, exact_cwd, "sess-A");
        setup_session(&root, other_cwd, "sess-A");

        let result =
            resolve_local_session_for_repo_in_root("sess-A", &[exact_cwd, other_cwd], &root);
        let r = result.unwrap();
        assert_eq!(r.session_id, "sess-A");
        assert_eq!(r.cwd, exact_cwd);
        assert_eq!(r.resolution_kind, LocalSessionResolutionKind::ExactCwd);
    }

    /// An `images/`-only stub in the exact cwd is skipped; resolution anchors to
    /// the real session in a sibling cwd. Mirrors the cross-dir resume bug.
    #[test]
    fn skips_images_only_stub_and_resolves_real_sibling() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let exact_cwd = "/repo/main";
        let sibling_cwd = "/repo/worktree-1";

        let encoded = crate::util::grok_home::encode_cwd_dirname(exact_cwd);
        let images = root.join(&encoded).join("sess-A").join("images");
        fs::create_dir_all(&images).unwrap();
        fs::write(images.join("image-1.png"), b"png").unwrap();
        setup_session(&root, sibling_cwd, "sess-A");

        let result =
            resolve_local_session_for_repo_in_root("sess-A", &[exact_cwd, sibling_cwd], &root);
        let r = result.expect("must skip the stub and find the real sibling session");
        assert_eq!(r.cwd, sibling_cwd);
        assert_eq!(
            r.resolution_kind,
            LocalSessionResolutionKind::SameRepoDifferentCwd
        );
    }

    #[test]
    fn falls_back_to_same_repo_cwd_when_not_in_exact() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let exact_cwd = "/repo/main";
        let other_cwd = "/repo/worktree-1";

        // Session only exists in other_cwd
        setup_session(&root, other_cwd, "sess-B");

        let result =
            resolve_local_session_for_repo_in_root("sess-B", &[exact_cwd, other_cwd], &root);
        let r = result.unwrap();
        assert_eq!(r.session_id, "sess-B");
        assert_eq!(r.cwd, other_cwd);
        assert_eq!(
            r.resolution_kind,
            LocalSessionResolutionKind::SameRepoDifferentCwd
        );
    }

    #[test]
    fn finds_restored_child_in_exact_cwd() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let exact_cwd = "/repo/main";

        setup_child_session(&root, exact_cwd, "local-child", "remote-sess");

        let result = resolve_local_session_for_repo_in_root("remote-sess", &[exact_cwd], &root);
        let r = result.unwrap();
        assert_eq!(r.session_id, "local-child");
        assert_eq!(r.cwd, exact_cwd);
        assert_eq!(
            r.resolution_kind,
            LocalSessionResolutionKind::RestoredChildInExactCwd
        );
    }

    #[test]
    fn finds_restored_child_in_same_repo_different_cwd() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let exact_cwd = "/repo/main";
        let other_cwd = "/repo/worktree-2";

        // Restored child only in other_cwd
        setup_child_session(&root, other_cwd, "restored-child", "remote-sess");

        let result =
            resolve_local_session_for_repo_in_root("remote-sess", &[exact_cwd, other_cwd], &root);
        let r = result.unwrap();
        assert_eq!(r.session_id, "restored-child");
        assert_eq!(r.cwd, other_cwd);
        assert_eq!(
            r.resolution_kind,
            LocalSessionResolutionKind::RestoredChildInSameRepoDifferentCwd
        );
    }

    #[test]
    fn returns_none_when_no_candidate_has_session() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();

        let result = resolve_local_session_for_repo_in_root(
            "nonexistent",
            &["/cwd-1", "/cwd-2", "/cwd-3"],
            &root,
        );
        assert!(result.is_none());
    }

    #[test]
    fn direct_session_preferred_over_restored_child_in_same_cwd() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let cwd = "/repo/main";

        // Both exist: direct session AND a restored child for the same remote
        setup_session(&root, cwd, "sess-X");
        setup_child_session(&root, cwd, "child-of-X", "sess-X");

        let result = resolve_local_session_for_repo_in_root("sess-X", &[cwd], &root);
        let r = result.unwrap();
        // Direct match should win
        assert_eq!(r.session_id, "sess-X");
        assert_eq!(r.resolution_kind, LocalSessionResolutionKind::ExactCwd);
    }

    #[test]
    fn direct_in_later_cwd_preferred_over_child_in_same_later_cwd() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let exact_cwd = "/repo/main";
        let other_cwd = "/repo/worktree-1";

        // Nothing in exact_cwd; both direct and child in other_cwd
        setup_session(&root, other_cwd, "sess-Y");
        setup_child_session(&root, other_cwd, "child-of-Y", "sess-Y");

        let result =
            resolve_local_session_for_repo_in_root("sess-Y", &[exact_cwd, other_cwd], &root);
        let r = result.unwrap();
        assert_eq!(r.session_id, "sess-Y");
        assert_eq!(
            r.resolution_kind,
            LocalSessionResolutionKind::SameRepoDifferentCwd
        );
    }

    #[test]
    fn empty_candidates_returns_none() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();

        let result = resolve_local_session_for_repo_in_root("any-sess", &[], &root);
        assert!(result.is_none());
    }

    #[test]
    fn resolution_kind_serde_round_trip() {
        let kinds = [
            LocalSessionResolutionKind::ExactCwd,
            LocalSessionResolutionKind::RestoredChildInExactCwd,
            LocalSessionResolutionKind::SameRepoDifferentCwd,
            LocalSessionResolutionKind::RestoredChildInSameRepoDifferentCwd,
        ];
        for kind in &kinds {
            let json = serde_json::to_string(kind).unwrap();
            let deser: LocalSessionResolutionKind = serde_json::from_str(&json).unwrap();
            assert_eq!(*kind, deser);
        }
    }

    #[test]
    fn resolved_local_session_serde_round_trip() {
        let resolved = ResolvedLocalSession {
            session_id: "sess-123".into(),
            cwd: "/repo/main".into(),
            resolution_kind: LocalSessionResolutionKind::SameRepoDifferentCwd,
        };
        let json = serde_json::to_string(&resolved).unwrap();
        let deser: ResolvedLocalSession = serde_json::from_str(&json).unwrap();
        assert_eq!(deser.session_id, "sess-123");
        assert_eq!(deser.cwd, "/repo/main");
        assert_eq!(
            deser.resolution_kind,
            LocalSessionResolutionKind::SameRepoDifferentCwd
        );
    }
}

#[cfg(test)]
mod actor_lifetime_tests {
    use super::*;

    #[tokio::test]
    async fn dropping_the_session_handle_closes_the_actor_channel() {
        let (handle, mut rx, summary_tx, _disk_full_tx) =
            actor_channel(ProviderBoundary::default());

        drop(handle);

        assert!(
            summary_tx.upgrade().is_none(),
            "the generator's sender must not keep the channel open"
        );
        assert!(
            rx.recv().await.is_none(),
            "the actor's receive loop must end once the session drops its handle"
        );
    }
}
