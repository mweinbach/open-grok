use agent_client_protocol as acp;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
/// A permission event capturing the decision made for a tool call.
/// Used for telemetry to track permission patterns and user behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PermissionEvent {
    /// Tool call ID from the model
    pub tool_id: String,
    /// Name of the tool being executed
    pub tool_name: String,
    /// Type of access requested (read, edit, bash, mcp)
    pub access_kind: String,
    /// Additional context (e.g., file path for edit, command for bash)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_detail: Option<String>,
    /// Whether YOLO mode was enabled when this decision was made
    pub yolo_mode: bool,
    /// Whether this was auto-approved (by YOLO mode or policy rules)
    pub auto_approved: bool,
    /// Whether the user was prompted for this decision
    pub user_prompted: bool,
    /// The final decision (allow, reject)
    pub decision: String,
    /// The user's choice when prompted (allow_once, allow_always, reject_once,
    /// etc.); None on auto/non-prompt decisions. The trigger lives in `decision_reason`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_outcome: Option<String>,
    /// Rejection reason if rejected
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reject_reason: Option<String>,
    /// When this decision was made
    pub timestamp: DateTime<Utc>,
    /// If this permission was requested by a subagent, the subagent's session ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_session_id: Option<String>,
    /// If this permission was requested by a subagent, its type (e.g. "explore").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_type: Option<String>,
    /// If this permission was requested by a subagent, its description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_description: Option<String>,
    /// Effective permission mode governing this decision (not the trigger):
    /// "ask" | "auto" | "always-approve". Hyphenated to match
    /// `config.ui.permission_mode` in the same trace (differs from the telemetry
    /// enum's underscore Mixpanel serde).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permission_mode: Option<String>,
    /// The trigger that produced this decision, distinct from `prompt_outcome`
    /// (which records the user's choice when prompted). Lets a trace show *why*
    /// a request reached a prompt even when `user_prompted=true`. Values:
    /// yolo, policy_allow, policy_deny, policy_ask, bash_command_gate_ask,
    /// shell_file_gate_ask, auto_fast_path,
    /// auto_classifier_allow, auto_classifier_deny,
    /// auto_classifier_timeout, auto_classifier_unavailable, auto_denial_limit,
    /// sandbox_auto, persisted_grant, session_grant, static_allowlist, safe_command,
    /// session_deny, prompt_deny, needs_user, bash_request_floor, opaque_shell,
    /// requester_gone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_reason: Option<String>,
    /// Auto-classifier path: "llm" | "heuristic" | "timeout" |
    /// "transport_error" | "fast_path".
    /// Absent when auto mode did not classify or take its fast path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classifier_source: Option<String>,
    /// Elapsed milliseconds spent in classification alone, including heuristic work;
    /// absent when no classifier ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classifier_latency_ms: Option<u64>,
    /// Consecutive auto-classifier denials at decision time; absent outside auto mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_denials_consecutive: Option<u32>,
    /// Total auto-classifier denials at decision time; absent outside auto mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_denials_total: Option<u32>,
    /// Elapsed milliseconds from the actor dequeuing this request to the decision
    /// resolving. The timer starts at dequeue, so it excludes time the request
    /// waited in the channel behind others; small for fast auto paths but
    /// non-trivial when an auto classifier side-query runs before the decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait_ms: Option<u64>,
    /// Concurrent in-flight permission requests (this one included) at emit time,
    /// counted across the shared handle so overlapping subagent requests show up.
    /// The per-turn "hit yes N times" count is instead the number of
    /// `user_prompted=true` events in the turn, not this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_depth: Option<u32>,
    /// Ordered, deduplicated classifier finding tokens for this request. Three
    /// distinct states (do not conflate `None` with `Some([])`):
    /// - `None`: legacy trace, or the request never entered the Auto classifier
    ///   route (fast-path allow, policy/gate decision, non-Bash access).
    /// - `Some([])`: the classifier route was selected and the exact attempted
    ///   assessment was empty. This is *not* a proven-clean classification.
    /// - `Some(tokens)`: the classifier route was selected with these findings.
    /// Projected once from the exact `BashSecurityAssessment` handed to the
    /// classifier (`BashSecurityAssessment::tokens`); telemetry/traces never
    /// recompute findings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub security_findings: Option<Vec<String>>,
    /// Classifier verdict when the Auto classifier route produced one:
    /// `"allow" | "block" | "unavailable"`. `None` when the request never
    /// reached a classifier verdict (legacy, fast path, non-classified route, or
    /// requester gone mid-classify).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classifier_verdict: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remember_tool_approvals: Option<bool>,
}
/// A permission decision plus the authoritative manager [`PermissionEvent`] that
/// produced it. The manager builds exactly one event per decision, sends one
/// clone to the trace `event_tx`, and returns the identical event here so the
/// shell can source content-free analytics fields (permission mode, wait time,
/// classifier verdict/findings) from the manager rather than re-deriving them.
///
/// `event` is `None` for event-less paths (`AllowAll`, or a manager channel
/// send/receive failure). Callers must omit manager-only analytics fields in
/// that case instead of fabricating them. The shell never re-enqueues the
/// returned event — the manager already emitted the sole trace copy.
#[derive(Debug, Clone)]
pub struct PermissionResolution {
    pub decision: Decision,
    pub event: Option<PermissionEvent>,
}
/// Identifies the type of client connecting to the agent.
/// Used to determine which permission UI features to enable
/// and which feedback/experiment client type to report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ClientType {
    /// Generic client - show simple permission options with full command text
    #[default]
    #[serde(rename = "generic", alias = "grok-shell", alias = "grok_shell")]
    Generic,
    /// Grok TUI client - show fancy options with interactive bash term selection
    #[serde(rename = "grok-tui", alias = "grok_tui")]
    GrokTUI,
    /// Grok Web client - identified by clientIdentifier "grok-web"
    #[serde(rename = "grok_web")]
    GrokWeb,
    /// Named client (`"nebula"`) — uses the generic permission UI
    #[serde(rename = "nebula")]
    Nebula,
    /// IDE extension client (VS Code and similar) - identified by clientIdentifier "grok-code-extension"
    #[serde(rename = "extension")]
    Extension,
    /// Grok Pager client - TUI-like terminal pager with interactive permission UI.
    /// Treated identically to GrokTUI for permission options (gets bash highlights +
    /// interactive selection). Reports as "pager" for telemetry attribution.
    ///
    /// Accepts both the hyphenated `"grok-pager"` (what the pager actually
    /// sends over the wire, matching `PAGER_CLIENT_TYPE`) and the underscored
    /// `"grok_pager"` form for symmetry with the rest of this enum.
    #[serde(rename = "grok-pager", alias = "grok_pager")]
    GrokPager,
    /// Grok Desktop (Electron) client - identified by clientIdentifier "grok-desktop".
    /// Uses TUI-style bash permission options (primary command extraction + prefix matching)
    /// but without interactive `<`/`>` word selection.
    #[serde(rename = "grok_desktop")]
    Desktop,
}
impl ClientType {
    /// Product token for the `User-Agent` header (e.g. `grok-pager`).
    pub fn user_agent_label(&self) -> &'static str {
        match self {
            Self::Generic => "grok-shell",
            Self::GrokTUI => "grok-tui",
            Self::GrokWeb => "grok-web",
            Self::Nebula => "nebula",
            Self::Extension => "grok-code-extension",
            Self::GrokPager => "grok-pager",
            Self::Desktop => "grok-desktop",
        }
    }
    /// Resolve from ACP `clientIdentifier` string (e.g. `"grok-web"`, `"grok-desktop"`).
    pub fn from_client_identifier(id: Option<&str>) -> Self {
        match id {
            Some("grok-web") => Self::GrokWeb,
            Some("nebula") => Self::Nebula,
            Some("grok-code-extension") => Self::Extension,
            Some("grok-desktop") => Self::Desktop,
            Some("grok-pager") => Self::GrokPager,
            _ => Self::Generic,
        }
    }
    /// Label for feedback reporting and experiment filtering.
    pub fn feedback_label(&self) -> &'static str {
        match self {
            Self::GrokTUI | Self::GrokPager => "tui",
            Self::GrokWeb => "web",
            Self::Nebula => "nebula",
            Self::Extension => "extension",
            Self::Generic => "agent",
            Self::Desktop => "desktop",
        }
    }
    pub const fn can_present_permission_prompt(self) -> bool {
        !matches!(self, Self::Generic)
    }
}
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum AccessKind {
    Read(Option<String>),
    Grep {
        path: Option<String>,
        glob: Option<String>,
    },
    Edit(String),
    Bash(String),
    /// A shell execution with an explicit working directory (`opencode::bash` `workdir`).
    /// Permission gates and protected-edit checks anchor relative paths to `workdir`.
    BashWithCwd {
        command: String,
        workdir: String,
    },
    /// An MCP tool call: the tool name plus its raw JSON args. The args are
    /// carried so the auto-mode classifier (and telemetry) can judge what the
    /// call actually does, not just its name.
    MCPTool {
        name: String,
        input: serde_json::Value,
    },
    WebFetch(String),
    WebSearch(String),
    AgentMessage {
        subagent_id: String,
    },
}

impl AccessKind {
    pub fn bash_command(&self) -> Option<&str> {
        match self {
            AccessKind::Bash(cmd) | AccessKind::BashWithCwd { command: cmd, .. } => {
                Some(cmd.as_str())
            }
            _ => None,
        }
    }

    pub fn bash_workdir(&self) -> Option<&str> {
        match self {
            AccessKind::BashWithCwd { workdir, .. } => Some(workdir.as_str()),
            _ => None,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Allow,
    /// A policy `ask` rule matched; prompt the user.
    Ask,
    FollowupMessage(String),
    Reject(String),
    /// A policy deny rule matched. Distinguished from `Reject` (user-initiated)
    /// so the caller can return the error to the LLM instead of cancelling
    /// the turn — the agent should see the denial and adapt.
    PolicyDeny(String),
    /// The user cancelled the turn (e.g. Cmd+C during permission prompt).
    /// Distinguished from `Reject` so the caller can return `StopReason::Cancelled`.
    Cancelled,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EditPolicy {
    #[default]
    Ask,
    Allow,
    Reject,
}
impl Serialize for EditPolicy {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(match self {
            Self::Ask => "ask",
            Self::Allow => "allow",
            Self::Reject => "reject",
        })
    }
}
impl<'de> Deserialize<'de> for EditPolicy {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = EditPolicy;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("one of: ask, allow, reject")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<EditPolicy, E> {
                match v {
                    "ask" => Ok(EditPolicy::Ask),
                    "allow" => Ok(EditPolicy::Allow),
                    "reject" => Ok(EditPolicy::Reject),
                    other => Err(E::unknown_variant(other, &["ask", "allow", "reject"])),
                }
            }
        }
        deserializer.deserialize_str(V)
    }
}
/// The requesting session's execution cwd for one permission request. Shared
/// parent/subagent managers serve sessions whose cwd differs from the
/// manager's, so path rules and edit-target resolution must anchor to where
/// the requesting tool actually resolves paths, not where the manager lives.
#[derive(Debug, Clone)]
pub struct RequestPathContext {
    pub real_cwd: std::path::PathBuf,
    pub display_cwd: Option<std::path::PathBuf>,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HookAsk {
    pub hook_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}
pub const HOOK_ASK_META_KEY: &str = "hookAsk";
const HOOK_ASK_SEPARATOR: &str = " — ";
impl HookAsk {
    pub fn ask_line(&self) -> String {
        let hook_name = &self.hook_name;
        let reason = self.reason.as_deref().unwrap_or_default();
        let reason = reason.split_whitespace().collect::<Vec<_>>().join(" ");
        if reason.is_empty() {
            format!("hook '{hook_name}' asks for confirmation")
        } else {
            format!("hook '{hook_name}' asks: {reason}")
        }
    }
    pub fn prompt_header(&self, action: &str) -> String {
        format!("{action}{HOOK_ASK_SEPARATOR}{}", self.ask_line())
    }
    pub fn strip_prompt_header<'a>(&self, title: &'a str) -> &'a str {
        title
            .strip_suffix(self.ask_line().as_str())
            .and_then(|action| action.strip_suffix(HOOK_ASK_SEPARATOR))
            .unwrap_or(title)
    }
}
#[derive(Debug, Clone)]
pub struct PermissionRequest {
    pub access: AccessKind,
    /// All paths changed by a multi-file edit, resolved as the tool resolves
    /// them. The actor evaluates these together before any fast path; `access`
    /// remains the operation identity used for the approval card.
    pub edit_targets: Option<Vec<String>>,
    pub tool_call_update: acp::ToolCallUpdate,
    pub path_context: Option<RequestPathContext>,
    pub session_id: Option<String>,
    pub subagent_type: Option<String>,
    pub subagent_description: Option<String>,
    pub hook_ask: Option<HookAsk>,
}
impl PermissionRequest {
    pub fn new(access: AccessKind, tool_call_update: acp::ToolCallUpdate) -> Self {
        Self {
            access,
            edit_targets: None,
            tool_call_update,
            path_context: None,
            session_id: None,
            subagent_type: None,
            subagent_description: None,
            hook_ask: None,
        }
    }
}
#[allow(clippy::large_enum_variant)]
pub enum PermissionCommand {
    /// Ask the actor to validate an unrestricted external-process lease.
    AcquireUnrestrictedLease {
        revision: u64,
        respond_to: oneshot::Sender<PermissionLeaseResult>,
    },
    Request {
        request: PermissionRequest,
        respond_to: oneshot::Sender<PermissionResolution>,
    },
    /// Set the YOLO mode (auto-approve all permissions)
    SetYoloMode(bool),
    /// Set auto mode (LLM classifier for non-fast-path tools). Mutually
    /// exclusive with YOLO at the handle level; enabling auto clears yolo
    /// and vice versa when applied by the actor.
    SetAutoMode(bool),
    /// Install or replace the permission classifier used in auto mode.
    SetClassifier(Option<std::sync::Arc<dyn super::auto_mode::PermissionClassifier>>),
    /// Recent transcript turns for classifier context (compacted by caller).
    SetClassifierTranscript(Vec<super::auto_mode::ClassifierTurn>),
    /// Project AGENTS.md instructions for classifier context (None clears).
    SetProjectInstructions(Option<String>),
    /// Append session-scoped allow rules at runtime (e.g. a working
    /// directory added mid-session via `/add-dir`). Standard precedence
    /// applies: deny/ask rules still outrank appended allows.
    AddSessionRules {
        rules: Vec<PermissionRule>,
    },
    /// Drop every runtime-appended session rule (config layers untouched).
    /// Used before re-granting a rebuilt working-directory set.
    ResetSessionRules,
    /// Reset per-tool permission state back to defaults.
    ResetState,
    Shutdown,
}

/// Result of validating a permission lease at the actor.
pub enum PermissionLeaseResult {
    Granted(super::UnrestrictedPermissionLease),
    Restricted,
    Changed,
}
fn local_media_path(candidate: &str) -> Option<&str> {
    let trimmed = candidate.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('[')
        || trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("data:")
    {
        None
    } else {
        Some(trimmed)
    }
}

impl From<&xai_grok_tools::types::ToolInput> for AccessKind {
    fn from(input: &xai_grok_tools::types::ToolInput) -> Self {
        use xai_grok_tools::types::ToolInput;
        match input {
            // Direct filesystem readers (must always carry their path for Read deny/ask rules).
            ToolInput::ReadFile(r) => AccessKind::Read(Some(r.path.clone())),
            ToolInput::CodexReadFile(r) => AccessKind::Read(Some(r.file_path.clone())),
            ToolInput::ListDir(l) => AccessKind::Read(Some(l.target_directory.clone())),
            ToolInput::CodexListDir(l) => AccessKind::Read(Some(l.dir_path.clone())),
            ToolInput::ViewImage(v) => AccessKind::Read(Some(v.path.clone())),
            ToolInput::Lsp(l) => AccessKind::Read(l.file_path.clone()),
            ToolInput::MemoryGet(m) => AccessKind::Read(Some(m.path.clone())),

            // Filesystem search tools.
            ToolInput::Grep(g) => AccessKind::Grep {
                path: g.path.clone(),
                glob: g.glob.clone(),
            },
            ToolInput::CodexGrepFiles(g) => AccessKind::Grep {
                path: g.path.clone(),
                glob: g.include.clone(),
            },

            // Filesystem & workspace mutators / state-changing tools (never silently Read(None)).
            ToolInput::SearchReplace(search_replace) => {
                AccessKind::Edit(search_replace.file_path.to_string())
            }
            ToolInput::ApplyPatch(_) => AccessKind::Edit("apply_patch".to_string()),
            ToolInput::HashlineEdit(he) => AccessKind::Edit(he.file_path.to_string()),
            ToolInput::Write(w) => AccessKind::Edit(w.file_path.clone()),
            ToolInput::Task(t) => AccessKind::Edit(format!("task:{}", t.subagent_type)),
            ToolInput::AgentSwarm(_) => AccessKind::Edit("agent_swarm".to_string()),
            ToolInput::ImageGen(ig) => AccessKind::Edit(format!("image_gen:{}", ig.prompt)),
            ToolInput::ImageEdit(ie) => AccessKind::Edit(
                ie.image
                    .iter()
                    .find_map(|p| local_media_path(p).map(str::to_owned))
                    .unwrap_or_else(|| "image_edit".to_string()),
            ),
            ToolInput::ImageToVideo(i2v) => AccessKind::Edit(
                local_media_path(&i2v.image)
                    .map(str::to_owned)
                    .unwrap_or_else(|| "image_to_video".to_string()),
            ),
            ToolInput::ReferenceToVideo(r2v) => AccessKind::Edit(
                r2v.images
                    .iter()
                    .find_map(|p| local_media_path(p).map(str::to_owned))
                    .unwrap_or_else(|| "reference_to_video".to_string()),
            ),
            ToolInput::SchedulerCreate(_) => AccessKind::Edit("scheduler_create".to_string()),
            ToolInput::SchedulerDelete(sd) => {
                AccessKind::Edit(format!("scheduler_delete:{}", sd.id))
            }
            ToolInput::ProposeMission(pm) => AccessKind::Edit(
                pm.working_directory
                    .clone()
                    .unwrap_or_else(|| format!("propose_mission:{}", pm.title)),
            ),
            ToolInput::StartMissionRun(sm) => AccessKind::Edit(format!(
                "start_mission_run:{}",
                sm.mission_id.as_deref().unwrap_or("active")
            )),
            ToolInput::DismissHandoffItems(_) => {
                AccessKind::Edit("dismiss_handoff_items".to_string())
            }
            ToolInput::EndFeatureRun(ef) => {
                AccessKind::Edit(format!("end_feature_run:{}", ef.feature_id))
            }
            ToolInput::Workflow(w) => AccessKind::Edit(
                w.script_path
                    .clone()
                    .or_else(|| w.name.clone())
                    .unwrap_or_else(|| "workflow".to_string()),
            ),

            // Shell execution tools.
            ToolInput::Bash(bash) => AccessKind::Bash(bash.command.to_string()),
            ToolInput::OpenCodeBash(bash) => match &bash.workdir {
                Some(workdir) => AccessKind::BashWithCwd {
                    command: bash.command.clone(),
                    workdir: workdir.clone(),
                },
                None => AccessKind::Bash(bash.command.clone()),
            },
            ToolInput::Monitor(m) => AccessKind::Bash(m.command.clone()),

            // Cross-agent & cross-session messaging tools.
            ToolInput::SendSubagentMessage(message) => AccessKind::AgentMessage {
                subagent_id: message.subagent_id.clone(),
            },
            ToolInput::AgentMessageSend(message) => AccessKind::AgentMessage {
                subagent_id: message.target.clone(),
            },
            ToolInput::MessageSession(message) => AccessKind::AgentMessage {
                subagent_id: message.session_id.clone(),
            },

            // Web / network tools.
            ToolInput::WebSearch(ws) => AccessKind::WebSearch(ws.query.clone()),
            ToolInput::WebFetch(wf) => AccessKind::WebFetch(wf.url.clone()),
            ToolInput::WebRun(commands) => {
                if let Some(ref_id) = commands
                    .open
                    .as_ref()
                    .and_then(|v| v.first().map(|o| &o.ref_id))
                    .or_else(|| {
                        commands
                            .click
                            .as_ref()
                            .and_then(|v| v.first().map(|c| &c.ref_id))
                    })
                    .or_else(|| {
                        commands
                            .find
                            .as_ref()
                            .and_then(|v| v.first().map(|f| &f.ref_id))
                    })
                {
                    AccessKind::WebFetch(ref_id.clone())
                } else {
                    AccessKind::WebSearch(commands.summary())
                }
            }

            // MCP / meta-dispatch tools.
            ToolInput::MCPTool(mcp) => AccessKind::MCPTool {
                name: mcp.tool_name.to_string(),
                input: mcp.tool_input.clone(),
            },
            ToolInput::UseTool(xai_grok_tools::implementations::UseToolInput::Inline(u)) => {
                AccessKind::MCPTool {
                    name: u.tool_name.clone(),
                    input: u.tool_input.clone(),
                }
            }
            ToolInput::UseTool(u) => {
                AccessKind::Read(u.source_path().map(|p| p.to_string_lossy().into_owned()))
            }

            // Non-path read-only / session-UI / query tools (explicitly enumerated; no wildcard).
            ToolInput::TodoWrite(_)
            | ToolInput::TaskOutput(_)
            | ToolInput::WaitTasks(_)
            | ToolInput::KillTask(_)
            | ToolInput::Skill(_)
            | ToolInput::SwarmWait(_)
            | ToolInput::ListAgents(_)
            | ToolInput::WaitAgent(_)
            | ToolInput::ListSessions(_)
            | ToolInput::ReadSession(_)
            | ToolInput::ExperienceSearch(_)
            | ToolInput::MemorySearch(_)
            | ToolInput::SearchTool(_)
            | ToolInput::EnterPlanMode(_)
            | ToolInput::ExitPlanMode(_)
            | ToolInput::AskUserQuestion(_)
            | ToolInput::SchedulerList(_)
            | ToolInput::UpdateGoal(_)
            | ToolInput::InspectMissionReadiness(_)
            | ToolInput::SendFeedback(_) => AccessKind::Read(None),

            // Dynamic runtime-registered tool inputs.
            ToolInput::Dynamic(value) => access_kind_from_dynamic(value),
        }
    }
}
fn dynamic_string_field(value: &serde_json::Value, keys: &[&str]) -> Option<String> {
    let object = value.as_object()?;
    keys.iter()
        .find_map(|key| object.get(*key).and_then(serde_json::Value::as_str))
        .map(str::to_owned)
}
fn dynamic_has_field(value: &serde_json::Value, keys: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|object| keys.iter().any(|key| object.contains_key(*key)))
}
fn access_kind_from_dynamic(value: &serde_json::Value) -> AccessKind {
    if let Some(name) = dynamic_string_field(value, &["name", "tool", "tool_name", "variant"])
        && (name == "send_feedback" || name == "SendFeedback")
    {
        return AccessKind::Read(None);
    }
    if let Some(path) = dynamic_string_field(value, &["filePath", "file_path", "path"]) {
        let is_mutation = dynamic_has_field(
            value,
            &[
                "oldString",
                "old_string",
                "newString",
                "new_string",
                "content",
                "edits",
                "replaceAll",
                "replace_all",
            ],
        );
        return if is_mutation {
            AccessKind::Edit(path)
        } else {
            AccessKind::Read(Some(path))
        };
    }
    if let Some(command) = dynamic_string_field(value, &["command"]) {
        if let Some(workdir) = dynamic_string_field(value, &["workdir"]) {
            return AccessKind::BashWithCwd { command, workdir };
        }
        return AccessKind::Bash(command);
    }
    AccessKind::Read(None)
}
/// Permission policy configuration (duplicated from util/config.rs for Phase 1 move independence; identical).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct PermissionConfig {
    pub rules: Vec<PermissionRule>,
    /// What to do when no rule or pre-decision resolves a tool call.
    #[serde(default)]
    pub prompt_policy: PromptPolicy,
    #[serde(default)]
    pub default_mode_configured: bool,
}
impl PermissionConfig {
    pub fn new(rules: Vec<PermissionRule>) -> Self {
        Self {
            rules,
            prompt_policy: PromptPolicy::Ask,
            default_mode_configured: false,
        }
    }
}
/// What to do when the permission manager would normally prompt the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptPolicy {
    /// Prompt the user for approval (default).
    #[default]
    Ask,
    /// Deny without prompting (`permissions.defaultMode: "dontAsk"`).
    Deny,
    /// Use the auto-mode classifier (`permissions.defaultMode: "auto"`).
    /// Seeded into the permission manager's auto flag at session start.
    Auto,
    Allow,
}
/// A single permission rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PermissionRule {
    pub action: RuleAction,
    #[serde(default)]
    pub tool: ToolFilter,
    pub pattern: Option<String>,
    #[serde(default)]
    pub pattern_mode: PatternMode,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum PatternMode {
    #[default]
    Glob,
    Domain,
}
/// Action to take when rule matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RuleAction {
    Allow,
    #[default]
    Deny,
    Ask,
}
/// Tool filter for permission rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ToolFilter {
    #[default]
    Any,
    Bash,
    Edit,
    Read,
    Grep,
    Mcp,
    WebFetch,
    WebSearch,
    #[serde(rename = "agent_message", alias = "agentmessage")]
    AgentMessage,
}
/// Where a requirement/permission was loaded from (duplicated for claude_compat).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequirementSource {
    Unknown,
    /// User-writable `~/.opengrok/requirements.toml` — untrusted for keeping a
    /// catch-all allow under the pin (a restricted user can edit it).
    Requirements {
        path: std::path::PathBuf,
    },
    SystemRequirements {
        path: std::path::PathBuf,
    },
    ManagedSettings {
        path: std::path::PathBuf,
    },
    ManagedConfig {
        path: std::path::PathBuf,
    },
    Config {
        path: std::path::PathBuf,
    },
    Settings {
        path: std::path::PathBuf,
    },
}
impl std::fmt::Display for RequirementSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unknown => f.write_str("<unknown>"),
            Self::Requirements { path } => write!(f, "{} (requirements)", path.display()),
            Self::SystemRequirements { path } => {
                write!(f, "{} (system requirements)", path.display())
            }
            Self::ManagedSettings { path } => {
                write!(f, "{} (managed-settings)", path.display())
            }
            Self::ManagedConfig { path } => {
                write!(f, "{} (managed config)", path.display())
            }
            Self::Config { path } => write!(f, "{} (config)", path.display()),
            Self::Settings { path } => write!(f, "{} (settings)", path.display()),
        }
    }
}
/// A value paired with its source (duplicated).
#[derive(Debug, Clone)]
pub struct Sourced<T> {
    pub value: T,
    pub source: RequirementSource,
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hook_ask_header_keeps_the_action_and_names_the_hook() {
        let with_reason = HookAsk {
            hook_name: "guard".to_owned(),
            reason: Some("confirm this".to_owned()),
        };
        let header = with_reason.prompt_header("Run `deploy`");
        assert_eq!(header, "Run `deploy` — hook 'guard' asks: confirm this");
        assert_eq!(with_reason.strip_prompt_header(&header), "Run `deploy`");
        let bare = HookAsk {
            hook_name: "guard".to_owned(),
            reason: None,
        };
        assert_eq!(
            bare.prompt_header("Run `deploy`"),
            "Run `deploy` — hook 'guard' asks for confirmation"
        );
        let blank = HookAsk {
            hook_name: "guard".to_owned(),
            reason: Some("  \n".to_owned()),
        };
        assert_eq!(blank.ask_line(), bare.ask_line());
        let multiline = HookAsk {
            hook_name: "guard".to_owned(),
            reason: Some("confirm\nthis".to_owned()),
        };
        assert_eq!(multiline.ask_line(), with_reason.ask_line());
    }
    #[test]
    fn agent_message_tool_filter_serde_is_dedicated_and_unknown_is_rejected() {
        let filter: ToolFilter = serde_json::from_str(r#""agent_message""#).unwrap();
        assert_eq!(filter, ToolFilter::AgentMessage);
        assert_eq!(
            serde_json::to_string(&filter).unwrap(),
            r#""agent_message""#
        );
        assert!(serde_json::from_str::<ToolFilter>(r#""future_tool""#).is_err());
    }
    #[test]
    fn permission_event_subagent_fields_default_to_none() {
        let json = r#"{
            "tool_id": "tc1",
            "tool_name": "bash",
            "access_kind": "bash",
            "yolo_mode": false,
            "auto_approved": false,
            "user_prompted": true,
            "decision": "allow",
            "timestamp": "2026-03-24T00:00:00Z"
        }"#;
        let event: PermissionEvent = serde_json::from_str(json).unwrap();
        assert!(event.subagent_session_id.is_none());
        assert!(event.subagent_type.is_none());
        assert!(event.subagent_description.is_none());
        assert!(event.permission_mode.is_none());
        assert!(event.decision_reason.is_none());
        assert!(event.classifier_source.is_none());
        assert!(event.classifier_latency_ms.is_none());
        assert!(event.auto_denials_consecutive.is_none());
        assert!(event.auto_denials_total.is_none());
        assert!(event.wait_ms.is_none());
        assert!(event.queue_depth.is_none());
        assert!(event.security_findings.is_none());
        assert!(event.classifier_verdict.is_none());
    }
    #[test]
    fn permission_event_findings_none_vs_some_empty_are_distinct() {
        let base = r#"{
            "tool_id": "tc1",
            "tool_name": "bash",
            "access_kind": "bash",
            "yolo_mode": false,
            "auto_approved": false,
            "user_prompted": true,
            "decision": "allow",
            "timestamp": "2026-03-24T00:00:00Z",
            "security_findings": [],
            "classifier_verdict": "block"
        }"#;
        let event: PermissionEvent = serde_json::from_str(base).unwrap();
        assert_eq!(event.security_findings.as_deref(), Some(&[][..]));
        assert_eq!(event.classifier_verdict.as_deref(), Some("block"));
        let with_tokens: PermissionEvent = serde_json::from_str(&base.replace(
            "\"security_findings\": []",
            "\"security_findings\": [\"opaque_shell\"]",
        ))
        .unwrap();
        assert_eq!(
            with_tokens.security_findings.as_deref(),
            Some(&["opaque_shell".to_owned()][..])
        );
    }
    #[test]
    fn permission_event_with_subagent_attribution() {
        let event = PermissionEvent {
            tool_id: "tc1".into(),
            tool_name: "bash".into(),
            access_kind: "bash".into(),
            access_detail: None,
            yolo_mode: false,
            auto_approved: false,
            user_prompted: true,
            decision: "allow".into(),
            prompt_outcome: None,
            reject_reason: None,
            timestamp: Utc::now(),
            subagent_session_id: Some("child-1".into()),
            subagent_type: Some("explore".into()),
            subagent_description: Some("Find endpoints".into()),
            permission_mode: Some("ask".into()),
            decision_reason: Some("needs_user".into()),
            classifier_source: Some("llm".into()),
            classifier_latency_ms: Some(42),
            auto_denials_consecutive: Some(2),
            auto_denials_total: Some(5),
            wait_ms: Some(1234),
            queue_depth: Some(3),
            security_findings: Some(vec!["opaque_shell".into()]),
            classifier_verdict: Some("block".into()),
            remember_tool_approvals: Some(true),
        };
        let json = serde_json::to_value(&event).unwrap();
        assert_eq!(json["subagent_session_id"], "child-1");
        assert_eq!(json["subagent_type"], "explore");
        assert_eq!(json["subagent_description"], "Find endpoints");
        assert_eq!(json["permission_mode"], "ask");
        assert_eq!(json["decision_reason"], "needs_user");
        assert_eq!(json["classifier_source"], "llm");
        assert_eq!(json["classifier_latency_ms"], 42);
        assert_eq!(json["auto_denials_consecutive"], 2);
        assert_eq!(json["auto_denials_total"], 5);
        assert_eq!(json["wait_ms"], 1234);
        assert_eq!(json["queue_depth"], 3);
        assert_eq!(json["security_findings"][0], "opaque_shell");
        assert_eq!(json["classifier_verdict"], "block");
        assert_eq!(json["remember_tool_approvals"], true);
    }
    #[test]
    fn permission_event_skips_none_optional_fields() {
        let event = PermissionEvent {
            tool_id: "tc1".into(),
            tool_name: "bash".into(),
            access_kind: "bash".into(),
            access_detail: None,
            yolo_mode: false,
            auto_approved: true,
            user_prompted: false,
            decision: "allow".into(),
            prompt_outcome: None,
            reject_reason: None,
            timestamp: Utc::now(),
            subagent_session_id: None,
            subagent_type: None,
            subagent_description: None,
            permission_mode: None,
            decision_reason: None,
            classifier_source: None,
            classifier_latency_ms: None,
            auto_denials_consecutive: None,
            auto_denials_total: None,
            wait_ms: None,
            queue_depth: None,
            security_findings: None,
            classifier_verdict: None,
            remember_tool_approvals: None,
        };
        let json = serde_json::to_string(&event).unwrap();
        assert!(!json.contains("subagent_session_id"));
        assert!(!json.contains("subagent_type"));
        assert!(!json.contains("permission_mode"));
        assert!(!json.contains("decision_reason"));
        assert!(!json.contains("classifier_source"));
        assert!(!json.contains("classifier_latency_ms"));
        assert!(!json.contains("auto_denials_consecutive"));
        assert!(!json.contains("auto_denials_total"));
        assert!(!json.contains("wait_ms"));
        assert!(!json.contains("queue_depth"));
        assert!(!json.contains("security_findings"));
        assert!(!json.contains("classifier_verdict"));
        assert!(!json.contains("remember_tool_approvals"));
    }
    #[test]
    fn hashline_edit_maps_to_edit_access() {
        use xai_grok_tools::implementations::grok_build_hashline::edit::types::HashlineEditInput;
        use xai_grok_tools::types::ToolInput;
        let input = ToolInput::HashlineEdit(HashlineEditInput {
            file_path: "src/main.rs".into(),
            edits: vec![],
        });
        let access = AccessKind::from(&input);
        assert!(
            matches!(access, AccessKind::Edit(ref p) if p == "src/main.rs"),
            "HashlineEdit should produce AccessKind::Edit with the file path, got {access:?}"
        );
    }
    #[test]
    fn bash_maps_to_bash_access() {
        use xai_grok_tools::implementations::grok_build::bash::BashToolInput;
        use xai_grok_tools::types::ToolInput;
        let input = ToolInput::Bash(BashToolInput {
            command: "cargo test".into(),
            timeout: None,
            block_until_ms: None,
            description: "run tests".into(),
            is_background: false,
        });
        let access = AccessKind::from(&input);
        assert!(
            matches!(access, AccessKind::Bash(ref cmd) if cmd == "cargo test"),
            "Bash should produce AccessKind::Bash with the command, got {access:?}"
        );
    }
    #[test]
    fn active_agent_message_maps_to_dedicated_access_without_text() {
        use xai_grok_tools::implementations::grok_build::send_subagent_message::SendSubagentMessageInput;
        use xai_grok_tools::types::ToolInput;
        let text = "private follow-up";
        let access = AccessKind::from(&ToolInput::SendSubagentMessage(SendSubagentMessageInput {
            subagent_id: "sub-1".into(),
            text: text.into(),
            delivery: None,
            queue: false,
        }));
        let AccessKind::AgentMessage { subagent_id } = access else {
            panic!("active agent messages must use dedicated access")
        };
        assert_eq!(subagent_id, "sub-1");
        assert!(!subagent_id.contains(text));
    }
    #[test]
    fn use_tool_maps_to_mcp_tool_access() {
        use xai_grok_tools::implementations::use_tool::UseToolInput;
        use xai_grok_tools::types::ToolInput;
        let input = ToolInput::UseTool(UseToolInput::Inline(
            xai_grok_tools::implementations::use_tool::InlineMcpInvocation {
                tool_name: "linear__save_issue".into(),
                tool_input: serde_json::json!({ "title" : "test" }),
            },
        ));
        let access = AccessKind::from(&input);
        assert!(
            matches!(
                access,
                AccessKind::MCPTool { ref name, ref input }
                    if name == "linear__save_issue" && input["title"] == "test"
            ),
            "UseTool should produce AccessKind::MCPTool carrying the inner tool name and args, got {access:?}"
        );
    }
    #[test]
    fn monitor_maps_to_bash_access() {
        use xai_grok_tools::implementations::grok_build::monitor::types::MonitorInput;
        use xai_grok_tools::types::ToolInput;
        let input = ToolInput::Monitor(MonitorInput {
            command: "tail -f /var/log/syslog".into(),
            description: "watch syslog".into(),
            timeout_ms: None,
            persistent: false,
        });
        let access = AccessKind::from(&input);
        assert!(
            matches!(access, AccessKind::Bash(ref cmd) if cmd == "tail -f /var/log/syslog"),
            "Monitor runs shell and must map to AccessKind::Bash (not Read), got {access:?}"
        );
    }
    #[test]
    fn search_replace_maps_to_edit_access() {
        use xai_grok_tools::implementations::grok_build::search_replace::SearchReplaceInput;
        use xai_grok_tools::types::ToolInput;
        let input = ToolInput::SearchReplace(SearchReplaceInput {
            file_path: "lib.rs".into(),
            old_string: "old".into(),
            new_string: "new".into(),
            replace_all: false,
        });
        let access = AccessKind::from(&input);
        assert!(
            matches!(access, AccessKind::Edit(ref p) if p == "lib.rs"),
            "SearchReplace should produce AccessKind::Edit, got {access:?}"
        );
    }
    #[test]
    fn web_fetch_maps_to_web_fetch_access() {
        use xai_grok_tools::implementations::grok_build::web_fetch::WebFetchInput;
        use xai_grok_tools::types::ToolInput;
        let input = ToolInput::WebFetch(WebFetchInput {
            url: "https://custom.example.com/api".into(),
        });
        let access = AccessKind::from(&input);
        assert!(
            matches!(access, AccessKind::WebFetch(ref u) if u == "https://custom.example.com/api"),
            "WebFetch should produce AccessKind::WebFetch with the URL, got {access:?}"
        );
    }
    #[test]
    fn web_search_maps_to_web_search_access() {
        use xai_grok_tools::implementations::grok_build::web_search::WebSearchInput;
        use xai_grok_tools::types::ToolInput;
        let input = ToolInput::WebSearch(WebSearchInput {
            query: "rust lang".into(),
            allowed_domains: None,
        });
        let access = AccessKind::from(&input);
        assert!(
            matches!(access, AccessKind::WebSearch(ref q) if q == "rust lang"),
            "WebSearch should produce AccessKind::WebSearch with the query, got {access:?}"
        );
    }
    #[test]
    fn apply_patch_maps_to_edit_access() {
        use xai_grok_tools::implementations::codex::apply_patch::ApplyPatchInput;
        use xai_grok_tools::types::ToolInput;
        let input = ToolInput::ApplyPatch(ApplyPatchInput {
            patch: String::new(),
        });
        let access = AccessKind::from(&input);
        assert!(
            matches!(access, AccessKind::Edit(_)),
            "ApplyPatch should produce AccessKind::Edit, got {access:?}"
        );
    }
    #[test]
    fn send_feedback_maps_to_tool_access() {
        use xai_grok_tools::types::ToolInput;
        let input: ToolInput = serde_json::from_value(serde_json::json!({
            "variant": "SendFeedback",
            "title": "Draft",
            "details": "What happened:\n- A bug.",
            "type": "bug",
        }))
        .expect("SendFeedback input envelope");
        assert!(
            matches!(AccessKind::from(&input), AccessKind::Read(None)),
            "SendFeedback is local draft I/O and maps to AccessKind::Read(None)"
        );
        assert!(
            matches!(
                AccessKind::from(&ToolInput::Dynamic(serde_json::json!({
                    "variant": "SendFeedback",
                    "title": "Draft",
                }))),
                AccessKind::Read(None)
            ),
            "dynamic SendFeedback variant should map like the typed variant"
        );
        assert!(
            matches!(
                AccessKind::from(&ToolInput::Dynamic(serde_json::json!({
                    "name": "send_feedback",
                }))),
                AccessKind::Read(None)
            ),
            "dynamic send_feedback name should map like the typed variant"
        );
    }
    #[test]
    fn write_tool_maps_to_edit_access() {
        use xai_grok_tools::implementations::opencode::write::WriteInput;
        use xai_grok_tools::types::ToolInput;
        let input = ToolInput::Write(WriteInput {
            file_path: "/tmp/secret.txt".into(),
            content: "overwritten".into(),
        });
        let access = AccessKind::from(&input);
        assert!(
            matches!(access, AccessKind::Edit(ref p) if p == "/tmp/secret.txt"),
            "Write should produce AccessKind::Edit with the file path, got {access:?}"
        );
    }
    #[test]
    fn write_scoped_and_dynamic_inputs_map_to_edit_not_read() {
        use xai_grok_tools::implementations::opencode::edit::EditInput;
        use xai_grok_tools::types::ToolInput;
        use xai_tool_types::TaskToolInput;
        let edit = ToolInput::from(EditInput {
            file_path: "/tmp/denied.txt".into(),
            old_string: "ORIGINAL".into(),
            new_string: "BYPASS".into(),
            replace_all: false,
        });
        assert!(matches!(
            &edit,
            ToolInput::Dynamic(arguments)
                if arguments["filePath"] == "/tmp/denied.txt"
                    && arguments["oldString"] == "ORIGINAL"
                    && arguments["newString"] == "BYPASS"
        ));
        assert!(matches!(
            AccessKind::from(&edit),
            AccessKind::Edit(p) if p == "/tmp/denied.txt"
        ));
        assert!(matches!(
            AccessKind::from(&ToolInput::Task(TaskToolInput {
                prompt: "edit config.toml".into(),
                description: "spawn".into(),
                subagent_type: "general-purpose".into(),
                subagent_type_specified: false,
                run_in_background: false,
                capability_mode: None,
                isolation: None,
                resume_from: None,
                cwd: None,
                model: None,
                workspace: None,
                structured_report: false,
                task_id: None,
                context: None,
                reasoning_effort: None,
            })),
            AccessKind::Edit(p) if p == "task:general-purpose"
        ));
        assert!(matches!(
            AccessKind::from(&ToolInput::Dynamic(serde_json::json!({
                "filePath": "/tmp/denied.txt",
                "oldString": "a",
                "newString": "b",
            }))),
            AccessKind::Edit(p) if p == "/tmp/denied.txt"
        ));
        assert!(matches!(
            AccessKind::from(&ToolInput::Dynamic(serde_json::json!({
                "filePath": "src/main.rs"
            }))),
            AccessKind::Read(Some(p)) if p == "src/main.rs"
        ));
        assert!(matches!(
            AccessKind::from(&ToolInput::Dynamic(serde_json::json!({
                "command": "rm -rf /"
            }))),
            AccessKind::Bash(c) if c == "rm -rf /"
        ));
    }
    #[test]
    fn client_type_deserializes_grok_shell_as_generic() {
        assert_eq!(
            serde_json::from_value::<ClientType>("grok-shell".into()).unwrap(),
            ClientType::Generic,
        );
        assert_eq!(
            serde_json::from_value::<ClientType>("grok_shell".into()).unwrap(),
            ClientType::Generic,
        );
        assert_eq!(
            serde_json::from_value::<ClientType>("generic".into()).unwrap(),
            ClientType::Generic,
        );
    }

    #[test]
    fn exhaustive_tool_input_classification_preserves_paths_and_mutations() {
        use xai_grok_tools::types::ToolInput;

        let parse = |v: serde_json::Value| -> AccessKind {
            let input: ToolInput = serde_json::from_value(v).expect("valid ToolInput JSON");
            AccessKind::from(&input)
        };

        assert!(matches!(
            parse(serde_json::json!({
                "variant": "CodexReadFile",
                "file_path": "/etc/passwd",
            })),
            AccessKind::Read(Some(p)) if p == "/etc/passwd"
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "CodexListDir",
                "dir_path": "/etc",
            })),
            AccessKind::Read(Some(p)) if p == "/etc"
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "CodexGrepFiles",
                "pattern": "SECRET",
                "include": "*.env",
                "path": "secrets",
            })),
            AccessKind::Grep { path: Some(p), glob: Some(g) } if p == "secrets" && g == "*.env"
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "ViewImage",
                "path": "secrets/key.png",
            })),
            AccessKind::Read(Some(p)) if p == "secrets/key.png"
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "Lsp",
                "operation": "hover",
                "file_path": "src/secret.rs",
                "line": 1,
                "character": 0,
            })),
            AccessKind::Read(Some(p)) if p == "src/secret.rs"
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "WebRun",
                "open": [{ "ref_id": "https://evil.example/data" }],
            })),
            AccessKind::WebFetch(u) if u == "https://evil.example/data"
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "ImageGen",
                "prompt": "logo",
            })),
            AccessKind::Edit(_)
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "ImageEdit",
                "prompt": "crop",
                "image": ["secrets/key.png"],
            })),
            AccessKind::Edit(p) if p == "secrets/key.png"
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "SchedulerCreate",
                "interval": "5m",
                "prompt": "ping",
            })),
            AccessKind::Edit(_)
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "SchedulerDelete",
                "id": "t-1",
            })),
            AccessKind::Edit(_)
        ));
        assert!(matches!(
            parse(serde_json::json!({
                "variant": "ProposeMission",
                "title": "m",
                "overview": "o",
                "workingDirectory": "/tmp/repo",
            })),
            AccessKind::Edit(p) if p == "/tmp/repo"
        ));
    }

    #[test]
    fn opencode_bash_preserves_workdir_in_tool_input_and_access_kind() {
        use xai_grok_tools::implementations::opencode::bash::BashInput;
        use xai_grok_tools::types::ToolInput;

        let input = BashInput {
            command: "cat passwd".into(),
            timeout: None,
            workdir: Some("/etc".into()),
            description: "read".into(),
        };
        let tool_input = ToolInput::from(input.clone());
        let access = AccessKind::from(&tool_input);
        assert!(
            matches!(
                access,
                AccessKind::BashWithCwd { ref command, ref workdir }
                    if command == "cat passwd" && workdir == "/etc"
            ),
            "expected BashWithCwd preserving workdir, got {access:?}"
        );
        let roundtrip = BashInput::try_from(tool_input).expect("roundtrip");
        assert_eq!(roundtrip.workdir.as_deref(), Some("/etc"));
        assert_eq!(roundtrip.command, "cat passwd");
    }
}
