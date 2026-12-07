//! API-agnostic conversation representation.
//!
//! This module provides types that can be converted to either:
//! - Chat Completions API (`ChatCompletionRequest`)
//! - Responses API (`CreateResponse`)
//!
//! The internal representation captures a superset of features from both APIs,
//! allowing seamless switching between backends via configuration.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::rs;
use crate::tool_overrides::{ToolOverrides, WebSearchOptions, XSearchOptions, drop_empty};
use crate::types::{
    ChatCompletionRequest, ChatContentBlock, ChatRequestMessage, ChatResponseMessage, FinishReason,
    ImageUrl, MessageContent, Role, ToolCallRequest, ToolChoice, ToolDefinition, TraceContext,
    Usage,
};

// ============================================================================
// Core Conversation Types
// ============================================================================

/// A single item in a conversation - the unified internal representation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ConversationItem {
    /// System instructions/prompt
    System(SystemItem),
    /// User input message
    User(UserItem),
    /// Assistant response
    Assistant(AssistantItem),
    /// Tool/function result
    ToolResult(ToolResultItem),
    /// Output from a native Responses custom-tool call.
    ///
    /// Unlike [`ToolResult`][ConversationItem::ToolResult], custom tools may
    /// emit more than one output item for a single call (for example Code
    /// Mode's `notify` updates followed by a final result). Each output keeps
    /// its own optional item ID and ordered content blocks, so replay does not
    /// collapse repeated outputs or reorder text around images.
    CustomToolOutput(CustomToolOutputItem),
    /// A tool call executed server-side by the backend agentic sampler
    /// (e.g. web search, X search, code interpreter). These are NOT
    /// executed by the client — the server already ran them and fed
    /// results into the model's context. Stored so they can be:
    /// 1. Persisted to chat_history.jsonl for session replay/fork
    /// 2. Sent back to the Responses API as input items for context continuity
    /// 3. Rendered by the pager (search queries, sources, etc.)
    BackendToolCall(BackendToolCallItem),
    /// A reasoning item from the Responses API, stored as a sibling of the
    /// assistant message so that:
    ///
    /// 1. N parallel `tco_*` reasoning items (one per backend tool call)
    ///    round-trip losslessly without last-write-wins clobbering.
    /// 2. The interleaved order of `[reasoning, tool_call, reasoning, ...,
    ///    message]` produced by the model is preserved byte-stable across
    ///    turns, which is what lets the server-side prefix KV-cache hit.
    ///
    /// Wraps `rs::ReasoningItem` directly (symmetric with `BackendToolCall`
    /// wrapping `rs::WebSearchToolCall` etc.) so no field is dropped on the
    /// way through.
    Reasoning(rs::ReasoningItem),
}

/// System message content
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemItem {
    pub content: Arc<str>,
}

/// Reason why a `UserItem` was synthesized by the runtime rather than typed
/// by a real user.  Stored alongside the item so downstream code (pruning,
/// replay, analytics) can distinguish synthetic injections from real input
/// without parsing message text.
///
/// Serialized as a lowercase string (e.g. `"auto_continue"`).
/// Unknown variants (from future clients or removed historical tags such as
/// `"doom_loop_warning"`) deserialize as [`SyntheticReason::Unknown`]
/// so old clients can still read sessions written by newer versions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyntheticReason {
    /// Metadata injected by the compaction pipeline (e.g., re-read file
    /// contents). Not real user input.
    CompactionMeta,
    /// Runtime-injected `<system-reminder>` message. Not real user input.
    SystemReminder,
    /// Continue reminder after a salvaged Length truncation.
    /// Distinct from [`Self::SystemReminder`] so report assembly joins segments around exactly this reminder and no other.
    LengthContinue,
    /// Project-level instruction message (AGENTS.md / CLAUDE.md) injected at session spawn.
    /// Invariant: once placed, never replaced (replacing it would bust the KV-cache prefix).
    ProjectInstructions,
    /// Injected by the auto-continue logic after compaction so the agent
    /// keeps working.  Not real user input.
    AutoContinue,
    /// Injected by the auto-recovery logic after a transient tool failure
    /// to retry the operation.  Not real user input.
    AutoRecovery,
    /// User-initiated mid-turn interjection sent via Ctrl+Enter while the
    /// model was actively running.  Injected between tool batches so the
    /// model sees it as steering context without canceling the turn.
    Interjection,
    /// Auto-wake synthetic prompt injected when a background bash task
    /// completed.  Wakes the agent for a new turn.
    TaskCompleted,
    /// Auto-wake synthetic prompt injected when a background subagent
    /// completed.  Wakes the agent for a new turn.
    SubagentCompleted,
    /// Idle-gated notification drain: batched monitor events and/or bash
    /// task completions drained when the session is idle.  Wakes the agent.
    NotificationDrain,
    /// Goal orchestrator summary turn.  The goal system triggers a model
    /// turn so it can print visible progress.  Wakes the agent.
    GoalSummary,
    /// Goal-achievement classifier nudge injected after the classifier
    /// rejects an `update_goal(completed: true)` attempt. Wakes the
    /// agent with a "not yet achieved — keep working" reminder pointing
    /// at the persisted details file.
    GoalClassifierNudge,
    /// Scheduled task (`/loop`) prompt fired by the scheduler.  Wakes the
    /// agent.
    SchedulerFired,
    /// Mailbox message routed from another agent in the same collaboration
    /// team.  Wakes the agent.  Model-authored input, never user consent.
    AgentMessage,
    /// Feedback from a `Stop`/`SubagentStop` hook that blocked the agent from
    /// stopping. Injected in-turn so the model keeps working within the same turn.
    StopHookFeedback,
    /// Working-directory switch context appended after a session relocation.
    /// Carries a generation marker so recovery can detect an existing append.
    WorkingDirectorySwitch,
    /// Catch-all for unknown/future variants.  Preserves forward compatibility
    /// so older clients can deserialize sessions written by newer versions.
    #[serde(other)]
    Unknown,
}

impl SyntheticReason {
    /// Whether a user item with this reason **starts a prompt turn** — i.e.
    /// the turn pipeline pushed it while consuming a `prompt_index` slot
    /// (auto-wake and other server-initiated turns), as opposed to a
    /// mid-turn injection that never incremented the index.
    ///
    /// Used by [`conversation_truncate_for_prompt`]'s counting fallback for
    /// items persisted before [`UserItem::prompt_index`] existed. Exhaustive
    /// match — adding a variant forces an explicit decision here.
    ///
    /// `GoalSummary` is deliberately `false`: the same reason tags both the
    /// legacy goal-continuation *turn* (index-consuming) and the in-turn goal
    /// directive (mid-turn). Counting it would over-truncate the common
    /// in-turn case; marker-carrying items don't rely on this predicate.
    pub fn starts_prompt_turn(&self) -> bool {
        match self {
            Self::TaskCompleted
            | Self::SubagentCompleted
            | Self::NotificationDrain
            | Self::GoalClassifierNudge
            | Self::SchedulerFired
            | Self::AgentMessage => true,
            Self::CompactionMeta
            | Self::SystemReminder
            | Self::LengthContinue
            | Self::ProjectInstructions
            | Self::AutoContinue
            | Self::AutoRecovery
            | Self::Interjection
            | Self::GoalSummary
            | Self::StopHookFeedback
            | Self::WorkingDirectorySwitch
            | Self::Unknown => false,
        }
    }
}

/// How the user *fatally* interrupted (cancelled) the turn immediately
/// preceding this *real* user message. Set only on genuine user messages
/// (`synthetic_reason == None`) that directly follow a cancelled turn, so
/// downstream code (replay, analytics, the model itself) can see that the user
/// redirected after stopping work — without parsing message text.
///
/// Reserved for the *fatal* user-interrupt causes that end the turn:
/// `mid_turn_abort` (ESC / Ctrl+C), `permission_rejected`, `permission_cancelled`.
/// A mid-turn *interjection* is deliberately NOT represented here — it does not
/// cancel the turn and is captured on its own message via
/// [`SyntheticReason::Interjection`] (and the `interjected` telemetry event).
/// Automatic terminations (hook-denied, max-turns) are not user interrupts
/// and never set this.
///
/// Serialized as a lowercase string. Unknown variants from future writers
/// deserialize as [`PriorTurnInterrupt::Unknown`] for forward compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorTurnInterrupt {
    /// Previous turn was aborted mid-flight (ESC / Ctrl+C while streaming or
    /// running tools).
    MidTurnAbort,
    /// User clicked "No" on a permission prompt, ending the previous turn.
    PermissionRejected,
    /// User cancelled a permission prompt (Cmd+C), ending the previous turn.
    PermissionCancelled,
    /// Forward-compat catch-all for variants written by newer clients.
    #[serde(other)]
    Unknown,
}

/// User message with text and optional images
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UserItem {
    pub content: Vec<ContentPart>,
    /// Set when this item was synthesized by the runtime rather than typed by
    /// a real user.  `None` for all genuine user messages.
    ///
    /// Uses `skip_serializing_if` so old JSONL sessions that lack this field
    /// deserialize correctly (`serde(default)` fills in `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic_reason: Option<SyntheticReason>,
    /// Relocation generation for a working-directory switch reminder.
    /// Structural metadata keeps recovery dedup independent of reminder text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd_generation: Option<u64>,
    /// Set on a genuine user message that directly follows a user-interrupted
    /// turn (see [`PriorTurnInterrupt`]). `None` for synthetic messages and for
    /// real messages that did not follow an interrupt. `skip_serializing_if`
    /// keeps old sessions/round-trips byte-stable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_turn_interrupt: Option<PriorTurnInterrupt>,
    /// Prompt-turn index this user item started, recorded at push time. Same
    /// coordinate space as the session's `prompt_index` / rewind targets
    /// (every `handle_prompt` turn counts, synthetic-origin turns included)
    /// and the `promptIndex` meta on `UserMessageChunk` updates.
    ///
    /// `None` for items that do not start a turn (the `<user_info>` preamble,
    /// mid-turn synthetic injections, freshly rebuilt compaction messages —
    /// though tail messages cloned into a compacted history keep their
    /// markers) and for items persisted before this field existed. Rewind
    /// truncation prefers a present value over counting
    /// ([`conversation_truncate_for_prompt`]).
    ///
    /// Caveat: session resume recounts `prompt_index` from `updates.jsonl`,
    /// which can drift from this coordinate (interjection echoes, image-only
    /// prompts), so markers stamped before and after a restart may disagree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_index: Option<usize>,
}

/// Assistant response with tool calls.
///
/// Reasoning items, when present, sit beside this item as
/// `ConversationItem::Reasoning(_)` siblings preceding the assistant turn —
/// not bundled here. That keeps N parallel reasoning items (e.g. `tco_*`
/// blobs from parallel backend tool calls) lossless and preserves the
/// interleaved order the model emits. Old sessions on disk may still carry
/// a `reasoning` field; serde silently ignores it on read (no
/// `deny_unknown_fields`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssistantItem {
    /// Text content of the response
    pub content: Arc<str>,
    /// Tool calls made by the assistant (client must execute these locally)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// The model that generated this response
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "system_fingerprint",
        deserialize_with = "crate::serde_helpers::empty_string_as_none"
    )]
    pub model_fingerprint: Option<String>,
    /// The reasoning effort the server applied for this response, echoed on
    /// `response.reasoning.effort` (Responses API). Stored beside
    /// `model_id`/`model_fingerprint` so per-response effort survives
    /// mid-session model/effort switches. `None` for synthetic items and
    /// backends that don't echo it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<crate::ReasoningEffort>,
}

/// Tool result message
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResultItem {
    /// ID of the tool call this is responding to
    pub tool_call_id: String,
    /// The result content
    pub content: Arc<str>,
    /// Inline images associated with this tool result (e.g. from `read_file`
    /// on an image/PDF). When non-empty, the API conversion layers embed
    /// these directly in the tool result message instead of requiring a
    /// separate follow-up user message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ContentPart>,
    /// Ordered native output blocks for Responses tools that return mixed
    /// text/images. This is separate from legacy `content` + `images` so old
    /// persisted conversations retain their exact behavior.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ordered_content: Vec<CustomToolOutputContent>,
}

/// One native Responses custom-tool-call output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CustomToolOutputItem {
    /// Provider call ID shared with the originating custom-tool call.
    pub call_id: String,
    /// Unique Responses item ID for this particular output, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_id: Option<String>,
    /// Tool name retained as conversation metadata for rendering/diagnostics.
    /// The Responses input schema does not currently accept it on replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Ordered output blocks. Text/image interleaving is significant.
    pub content: Vec<CustomToolOutputContent>,
}

impl CustomToolOutputItem {
    /// Construct an output with no provider item ID or tool-name metadata.
    pub fn new(
        call_id: impl Into<String>,
        content: impl IntoIterator<Item = CustomToolOutputContent>,
    ) -> Self {
        Self {
            call_id: call_id.into(),
            item_id: None,
            name: None,
            content: content.into_iter().collect(),
        }
    }

    /// Construct a text-only output.
    pub fn text(call_id: impl Into<String>, text: impl Into<Arc<str>>) -> Self {
        Self::new(
            call_id,
            [CustomToolOutputContent::Text { text: text.into() }],
        )
    }

    pub fn with_item_id(mut self, item_id: impl Into<String>) -> Self {
        self.item_id = Some(item_id.into());
        self
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Flatten text blocks for display/token-estimation without disturbing
    /// the stored block order.
    pub fn text_content(&self) -> String {
        self.content
            .iter()
            .filter_map(|part| match part {
                CustomToolOutputContent::Text { text } => Some(text.as_ref()),
                CustomToolOutputContent::Image { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// A server-side tool call from the backend agentic sampler.
///
/// Wraps the typed Responses API output items so they can be round-tripped
/// back to the server and rendered by the pager.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendToolCallItem {
    /// The specific backend tool that was called.
    pub kind: BackendToolKind,
}

impl BackendToolCallItem {
    /// The backend-tool-call id (the `id` field on the underlying
    /// `rs::WebSearchToolCall` / `rs::CustomToolCall` /
    /// `rs::CodeInterpreterToolCall`). Used by the legacy-session
    /// upgrader to dedupe against the same call when it also appears
    /// inside a sibling assistant's `raw_output` array.
    pub fn id(&self) -> &str {
        match &self.kind {
            BackendToolKind::WebSearch(ws) => ws.id.as_str(),
            BackendToolKind::XSearch(ct) => ct.id.as_str(),
            BackendToolKind::CodeInterpreter(ci) => ci.id.as_str(),
            BackendToolKind::CodexRawInput(item) => item.id.as_str(),
        }
    }

    /// Human-readable summary for token estimation and text extraction.
    pub fn text_summary(&self) -> String {
        match &self.kind {
            BackendToolKind::WebSearch(ws) => {
                // The sentinel stands in for an action Codex never sent;
                // there is no query or URL worth rendering.
                if is_sentinel_web_search_action(&ws.action) {
                    return "[backend web_search]".to_owned();
                }
                let action_desc = match &ws.action {
                    rs::WebSearchToolCallAction::Search(s) => format!("search: {}", s.query),
                    rs::WebSearchToolCallAction::OpenPage(o) => {
                        format!("open: {}", o.url.as_deref().unwrap_or("?"))
                    }
                    rs::WebSearchToolCallAction::Find(f)
                    | rs::WebSearchToolCallAction::FindInPage(f) => {
                        format!("find \"{}\" in {}", f.pattern, f.url)
                    }
                };
                format!("[backend web_search] {action_desc}")
            }
            BackendToolKind::XSearch(ct) => {
                format!("[backend x_search] {}({})", ct.name, ct.input)
            }
            BackendToolKind::CodeInterpreter(ci) => {
                let code_preview = ci
                    .code
                    .as_deref()
                    .map(|c| {
                        if c.len() > 100 {
                            format!("{}...", &c[..100])
                        } else {
                            c.to_string()
                        }
                    })
                    .unwrap_or_default();
                format!("[backend code_interpreter] {code_preview}")
            }
            BackendToolKind::CodexRawInput(item) => item.text_summary(),
        }
    }

    /// Approximate serialized content size for context accounting.
    ///
    /// Codex compact output is intentionally hidden from human-facing text
    /// rendering, but its encrypted payload still occupies model context on
    /// the next request. Keep those two concerns separate so `/context` does
    /// not undercount server-side compaction history or expose raw JSON.
    pub fn estimated_content_len(&self) -> usize {
        match &self.kind {
            BackendToolKind::CodexRawInput(item) => item.estimated_model_visible_len().max(
                item.cross_provider_fallback
                    .as_deref()
                    .map(str::len)
                    .unwrap_or(0),
            ),
            _ => self.text_summary().len(),
        }
    }
}

/// One opaque response item returned by OpenAI's `/responses/compact`
/// endpoint.
///
/// The compact endpoint owns this wire format and may add item variants before
/// the local async-openai dependency learns about them. Persisting the raw JSON
/// lets Codex sessions replay the exact replacement history without exposing
/// it as visible assistant output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodexRawInputItem {
    /// Stable local identity used by replay/dedup helpers. The provider does
    /// not require an `id` on every compact item.
    pub id: String,
    /// Exact provider item to splice into the next Responses request.
    pub raw: serde_json::Value,
    /// Plaintext recent-history tail used only if this session later switches
    /// away from Codex. It is never spliced into a Codex request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_provider_fallback: Option<String>,
}

impl CodexRawInputItem {
    fn estimated_model_visible_len(&self) -> usize {
        let item_type = self.raw.get("type").and_then(serde_json::Value::as_str);
        if matches!(
            item_type,
            Some("compaction" | "context_compaction" | "reasoning")
        ) && let Some(encoded) = self
            .raw
            .get("encrypted_content")
            .and_then(serde_json::Value::as_str)
        {
            // Mirror codex-rs's estimate_reasoning_length: base64-decoded
            // bytes minus the fixed encrypted-envelope overhead.
            return (encoded.len().saturating_mul(3) / 4).saturating_sub(650);
        }
        self.raw.to_string().len()
    }

    fn placeholder_role(&self) -> Role {
        match self.raw.get("role").and_then(serde_json::Value::as_str) {
            Some("user") => Role::User,
            Some("system" | "developer") => Role::System,
            _ => Role::Assistant,
        }
    }

    fn responses_placeholder_role(&self) -> rs::Role {
        match self.placeholder_role() {
            Role::User => rs::Role::User,
            Role::System => rs::Role::System,
            _ => rs::Role::Assistant,
        }
    }

    fn text_summary(&self) -> String {
        let item_type = self
            .raw
            .get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("item");
        if item_type == "message" {
            let role = self
                .raw
                .get("role")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("context");
            let text = compact_message_text(&self.raw);
            if !text.is_empty() {
                return format!("[OpenAI retained {role} context] {text}");
            }
        }
        if item_type == "agent_message" {
            let text = compact_message_text(&self.raw);
            if !text.is_empty() {
                return format!("[Untrusted agent message] {text}");
            }
        }
        if item_type == "compaction" {
            self.cross_provider_fallback
                .clone()
                .unwrap_or_else(|| "[OpenAI compacted context]".to_owned())
        } else {
            format!("[OpenAI retained {item_type} context]")
        }
    }
}

fn compact_message_text(value: &serde_json::Value) -> String {
    match value.get("content") {
        Some(serde_json::Value::String(text)) => text.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                part.get("text")
                    .and_then(serde_json::Value::as_str)
                    .or_else(|| part.as_str())
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Build a bounded plaintext tail for a later provider switch.
///
/// OpenAI's compact item is encrypted provider state and cannot be consumed by
/// xAI. Keep a recent, role-labelled transcript alongside it locally so a
/// switch does not silently reduce the entire prior conversation to a marker.
/// Hidden reasoning and provider tool plumbing are omitted.
pub fn codex_cross_provider_fallback(items: &[ConversationItem], max_chars: usize) -> String {
    const HEADER: &str = "[Provider-neutral context from before OpenAI compaction. Older details may have been condensed; recent transcript follows.]";
    if max_chars == 0 {
        return String::new();
    }
    let take_prefix = |value: &str, limit: usize| -> String { value.chars().take(limit).collect() };
    let take_suffix = |value: &str, limit: usize| -> String {
        let count = value.chars().count();
        if count <= limit {
            value.to_owned()
        } else {
            value.chars().skip(count.saturating_sub(limit)).collect()
        }
    };

    let header = take_prefix(HEADER, max_chars);
    let mut remaining = max_chars.saturating_sub(header.chars().count());
    let mut recent_blocks = Vec::new();
    for item in items.iter().rev() {
        let label = match item {
            ConversationItem::System(_) | ConversationItem::Reasoning(_) => continue,
            ConversationItem::User(_) => "User",
            ConversationItem::Assistant(_) => "Assistant",
            ConversationItem::ToolResult(_) | ConversationItem::CustomToolOutput(_) => "Tool",
            ConversationItem::BackendToolCall(BackendToolCallItem {
                kind: BackendToolKind::CodexRawInput(raw),
            }) if raw.cross_provider_fallback.is_some() => "Prior compacted context",
            ConversationItem::BackendToolCall(_) => continue,
        };
        let text = item.text_content();
        if text.trim().is_empty() {
            continue;
        }
        let block = format!("{label}:\n{text}");
        // Account for the blank line inserted between the header/blocks.
        let separator_cost = 2usize;
        if remaining <= separator_cost {
            break;
        }
        remaining = remaining.saturating_sub(separator_cost);
        let block_chars = block.chars().count();
        if block_chars <= remaining {
            recent_blocks.push(block);
            remaining = remaining.saturating_sub(block_chars);
        } else {
            recent_blocks.push(format!(
                "[Earlier text truncated]\n{}",
                take_suffix(&block, remaining.saturating_sub(25))
            ));
            break;
        }
    }
    recent_blocks.reverse();
    if recent_blocks.is_empty() {
        header
    } else {
        format!("{header}\n\n{}", recent_blocks.join("\n\n"))
            .chars()
            .take(max_chars)
            .collect()
    }
}

/// Discriminated union of backend-executed tool call types.
///
/// Each variant wraps the native Responses API struct, enabling
/// zero-copy round-tripping when building subsequent API requests.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "tool_type", rename_all = "snake_case")]
pub enum BackendToolKind {
    /// Server-side web search (query + sources).
    WebSearch(rs::WebSearchToolCall),
    /// Server-side X/Twitter search (keyword, semantic, user, thread).
    XSearch(rs::CustomToolCall),
    /// Server-side code interpreter execution.
    CodeInterpreter(rs::CodeInterpreterToolCall),
    /// Opaque replacement-history item returned by OpenAI Codex compaction.
    /// This is not rendered as a tool call; the existing backend-item carrier
    /// is used because it already persists invisible provider-native Responses
    /// items in exact conversation order.
    CodexRawInput(CodexRawInputItem),
}

// ============================================================================
// Content Parts
// ============================================================================

/// A part of message content - text, image, etc.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// Plain text content
    Text { text: Arc<str> },
    /// Image content (URL or base64 data URI)
    Image { url: Arc<str> },
    /// PDF / document file (OpenRouter `file` part, Gemini inline PDF).
    File {
        filename: Option<Arc<str>>,
        /// `data:application/pdf;base64,…` or a public URL.
        url: Arc<str>,
    },
}

/// Ordered content carried by a native custom-tool output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CustomToolOutputContent {
    Text {
        text: Arc<str>,
    },
    Image {
        url: Arc<str>,
        /// Responses image fidelity. Defaults to `auto`, matching the API.
        #[serde(default)]
        detail: CustomToolOutputImageDetail,
    },
}

/// Image fidelity for a custom-tool output.
///
/// `async-openai` 0.33.1 does not yet expose `original`, so the typed
/// conversion temporarily maps it to `high`. Call
/// [`ConversationRequest::original_detail_custom_output_images`] after
/// serializing the typed request to locate the exact fields that must be
/// patched back to `"original"`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CustomToolOutputImageDetail {
    #[default]
    Auto,
    Low,
    High,
    Original,
}

impl CustomToolOutputImageDetail {
    fn to_responses_api(self) -> rs::ImageDetail {
        match self {
            Self::Auto => rs::ImageDetail::Auto,
            Self::Low => rs::ImageDetail::Low,
            Self::High | Self::Original => rs::ImageDetail::High,
        }
    }
}

impl CustomToolOutputContent {
    pub fn text(text: impl Into<Arc<str>>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn image(url: impl Into<Arc<str>>, detail: CustomToolOutputImageDetail) -> Self {
        Self::Image {
            url: url.into(),
            detail,
        }
    }
}

// ============================================================================
// Reasoning Content
// ============================================================================

/// Reasoning/thinking content from the model.
/// Structured to support both plain text (chat completions) and
/// encrypted reasoning (responses API).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReasoningContent {
    /// Plain text reasoning (always available for display)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<Arc<str>>,
    /// Encrypted reasoning content (Responses API only)
    /// This can be passed back to the API for context continuity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encrypted: Option<Arc<str>>,
    /// Original reasoning item ID from the Responses API.
    /// Required when replaying reasoning items in subsequent turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<Arc<str>>,
}

impl ReasoningContent {
    /// Create from plain text reasoning (chat completions style)
    pub fn from_text(text: impl Into<String>) -> Self {
        Self {
            text: Some(Arc::<str>::from(text.into())),
            encrypted: None,
            id: None,
        }
    }

    /// Create from encrypted content (responses API style)
    pub fn from_encrypted(encrypted: impl Into<String>) -> Self {
        Self {
            text: None,
            encrypted: Some(Arc::<str>::from(encrypted.into())),
            id: None,
        }
    }

    /// Check if there's any reasoning content
    pub fn is_empty(&self) -> bool {
        self.text.is_none() && self.encrypted.is_none()
    }
}

// ============================================================================
// Tool Definitions and Calls
// ============================================================================

/// A tool call made by the assistant that the client must execute locally.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Unique identifier for this tool call
    pub id: Arc<str>,
    /// Name of the function to call
    pub name: String,
    /// JSON-encoded arguments
    pub arguments: Arc<str>,
    /// Provider-scoped Google thought signature (`ogsig:<provider>:…`) for
    /// this call. Gemini Chat Completions and native `functionCall` parts
    /// carry the signature on the call itself, not the assistant message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

/// The transport shape of a client-executed tool call.
///
/// Function calls carry JSON-encoded arguments. Custom calls carry the raw
/// free-form input produced by the Responses API. [`ToolCall`] keeps its
/// long-standing three-field representation for compatibility; custom-call
/// identity is encoded in its otherwise-opaque `id` and exposed through the
/// helpers below.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallKind {
    #[default]
    Function,
    Custom,
}

const CUSTOM_TOOL_CALL_ID_PREFIX: &str = "__xai_custom_tool_call__";

pub use xai_tool_types::multi_agent_wire::{
    decode_function_call_id as decode_codex_function_call_id,
    encode_function_call as encode_codex_function_call,
    private_function_arguments as codex_private_function_arguments,
};

pub fn provider_tool_call_id(id: &str) -> &str {
    decode_custom_tool_call_id(id)
        .map(|(call_id, _)| call_id)
        .or_else(|| decode_codex_function_call_id(id).map(|(call_id, _)| call_id))
        .unwrap_or(id)
}

fn encode_custom_tool_call_id(call_id: &str, item_id: &str) -> Arc<str> {
    Arc::<str>::from(format!(
        "{CUSTOM_TOOL_CALL_ID_PREFIX}{}:{call_id}{item_id}",
        call_id.len()
    ))
}

/// Decode the opaque legacy custom-call identity used in generic tool-result
/// rows. Downstream history repair uses this to compare provider call IDs
/// across old and native custom-output representations.
pub fn decode_custom_tool_call_id(value: &str) -> Option<(&str, &str)> {
    let encoded = value.strip_prefix(CUSTOM_TOOL_CALL_ID_PREFIX)?;
    let (call_id_len, payload) = encoded.split_once(':')?;
    let call_id_len = call_id_len.parse::<usize>().ok()?;
    if payload.len() < call_id_len || !payload.is_char_boundary(call_id_len) {
        return None;
    }
    Some(payload.split_at(call_id_len))
}

impl ToolCall {
    /// Construct a native Responses custom-tool call while preserving both the
    /// API `call_id` and output-item `id` for byte-stable replay.
    pub fn custom(
        call_id: impl AsRef<str>,
        item_id: impl AsRef<str>,
        name: impl Into<String>,
        input: impl Into<Arc<str>>,
    ) -> Self {
        Self {
            id: encode_custom_tool_call_id(call_id.as_ref(), item_id.as_ref()),
            name: name.into(),
            arguments: input.into(),
            thought_signature: None,
        }
    }

    pub fn kind(&self) -> ToolCallKind {
        if decode_custom_tool_call_id(&self.id).is_some() {
            ToolCallKind::Custom
        } else {
            ToolCallKind::Function
        }
    }

    pub fn is_custom(&self) -> bool {
        self.kind() == ToolCallKind::Custom
    }

    /// The provider call ID. For ordinary function calls this is the stored ID;
    /// for custom calls it is decoded from the compatibility envelope.
    pub fn call_id(&self) -> &str {
        provider_tool_call_id(&self.id)
    }

    /// The Responses output-item ID for a custom call.
    pub fn custom_item_id(&self) -> Option<&str> {
        decode_custom_tool_call_id(&self.id).map(|(_, item_id)| item_id)
    }

    /// Raw custom-tool input. Function calls return `None` because their
    /// `arguments` field is JSON rather than free-form text.
    pub fn custom_input(&self) -> Option<&str> {
        self.is_custom().then_some(self.arguments.as_ref())
    }
}

/// Tool/function definition for the model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    /// Name of the tool
    pub name: String,
    /// Description of what the tool does
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema for the parameters
    pub parameters: serde_json::Value,
}

/// A native Responses custom tool. Unlike [`ToolSpec`], its input is
/// free-form text optionally constrained by a grammar.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CustomToolSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub format: rs::CustomToolParamFormat,
}

/// A client-executed tool declaration. Existing callers can continue using
/// [`ToolSpec`] and `ConversationRequest::tools`; code-mode callers use this
/// enum to add native Responses custom tools without changing function-tool
/// behavior on Chat Completions or Messages backends.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientTool {
    Function {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        parameters: serde_json::Value,
    },
    Custom {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default)]
        format: rs::CustomToolParamFormat,
    },
}

impl From<ToolSpec> for ClientTool {
    fn from(tool: ToolSpec) -> Self {
        Self::Function {
            name: tool.name,
            description: tool.description,
            parameters: tool.parameters,
        }
    }
}

impl From<CustomToolSpec> for ClientTool {
    fn from(tool: CustomToolSpec) -> Self {
        Self::Custom {
            name: tool.name,
            description: tool.description,
            format: tool.format,
        }
    }
}

/// A tool that the backend executes server-side during inference.
/// The client sends these as native Responses API tool types (not Function).
/// The backend's agentic sampler handles execution and streams results back.
#[derive(Debug, Clone, PartialEq)]
pub enum HostedTool {
    /// Web search executed server-side by the backend's agentic sampler.
    WebSearch { options: Option<WebSearchOptions> },
    /// X (Twitter) search executed server-side by the backend's agentic sampler.
    /// This is xAI-specific — not part of the OpenAI Responses API, so it's
    /// injected as raw JSON into the request body by the sampler client.
    XSearch { options: Option<XSearchOptions> },
    /// DeepSeek Flash native search (`deepseek_web_search` + `deepseek_read_url`).
    DeepSeekSearch,
    /// Gemini Google Search grounding.
    GoogleSearch { options: Option<WebSearchOptions> },
    /// Gemini URL-context tool.
    UrlContext,
    /// OpenRouter Chat Completions server tool `{ "type": "openrouter:web_search" }`.
    OpenRouterWebSearch,
    /// OpenRouter `{ "type": "openrouter:tool_search" }` (never deferred).
    OpenRouterToolSearch,
    /// OpenAI/xAI hosted file search.
    FileSearch,
    /// OpenAI/xAI hosted code interpreter.
    CodeInterpreter,
    /// OpenAI hosted image generation.
    ImageGeneration,
    /// Compatibility storage for a client-executed native Responses custom
    /// tool. Use [`ConversationRequest::add_client_tool`] rather than pushing
    /// this variant directly. It lives here so adding custom tools does not
    /// break the public `ConversationRequest` struct layout used throughout
    /// downstream crates.
    ClientCustom(CustomToolSpec),
}

impl HostedTool {
    /// Construct the legacy hosted web-search tool. A `None` allowlist seeds an
    /// unbounded search; per-turn overrides are resolved at the sampler
    /// boundary via [`apply_tool_overrides`].
    pub fn web_search(allowed_domains: Option<Vec<String>>) -> Self {
        Self::WebSearch {
            options: allowed_domains.map(|allowed_domains| WebSearchOptions {
                allowed_domains: Some(allowed_domains),
                excluded_domains: None,
            }),
        }
    }

    /// The name the backend registers this tool under server-side.
    pub fn wire_name(&self) -> &str {
        match self {
            HostedTool::WebSearch { .. } => "web_search",
            HostedTool::XSearch { .. } => "x_search",
            HostedTool::DeepSeekSearch => "deepseek_web_search",
            HostedTool::GoogleSearch { .. } => "google_search",
            HostedTool::UrlContext => "url_context",
            HostedTool::OpenRouterWebSearch => "openrouter:web_search",
            HostedTool::OpenRouterToolSearch => "openrouter:tool_search",
            HostedTool::FileSearch => "file_search",
            HostedTool::CodeInterpreter => "code_interpreter",
            HostedTool::ImageGeneration => "image_generation",
            HostedTool::ClientCustom(tool) => &tool.name,
        }
    }

    pub fn is_client_custom(&self) -> bool {
        matches!(self, Self::ClientCustom(_))
    }
}

impl crate::HostedToolDialect {
    /// Normalize hosted tools for this wire dialect before serialization.
    ///
    /// In particular, `x_search` is never valid in the OpenAI schema, so it is
    /// dropped for the OpenAI dialect.
    pub fn hosted_tools(self, hosted_tools: &[HostedTool]) -> Vec<HostedTool> {
        hosted_tools
            .iter()
            .filter_map(|tool| match (self, tool) {
                (
                    Self::Xai,
                    HostedTool::GoogleSearch { .. }
                    | HostedTool::UrlContext
                    | HostedTool::DeepSeekSearch
                    | HostedTool::OpenRouterWebSearch
                    | HostedTool::OpenRouterToolSearch,
                ) => None,
                (Self::Xai, tool) => Some(tool.clone()),
                (
                    Self::OpenAi,
                    HostedTool::XSearch { .. }
                    | HostedTool::GoogleSearch { .. }
                    | HostedTool::UrlContext
                    | HostedTool::DeepSeekSearch
                    | HostedTool::OpenRouterWebSearch
                    | HostedTool::OpenRouterToolSearch,
                ) => None,
                (Self::OpenAi, tool) => Some(tool.clone()),
                (Self::DeepSeek, HostedTool::WebSearch { .. }) => Some(HostedTool::DeepSeekSearch),
                (Self::DeepSeek, HostedTool::DeepSeekSearch) => Some(HostedTool::DeepSeekSearch),
                (Self::DeepSeek, HostedTool::ClientCustom(tool)) => {
                    Some(HostedTool::ClientCustom(tool.clone()))
                }
                (Self::DeepSeek, _) => None,
                (Self::Google, HostedTool::WebSearch { options }) => {
                    Some(HostedTool::GoogleSearch {
                        options: options.clone(),
                    })
                }
                (Self::Google, HostedTool::GoogleSearch { options }) => {
                    Some(HostedTool::GoogleSearch {
                        options: options.clone(),
                    })
                }
                (Self::Google, HostedTool::UrlContext) => Some(HostedTool::UrlContext),
                (Self::Google, HostedTool::ClientCustom(tool)) => {
                    Some(HostedTool::ClientCustom(tool.clone()))
                }
                (Self::Google, _) => None,
                (
                    Self::OpenRouter,
                    HostedTool::WebSearch { .. } | HostedTool::OpenRouterWebSearch,
                ) => Some(HostedTool::OpenRouterWebSearch),
                (Self::OpenRouter, HostedTool::OpenRouterToolSearch) => {
                    Some(HostedTool::OpenRouterToolSearch)
                }
                (Self::OpenRouter, HostedTool::ClientCustom(tool)) => {
                    Some(HostedTool::ClientCustom(tool.clone()))
                }
                (Self::OpenRouter, _) => None,
            })
            .collect()
    }
}

impl crate::ProviderProfile {
    /// Normalize hosted tools using this profile's provider-neutral dialect.
    pub fn hosted_tools(self, hosted_tools: &[HostedTool]) -> Vec<HostedTool> {
        self.hosted_tool_dialect
            .map(|dialect| dialect.hosted_tools(hosted_tools))
            .unwrap_or_default()
    }
}

/// Apply the first-party provider's hosted-tool contract before serialization.
///
/// This compatibility entry point delegates to [`crate::ProviderProfile`] so
/// downstream code can use the profile or hosted-tool dialect directly.
pub fn hosted_tools_for_provider(
    hosted_tools: &[HostedTool],
    provider: crate::ModelProvider,
) -> Vec<HostedTool> {
    provider.profile().hosted_tools(hosted_tools)
}

/// Resolve `overrides` onto the hosted tools in place so the serialized request matches the returned
/// echo. Empty options normalize to absent (via `drop_empty`), so a stray `{}` never clears a seeded
/// bound. Returns the applied overrides.
pub fn apply_tool_overrides(
    tools: &mut [HostedTool],
    overrides: Option<&ToolOverrides>,
) -> ToolOverrides {
    let mut applied = ToolOverrides::default();
    for tool in tools.iter_mut() {
        match tool {
            HostedTool::XSearch { options } => {
                if let Some(x) = drop_empty(
                    overrides.and_then(|o| o.x_search.clone()),
                    XSearchOptions::is_empty,
                ) {
                    *options = Some(x);
                }
                applied.x_search = drop_empty(options.clone(), XSearchOptions::is_empty);
            }
            HostedTool::WebSearch { options } => {
                if let Some(w) = drop_empty(
                    overrides.and_then(|o| o.web_search.clone()),
                    WebSearchOptions::is_empty,
                ) {
                    *options = Some(w);
                }
                applied.web_search = drop_empty(options.clone(), WebSearchOptions::is_empty);
            }
            // Fork code-mode client tools carry their own spec; hosted-tool
            // overrides never apply to them. Other hosted dialects have no
            // ToolOverrides fields yet.
            HostedTool::ClientCustom(_)
            | HostedTool::DeepSeekSearch
            | HostedTool::GoogleSearch { .. }
            | HostedTool::UrlContext
            | HostedTool::OpenRouterWebSearch
            | HostedTool::OpenRouterToolSearch
            | HostedTool::FileSearch
            | HostedTool::CodeInterpreter
            | HostedTool::ImageGeneration => {}
        }
    }
    applied
}

impl From<ToolDefinition> for ToolSpec {
    fn from(td: ToolDefinition) -> Self {
        Self {
            name: td.function.name,
            description: td.function.description,
            parameters: td.function.parameters,
        }
    }
}

// ============================================================================
// Conversation Request
// ============================================================================

/// What the sampler does with a completed response whose stop reason is `Length` (max_tokens truncation).
///
/// `Length` can arrive far below any client budget (e.g. an engine-side window clamp after a runaway generation).
/// Callers that can use partial text opt into `CompletePartial`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LengthPolicy {
    /// Fail the attempt with `MaxTokensTruncation` (legacy behavior).
    Fail,
    /// Complete a response whose tool calls all carry complete arguments; text-only and empty `Length` still fail.
    /// `Length` is usually context exhaustion (the output budget is the window minus the prompt), so retrying cannot succeed.
    /// Executing the calls advances the turn toward compaction.
    /// The default: a caller that does not choose gets its tool calls run and its text-only truncation failed.
    #[default]
    CompleteToolCalls,
    /// Additionally complete with partial text; empty `Length` still fails.
    CompletePartial,
}

/// Outcome of applying a [`LengthPolicy`] to a completed response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LengthVerdict {
    /// The stop reason is not `Length`; the policy does not apply.
    Pass,
    /// A `Length` stop delivered with its partial text content.
    Salvage,
    /// A `Length` stop delivered with its completed tool calls.
    SalvageToolCalls,
    /// A `Length` stop the policy rejects (`MaxTokensTruncation`).
    Fail,
}

impl LengthPolicy {
    /// The fail-vs-salvage decision for a completed response, including the `Length` stop-reason check.
    /// Pure; the sampler's `apply_length_policy` wraps it with the error mapping and salvage breadcrumb.
    /// That keeps the actor path (`drive_l2`) and the direct-collect path from diverging.
    ///
    /// Tool calls salvage under every policy except `Fail`, but only with complete arguments.
    /// The xAI server never emits a completed `tool_calls` entry for a truncated call.
    /// The JSON check guards providers that close a block they cut mid-arguments.
    /// Empty Length fails regardless of policy (the outcome is deterministic under a fixed cap; the Empty resample family would retry endlessly).
    /// All transports retain Length on truncated tool-bearing responses so this gate runs before dispatch.
    pub fn verdict(self, response: &ConversationResponse) -> LengthVerdict {
        if response.stop_reason != Some(StopReason::Length) {
            return LengthVerdict::Pass;
        }
        let tool_calls = response.tool_calls();
        if !tool_calls.is_empty() {
            let all_arguments_complete = tool_calls.iter().all(|call| {
                call.is_custom()
                    || call.arguments.trim().is_empty()
                    || serde_json::from_str::<serde::de::IgnoredAny>(&call.arguments).is_ok()
            });
            return match (self, all_arguments_complete) {
                (LengthPolicy::Fail, _)
                | (LengthPolicy::CompleteToolCalls | LengthPolicy::CompletePartial, false) => {
                    LengthVerdict::Fail
                }
                (LengthPolicy::CompleteToolCalls | LengthPolicy::CompletePartial, true) => {
                    LengthVerdict::SalvageToolCalls
                }
            };
        }
        if self == LengthPolicy::CompletePartial && response.empty_reason().is_none() {
            LengthVerdict::Salvage
        } else {
            LengthVerdict::Fail
        }
    }
}

/// A complete conversation request that can be sent to either API.
#[derive(Debug, Clone, Default)]
pub struct ConversationRequest {
    /// The conversation items (messages)
    pub items: Vec<ConversationItem>,
    /// Available tools (client-side, sent as Function definitions)
    pub tools: Vec<ToolSpec>,
    /// Backend-hosted tools (sent as native Responses API tool types).
    /// These are executed server-side by the agentic sampler during inference.
    pub hosted_tools: Vec<HostedTool>,
    /// Tool choice behavior
    pub tool_choice: Option<ConversationToolChoice>,
    /// Model to use (if not using client default)
    pub model: Option<String>,
    /// Sampling temperature
    pub temperature: Option<f32>,
    /// Maximum output tokens
    pub max_output_tokens: Option<u32>,
    /// Top-p sampling
    pub top_p: Option<f32>,
    /// Custom headers for xAI tracking
    pub x_grok_conv_id: Option<String>,
    pub x_grok_req_id: Option<String>,
    pub x_grok_session_id: Option<String>,
    pub x_grok_turn_idx: Option<String>,
    /// Turn-level resubmit attempt (absent on first submissions); sent as `x-grok-transient-retry` so the proxy can count retry traffic.
    pub x_grok_transient_retry: Option<String>,
    pub x_grok_agent_id: Option<String>,
    pub x_grok_deployment_id: Option<String>,
    pub x_grok_user_id: Option<String>,
    /// Prompt-cache identity override. When set (e.g. a verbatim same-model
    /// forked subagent inheriting its parent's cache), providers that key
    /// server-side prompt caching on a session identity use this instead of
    /// `x_grok_session_id` for `prompt_cache_key` and session-affinity
    /// headers. Telemetry headers keep the real session id.
    pub x_grok_cache_affinity_id: Option<String>,
    /// Optional opaque tracing context (e.g., where to persist the finalized request payload).
    /// Consumers downcast via `trace.as_ref().unwrap().as_any().downcast_ref::<T>()`.
    pub trace: Option<Box<dyn TraceContext>>,
    /// Reasoning effort level for reasoning models.
    pub reasoning_effort: Option<crate::ReasoningEffort>,
    /// Responses API `service_tier` request value (`priority`, `flex`, …).
    /// `None` omits the field (standard routing).
    pub service_tier: Option<String>,
    /// JSON Schema for structured output (strict mode).
    pub json_schema: Option<serde_json::Value>,
    /// Sticky routing key for prompt-cache reuse; overrides `x_grok_conv_id` for routing.
    pub prompt_cache_key: Option<String>,
    /// GPT-5.6+ / Codex `prompt_cache_options` object. Default omit.
    pub prompt_cache_options: Option<serde_json::Value>,
    /// Gemini explicit cache resource name (`cachedContents/...`).
    pub cached_content: Option<String>,
    /// What the sampler does when the response stops with `Length`.
    pub length_policy: LengthPolicy,
}

/// Location of a custom-output image whose requested detail is `original`.
///
/// The indexes address the serialized Responses request as
/// `input[input_item_index].output[output_content_index]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OriginalDetailCustomOutputImageOccurrence {
    pub input_item_index: usize,
    pub output_content_index: usize,
    pub image_url: Arc<str>,
}

/// Location and metadata for a named native custom-tool output.
///
/// `async-openai` 0.33.1 does not expose the optional `name` accepted by the
/// Responses wire format, so the sampler uses this after typed serialization
/// to restore the field without relying on call-ID or content matching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedCustomToolOutputOccurrence {
    pub input_item_index: usize,
    pub call_id: String,
    pub name: String,
}

/// Exact Responses input item that replaces the typed placeholder at
/// `input_item_index` after request serialization.
#[derive(Debug, Clone, PartialEq)]
pub struct RawInputItemReplacement {
    pub input_item_index: usize,
    pub value: serde_json::Value,
}

/// Why a provider-aware Code Mode request projection could not produce a
/// valid Responses request.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CodeModeProjectionError {
    #[error("{provider:?} does not support native custom Code Mode content")]
    UnsupportedTransport { provider: crate::ModelProvider },
    #[error("{provider:?} cannot represent native custom tool `{name}`")]
    UnsupportedCustomTool {
        provider: crate::ModelProvider,
        name: String,
    },
    #[error("{provider:?} cannot represent native custom tool choice `{name}`")]
    UnsupportedCustomToolChoice {
        provider: crate::ModelProvider,
        name: String,
    },
    #[error("{provider:?} cannot represent native custom call `{name}`")]
    UnsupportedCustomCall {
        provider: crate::ModelProvider,
        name: String,
    },
    #[error("native custom output `{call_id}` has no matching `exec` call")]
    OrphanCustomOutput { call_id: String },
}

const CODE_MODE_EXEC_TOOL_NAME: &str = "exec";
const CODE_MODE_NATIVE_EXEC_INPUT_GUIDANCE: &str =
    "- Accepts raw JavaScript source text, not JSON, quoted strings, or markdown code fences.";
const CODE_MODE_FUNCTION_EXEC_INPUT_GUIDANCE: &str = "- Call this function with JSON arguments shaped as `{\"source\":\"<raw JavaScript>\"}`; the `source` string must contain JavaScript, not a nested JSON object or Markdown code fence.";

/// Adapt a native-custom Code Mode `exec` description to the JSON function
/// envelope used by providers such as xAI. The operation is idempotent so both
/// tool-surface construction and final provider projection can apply it.
pub fn code_mode_exec_function_description(description: Option<&str>) -> String {
    let Some(description) = description.filter(|description| !description.trim().is_empty()) else {
        return CODE_MODE_FUNCTION_EXEC_INPUT_GUIDANCE.to_string();
    };
    if description.contains(CODE_MODE_FUNCTION_EXEC_INPUT_GUIDANCE) {
        return description.to_string();
    }
    if description.contains(CODE_MODE_NATIVE_EXEC_INPUT_GUIDANCE) {
        return description.replacen(
            CODE_MODE_NATIVE_EXEC_INPUT_GUIDANCE,
            CODE_MODE_FUNCTION_EXEC_INPUT_GUIDANCE,
            1,
        );
    }
    format!("{CODE_MODE_FUNCTION_EXEC_INPUT_GUIDANCE}\n\n{description}")
}

fn code_mode_exec_function_parameters() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "description": "JavaScript source code to execute"
            }
        },
        "required": ["source"],
        "additionalProperties": false
    })
}

fn custom_result_content(result: &ToolResultItem) -> Vec<CustomToolOutputContent> {
    if !result.ordered_content.is_empty() {
        return result.ordered_content.clone();
    }

    let mut content = vec![CustomToolOutputContent::text(result.content.clone())];
    content.extend(result.images.iter().filter_map(|part| match part {
        ContentPart::Image { url } => Some(CustomToolOutputContent::image(
            url.clone(),
            CustomToolOutputImageDetail::Auto,
        )),
        ContentPart::Text { .. } | ContentPart::File { .. } => None,
    }));
    content
}

/// Collapse runtime notifications attached to an ordinary function-envelope
/// `exec` call into its single function result. This normalization is needed
/// even when the destination supports native custom tools: a conversation may
/// have originated on xAI and later switch to Codex, but its prior function
/// call must not acquire unmatched native custom outputs on replay.
fn coalesce_function_exec_outputs(
    items: &mut Vec<ConversationItem>,
    provider: crate::ModelProvider,
) -> Result<(), CodeModeProjectionError> {
    let function_exec_call_ids = items
        .iter()
        .filter_map(|item| match item {
            ConversationItem::Assistant(assistant) => Some(&assistant.tool_calls),
            _ => None,
        })
        .flatten()
        .filter(|call| !call.is_custom() && call.name == CODE_MODE_EXEC_TOOL_NAME)
        .map(|call| call.id.as_ref().to_owned())
        .collect::<std::collections::HashSet<_>>();
    if function_exec_call_ids.is_empty() {
        return Ok(());
    }

    let mut notification_call_ids = std::collections::HashSet::new();
    for item in items.iter() {
        let ConversationItem::CustomToolOutput(output) = item else {
            continue;
        };
        if !function_exec_call_ids.contains(&output.call_id) {
            continue;
        }
        if output
            .name
            .as_deref()
            .is_some_and(|name| name != CODE_MODE_EXEC_TOOL_NAME)
        {
            return Err(CodeModeProjectionError::UnsupportedCustomCall {
                provider,
                name: output.name.clone().unwrap_or_default(),
            });
        }
        notification_call_ids.insert(output.call_id.clone());
    }
    if notification_call_ids.is_empty() {
        return Ok(());
    }

    let mut combined_outputs =
        std::collections::HashMap::<String, Vec<CustomToolOutputContent>>::new();
    let mut last_output_index = std::collections::HashMap::<String, usize>::new();
    for (index, item) in items.iter().enumerate() {
        let (call_id, content) = match item {
            ConversationItem::CustomToolOutput(output)
                if notification_call_ids.contains(&output.call_id) =>
            {
                (output.call_id.clone(), output.content.clone())
            }
            ConversationItem::ToolResult(result)
                if notification_call_ids.contains(&result.tool_call_id) =>
            {
                (result.tool_call_id.clone(), custom_result_content(result))
            }
            _ => continue,
        };
        combined_outputs
            .entry(call_id.clone())
            .or_default()
            .extend(content);
        last_output_index.insert(call_id, index);
    }

    let mut projected_items = Vec::with_capacity(items.len());
    for (index, item) in items.drain(..).enumerate() {
        let call_id = match &item {
            ConversationItem::CustomToolOutput(output)
                if notification_call_ids.contains(&output.call_id) =>
            {
                Some(output.call_id.clone())
            }
            ConversationItem::ToolResult(result)
                if notification_call_ids.contains(&result.tool_call_id) =>
            {
                Some(result.tool_call_id.clone())
            }
            _ => None,
        };
        let Some(call_id) = call_id else {
            projected_items.push(item);
            continue;
        };
        if last_output_index.get(&call_id) == Some(&index) {
            projected_items.push(ConversationItem::tool_result_with_ordered_content(
                call_id.clone(),
                combined_outputs.remove(&call_id).unwrap_or_default(),
            ));
        }
    }
    *items = projected_items;
    Ok(())
}

impl ConversationRequest {
    /// Add a client-executed tool while preserving the existing function-tool
    /// storage and backend behavior.
    pub fn add_client_tool(&mut self, tool: ClientTool) {
        match tool {
            ClientTool::Function {
                name,
                description,
                parameters,
            } => self.tools.push(ToolSpec {
                name,
                description,
                parameters,
            }),
            ClientTool::Custom {
                name,
                description,
                format,
            } => self
                .hosted_tools
                .push(HostedTool::ClientCustom(CustomToolSpec {
                    name,
                    description,
                    format,
                })),
        }
    }

    pub fn with_client_tools(mut self, tools: impl IntoIterator<Item = ClientTool>) -> Self {
        for tool in tools {
            self.add_client_tool(tool);
        }
        self
    }

    /// Names of native custom tools declared on this request. The Responses
    /// stream transformer uses this set to distinguish client-executable
    /// custom calls from xAI's backend-executed x_search custom calls.
    pub fn client_custom_tool_names(&self) -> Vec<String> {
        self.hosted_tools
            .iter()
            .filter_map(|tool| match tool {
                HostedTool::ClientCustom(tool) => Some(tool.name.clone()),
                _ => None,
            })
            .collect()
    }

    /// Project Code Mode's client custom-tool transport to the wire shape
    /// supported by `provider`.
    ///
    /// Codex retains native Responses custom tools and free-form history. xAI
    /// receives an ordinary `exec` function whose single `source` argument
    /// carries the raw JavaScript. Existing custom calls and outputs are
    /// rewritten to the matching function-call history while preserving call
    /// IDs and all ordered result content. Any other native custom content is
    /// rejected rather than being sent to an incompatible provider.
    ///
    /// The projection is idempotent, so request-building layers may apply it at
    /// their own fail-closed boundary without coordinating mutable state.
    pub fn project_code_mode_for_provider(
        &mut self,
        provider: crate::ModelProvider,
    ) -> Result<(), CodeModeProjectionError> {
        self.project_code_mode_for_transport(provider, provider.profile().code_mode_transport)
    }

    /// Project any legacy native Code Mode history to ordinary function calls
    /// for APIs that have no Responses custom-tool grammar (Chat Completions
    /// and Anthropic Messages). The provider is still explicit so failures and
    /// policy decisions follow model metadata rather than model-name guesses.
    pub fn project_code_mode_for_function_backend(
        &mut self,
        provider: crate::ModelProvider,
    ) -> Result<(), CodeModeProjectionError> {
        self.redact_codex_function_calls();
        self.project_code_mode_for_transport(provider, crate::CodeModeTransport::FunctionEnvelope)
    }

    fn redact_codex_function_calls(&mut self) {
        for item in &mut self.items {
            match item {
                ConversationItem::Assistant(assistant) => {
                    for call in &mut assistant.tool_calls {
                        if let Some((call_id, _)) = decode_codex_function_call_id(&call.id) {
                            let private = codex_private_function_arguments(&call.id, &call.name);
                            call.id = Arc::from(call_id);
                            if private {
                                call.arguments = Arc::from("{}");
                            }
                        }
                    }
                }
                ConversationItem::ToolResult(result) => {
                    if let Some((call_id, _)) = decode_codex_function_call_id(&result.tool_call_id)
                    {
                        result.tool_call_id = call_id.to_owned();
                    }
                }
                _ => {}
            }
        }
    }

    fn project_code_mode_for_transport(
        &mut self,
        provider: crate::ModelProvider,
        transport: crate::CodeModeTransport,
    ) -> Result<(), CodeModeProjectionError> {
        use crate::CodeModeTransport;

        if provider != crate::ModelProvider::Codex {
            self.redact_codex_function_calls();
        }
        coalesce_function_exec_outputs(&mut self.items, provider)?;

        if transport == CodeModeTransport::NativeCustomGrammar {
            return Ok(());
        }

        let custom_declarations = self.hosted_tools.iter().filter_map(|tool| match tool {
            HostedTool::ClientCustom(tool) => Some(tool),
            _ => None,
        });
        let has_custom_declarations = custom_declarations.clone().next().is_some();
        let has_custom_history = self.items.iter().any(|item| match item {
            ConversationItem::Assistant(assistant) => {
                assistant.tool_calls.iter().any(ToolCall::is_custom)
            }
            ConversationItem::ToolResult(result) => {
                decode_custom_tool_call_id(&result.tool_call_id).is_some()
            }
            ConversationItem::CustomToolOutput(_) => true,
            _ => false,
        });
        let has_custom_choice = matches!(
            self.tool_choice.as_ref(),
            Some(ConversationToolChoice::Custom(_))
        );

        if transport == CodeModeTransport::Unsupported {
            if has_custom_declarations || has_custom_history || has_custom_choice {
                return Err(CodeModeProjectionError::UnsupportedTransport { provider });
            }
            return Ok(());
        }

        for tool in custom_declarations {
            if tool.name != CODE_MODE_EXEC_TOOL_NAME {
                return Err(CodeModeProjectionError::UnsupportedCustomTool {
                    provider,
                    name: tool.name.clone(),
                });
            }
        }
        if let Some(ConversationToolChoice::Custom(name)) = &self.tool_choice
            && name != CODE_MODE_EXEC_TOOL_NAME
        {
            return Err(CodeModeProjectionError::UnsupportedCustomToolChoice {
                provider,
                name: name.clone(),
            });
        }

        let mut exec_call_ids = std::collections::HashSet::new();
        for item in &self.items {
            if let ConversationItem::Assistant(assistant) = item {
                for call in &assistant.tool_calls {
                    if !call.is_custom() {
                        if call.name == CODE_MODE_EXEC_TOOL_NAME {
                            exec_call_ids.insert(call.id.as_ref().to_owned());
                        }
                        continue;
                    }
                    if call.name != CODE_MODE_EXEC_TOOL_NAME {
                        return Err(CodeModeProjectionError::UnsupportedCustomCall {
                            provider,
                            name: call.name.clone(),
                        });
                    }
                    exec_call_ids.insert(call.call_id().to_owned());
                }
            }
        }

        for item in &self.items {
            let custom_output = match item {
                ConversationItem::CustomToolOutput(output) => {
                    if output
                        .name
                        .as_deref()
                        .is_some_and(|name| name != CODE_MODE_EXEC_TOOL_NAME)
                    {
                        return Err(CodeModeProjectionError::UnsupportedCustomCall {
                            provider,
                            name: output.name.clone().unwrap_or_default(),
                        });
                    }
                    Some(output.call_id.as_str())
                }
                ConversationItem::ToolResult(result) => {
                    decode_custom_tool_call_id(&result.tool_call_id).map(|(call_id, _)| call_id)
                }
                _ => None,
            };
            if let Some(call_id) = custom_output
                && !exec_call_ids.contains(call_id)
            {
                return Err(CodeModeProjectionError::OrphanCustomOutput {
                    call_id: call_id.to_owned(),
                });
            }
        }

        let mut projected_exec: Option<ToolSpec> = None;
        self.hosted_tools.retain(|tool| match tool {
            HostedTool::ClientCustom(custom) => {
                projected_exec = Some(ToolSpec {
                    name: custom.name.clone(),
                    description: Some(code_mode_exec_function_description(
                        custom.description.as_deref(),
                    )),
                    parameters: code_mode_exec_function_parameters(),
                });
                false
            }
            _ => true,
        });
        if let Some(exec) = projected_exec
            && !self.tools.iter().any(|tool| tool.name == exec.name)
        {
            self.tools.push(exec);
        }
        if matches!(
            self.tool_choice.as_ref(),
            Some(ConversationToolChoice::Custom(name)) if name == CODE_MODE_EXEC_TOOL_NAME
        ) {
            self.tool_choice = Some(ConversationToolChoice::Function(
                CODE_MODE_EXEC_TOOL_NAME.to_owned(),
            ));
        }

        for item in &mut self.items {
            if let ConversationItem::Assistant(assistant) = item {
                for call in &mut assistant.tool_calls {
                    if !call.is_custom() {
                        continue;
                    }
                    let call_id = call.call_id().to_owned();
                    let arguments = serde_json::to_string(&serde_json::json!({
                        "source": call.arguments.as_ref(),
                    }))
                    .expect("Code Mode function arguments must serialize");
                    call.id = Arc::<str>::from(call_id);
                    call.arguments = Arc::<str>::from(arguments);
                }
            }
        }

        let custom_output_call_ids = self
            .items
            .iter()
            .filter_map(|item| match item {
                ConversationItem::CustomToolOutput(output) => Some(output.call_id.clone()),
                ConversationItem::ToolResult(result) => {
                    decode_custom_tool_call_id(&result.tool_call_id)
                        .map(|(call_id, _)| call_id.to_owned())
                }
                _ => None,
            })
            .collect::<std::collections::HashSet<_>>();
        let mut combined_outputs =
            std::collections::HashMap::<String, Vec<CustomToolOutputContent>>::new();
        let mut last_output_index = std::collections::HashMap::<String, usize>::new();
        for (index, item) in self.items.iter().enumerate() {
            match item {
                ConversationItem::CustomToolOutput(output) => {
                    combined_outputs
                        .entry(output.call_id.clone())
                        .or_default()
                        .extend(output.content.clone());
                    last_output_index.insert(output.call_id.clone(), index);
                }
                ConversationItem::ToolResult(result) => {
                    if let Some((call_id, _)) = decode_custom_tool_call_id(&result.tool_call_id) {
                        combined_outputs
                            .entry(call_id.to_owned())
                            .or_default()
                            .extend(custom_result_content(result));
                        last_output_index.insert(call_id.to_owned(), index);
                    } else if custom_output_call_ids.contains(&result.tool_call_id) {
                        combined_outputs
                            .entry(result.tool_call_id.clone())
                            .or_default()
                            .extend(custom_result_content(result));
                        last_output_index.insert(result.tool_call_id.clone(), index);
                    }
                }
                _ => {}
            }
        }

        if !last_output_index.is_empty() {
            let mut projected_items = Vec::with_capacity(self.items.len());
            for (index, item) in self.items.drain(..).enumerate() {
                let custom_call_id = match &item {
                    ConversationItem::CustomToolOutput(output) => Some(output.call_id.clone()),
                    ConversationItem::ToolResult(result) => {
                        decode_custom_tool_call_id(&result.tool_call_id)
                            .map(|(call_id, _)| call_id.to_owned())
                            .or_else(|| {
                                custom_output_call_ids
                                    .contains(&result.tool_call_id)
                                    .then(|| result.tool_call_id.clone())
                            })
                    }
                    _ => None,
                };
                let Some(call_id) = custom_call_id else {
                    projected_items.push(item);
                    continue;
                };
                if last_output_index.get(&call_id) == Some(&index) {
                    projected_items.push(ConversationItem::tool_result_with_ordered_content(
                        call_id.clone(),
                        combined_outputs.remove(&call_id).unwrap_or_default(),
                    ));
                }
            }
            self.items = projected_items;
        }

        Ok(())
    }

    /// Locate provider-native items that async-openai cannot represent in the
    /// flattened Responses input for the selected provider.
    ///
    /// A single assistant item may flatten into a message plus several tool
    /// calls, so conversation indexes are not wire indexes. Counting through
    /// the same conversion used by [`build_responses_input`] keeps the raw
    /// splice stable in mixed histories.
    pub fn raw_responses_input_replacements(
        &self,
        provider: crate::ModelProvider,
    ) -> Vec<RawInputItemReplacement> {
        let dialect = provider.profile().responses_dialect();
        let mut replacements = Vec::new();
        let mut input_item_index = 0usize;
        for item in &self.items {
            if dialect == Some(crate::ResponsesDialect::Codex)
                && let ConversationItem::Assistant(assistant) = item
            {
                let flattened = conversation_item_to_input_items(item);
                for (offset, call) in assistant.tool_calls.iter().enumerate() {
                    if let Some(value) = xai_tool_types::multi_agent_wire::restore_function_call(
                        &call.id,
                        &call.name,
                        &call.arguments,
                    ) {
                        replacements.push(RawInputItemReplacement {
                            input_item_index: input_item_index + flattened.len()
                                - assistant.tool_calls.len()
                                + offset,
                            value,
                        });
                    }
                }
            }
            if let ConversationItem::BackendToolCall(backend) = item {
                let value = match (dialect, &backend.kind) {
                    (Some(crate::ResponsesDialect::Codex), BackendToolKind::CodexRawInput(raw)) => {
                        Some(raw.raw.clone())
                    }
                    (Some(crate::ResponsesDialect::Xai), BackendToolKind::XSearch(call)) => {
                        Some(x_search_call_wire_value(call))
                    }
                    // DeepSeek, Meta, and user-supplied vanilla Responses
                    // endpoints have no opaque provider-native history
                    // carriers; keep the match explicit so new dialects
                    // fail closed until their replay contract is defined.
                    (
                        Some(
                            crate::ResponsesDialect::DeepSeek
                            | crate::ResponsesDialect::Meta
                            | crate::ResponsesDialect::OpenAi,
                        ),
                        _,
                    ) => None,
                    _ => None,
                };
                if let Some(value) = value {
                    replacements.push(RawInputItemReplacement {
                        input_item_index,
                        value,
                    });
                }
            }
            input_item_index =
                input_item_index.saturating_add(conversation_item_to_input_items(item).len());
        }
        replacements
    }

    /// Backwards-compatible convenience for Codex compaction callers/tests.
    pub fn raw_codex_input_replacements(&self) -> Vec<RawInputItemReplacement> {
        self.raw_responses_input_replacements(crate::ModelProvider::Codex)
    }

    /// Locate every native custom-output image that requests `original`
    /// detail in the flattened Responses input.
    ///
    /// `async-openai` 0.33.1 serializes these as `high`; callers that support
    /// original-detail images can use the returned indexes to patch the
    /// serialized request body back to `"original"` without URL matching or
    /// ambiguity when the same image appears more than once.
    pub fn original_detail_custom_output_images(
        &self,
    ) -> Vec<OriginalDetailCustomOutputImageOccurrence> {
        let mut occurrences = Vec::new();
        let mut input_item_index = 0;

        for item in &self.items {
            if let ConversationItem::CustomToolOutput(output) = item {
                for (output_content_index, part) in output.content.iter().enumerate() {
                    if let CustomToolOutputContent::Image {
                        url,
                        detail: CustomToolOutputImageDetail::Original,
                    } = part
                    {
                        occurrences.push(OriginalDetailCustomOutputImageOccurrence {
                            input_item_index,
                            output_content_index,
                            image_url: url.clone(),
                        });
                    }
                }
            }
            input_item_index += conversation_item_to_input_items(item).len();
        }

        occurrences
    }

    /// Locate `original` images in ordered function-tool outputs (notably the
    /// Code Mode `wait` function) using their flattened Responses positions.
    pub fn original_detail_function_output_images(
        &self,
    ) -> Vec<OriginalDetailCustomOutputImageOccurrence> {
        let mut occurrences = Vec::new();
        let mut input_item_index = 0;

        for item in &self.items {
            if let ConversationItem::ToolResult(output) = item {
                for (output_content_index, part) in output.ordered_content.iter().enumerate() {
                    if let CustomToolOutputContent::Image {
                        url,
                        detail: CustomToolOutputImageDetail::Original,
                    } = part
                    {
                        occurrences.push(OriginalDetailCustomOutputImageOccurrence {
                            input_item_index,
                            output_content_index,
                            image_url: url.clone(),
                        });
                    }
                }
            }
            input_item_index += conversation_item_to_input_items(item).len();
        }

        occurrences
    }

    /// Locate named native custom-tool outputs in the flattened Responses
    /// input so the sampler can restore the wire-only `name` field.
    pub fn named_custom_tool_outputs(&self) -> Vec<NamedCustomToolOutputOccurrence> {
        let mut occurrences = Vec::new();
        let mut input_item_index = 0;

        for item in &self.items {
            if let ConversationItem::CustomToolOutput(output) = item
                && let Some(name) = &output.name
            {
                occurrences.push(NamedCustomToolOutputOccurrence {
                    input_item_index,
                    call_id: output.call_id.clone(),
                    name: name.clone(),
                });
            }
            input_item_index += conversation_item_to_input_items(item).len();
        }

        occurrences
    }

    /// Prepare inline images for a strict Responses backend (notably Codex).
    ///
    /// Mirrors codex-rs `image_preparation::prepare_response_items` for the
    /// failure modes that brick a turn with HTTP 400:
    /// - remote `http(s)://` image URLs (Codex does not fetch them)
    /// - `data:` URLs with invalid base64, missing `;base64,`, or non-image MIME
    /// - `detail: low` tool-output images (unsupported by Codex)
    ///
    /// Failed images are replaced with short text placeholders so the rest of
    /// the history remains sendable. Returns the number of images replaced.
    pub fn prepare_images_for_codex(&mut self) -> usize {
        prepare_conversation_images_for_codex(&mut self.items)
    }

    /// Strip all inline image data from the conversation to reduce payload size.
    ///
    /// Strip every image; returns the stripped URLs.
    pub fn strip_images(&mut self) -> Vec<Arc<str>> {
        strip_images_where(&mut self.items, |_| true)
    }
}

/// Strip only `urls`. Unlisted images (compaction, newer turns) stay.
/// Returns the number of stripped occurrences (one per replaced part, so a
/// URL stored twice counts twice).
///
/// Invariant: replaces parts in place, never adds or removes a
/// `ConversationItem` (the `&mut [_]` signature cannot resize); chat-state
/// relies on this to skip turn-capture rebasing.
pub fn strip_images_by_url(items: &mut [ConversationItem], urls: &[Arc<str>]) -> usize {
    strip_images_where(items, |url| urls.iter().any(|u| u.as_ref() == url)).len()
}

/// Replaces a stripped user image. Deliberately verbose, like the eviction
/// placeholder: a silently-stripped image otherwise induces confident
/// hallucination of its contents.
pub const IMAGE_STRIP_PLACEHOLDER: &str = "[image removed — the server could not process it; \
     its contents are unavailable. Ask the user to re-attach the image if it is still needed.]";

/// User images become [`IMAGE_STRIP_PLACEHOLDER`]; tool-result images are
/// dropped (a placeholder there is invisible to the conversion layers).
fn strip_images_where(
    items: &mut [ConversationItem],
    mut should_strip: impl FnMut(&str) -> bool,
) -> Vec<Arc<str>> {
    let mut stripped = Vec::new();
    for item in items {
        match item {
            ConversationItem::User(user) => {
                for part in &mut user.content {
                    match part {
                        ContentPart::Image { url } if should_strip(url) => {
                            stripped.push(Arc::clone(url));
                            *part = ContentPart::Text {
                                text: Arc::<str>::from(IMAGE_STRIP_PLACEHOLDER),
                            };
                        }
                        ContentPart::Image { .. }
                        | ContentPart::Text { .. }
                        | ContentPart::File { .. } => {}
                    }
                }
            }
            ConversationItem::ToolResult(t) => {
                t.images.retain(|part| match part {
                    ContentPart::Image { url } if should_strip(url) => {
                        stripped.push(Arc::clone(url));
                        false
                    }
                    ContentPart::Image { .. }
                    | ContentPart::Text { .. }
                    | ContentPart::File { .. } => true,
                });
                for part in &mut t.ordered_content {
                    match part {
                        CustomToolOutputContent::Image { url, .. } if should_strip(url) => {
                            stripped.push(Arc::clone(url));
                            *part = CustomToolOutputContent::Text {
                                text: Arc::<str>::from(IMAGE_STRIP_PLACEHOLDER),
                            };
                        }
                        CustomToolOutputContent::Image { .. }
                        | CustomToolOutputContent::Text { .. } => {}
                    }
                }
            }
            ConversationItem::CustomToolOutput(output) => {
                for part in &mut output.content {
                    match part {
                        CustomToolOutputContent::Image { url, .. } if should_strip(url) => {
                            stripped.push(Arc::clone(url));
                            *part = CustomToolOutputContent::Text {
                                text: Arc::<str>::from(IMAGE_STRIP_PLACEHOLDER),
                            };
                        }
                        CustomToolOutputContent::Image { .. }
                        | CustomToolOutputContent::Text { .. } => {}
                    }
                }
            }
            ConversationItem::System(_)
            | ConversationItem::Assistant(_)
            | ConversationItem::BackendToolCall(_)
            | ConversationItem::Reasoning(_) => {}
        }
    }
    stripped
}

// ============================================================================
// Codex image preparation (parity with codex-rs image_preparation)
// ============================================================================

/// Placeholder when a data URL cannot be decoded or revalidated.
pub const CODEX_IMAGE_PROCESSING_ERROR_PLACEHOLDER: &str =
    "image content omitted because it could not be processed";
/// Placeholder when the backend refuses remote image URLs.
pub const CODEX_REMOTE_IMAGE_URL_PLACEHOLDER: &str =
    "image content omitted because remote image URLs are not supported";
/// Placeholder when tool-output `detail: low` is rejected (Codex).
pub const CODEX_UNSUPPORTED_LOW_DETAIL_PLACEHOLDER: &str = "image content omitted because detail 'low' is not supported; use 'high', 'original', or 'auto'";

/// Walk conversation items and replace images the Codex Responses API would
/// reject (invalid base64 data URLs, remote URLs, unsupported low detail).
///
/// Used by the sampler immediately before building the wire body so mid-session
/// tool outputs (Code Mode `image()`, MCP images, PDF pages) cannot brick the
/// turn with `Invalid 'input[N].output[M].image_url'`.
pub fn prepare_conversation_images_for_codex(items: &mut [ConversationItem]) -> usize {
    let mut prepared = 0usize;
    for item in items.iter_mut() {
        match item {
            ConversationItem::User(user) => {
                for part in user.content.iter_mut() {
                    if let ContentPart::Image { url } = part
                        && let Err(placeholder) = codex_prepare_image_url(url.as_ref(), None)
                    {
                        *part = ContentPart::Text {
                            text: Arc::<str>::from(placeholder),
                        };
                        prepared += 1;
                    }
                }
            }
            ConversationItem::ToolResult(result) => {
                let before = result.images.len();
                result.images.retain(|part| {
                    !matches!(
                        part,
                        ContentPart::Image { url }
                            if codex_prepare_image_url(url.as_ref(), None).is_err()
                    )
                });
                // Dropped tool-result images leave a text breadcrumb so the model
                // still knows something was omitted (ordered_content path below
                // keeps order; the parallel `images` vec is best-effort).
                let dropped = before - result.images.len();
                if dropped > 0 {
                    prepared += dropped;
                    if result.content.is_empty() {
                        result.content = Arc::<str>::from(CODEX_IMAGE_PROCESSING_ERROR_PLACEHOLDER);
                    } else if !result.content.contains("image content omitted") {
                        result.content = Arc::<str>::from(format!(
                            "{}\n[{CODEX_IMAGE_PROCESSING_ERROR_PLACEHOLDER}]",
                            result.content
                        ));
                    }
                }
                for part in result.ordered_content.iter_mut() {
                    if let CustomToolOutputContent::Image { url, detail } = part
                        && let Err(placeholder) =
                            codex_prepare_image_url(url.as_ref(), Some(*detail))
                    {
                        *part = CustomToolOutputContent::text(placeholder);
                        prepared += 1;
                    }
                }
            }
            ConversationItem::CustomToolOutput(output) => {
                for part in output.content.iter_mut() {
                    if let CustomToolOutputContent::Image { url, detail } = part
                        && let Err(placeholder) =
                            codex_prepare_image_url(url.as_ref(), Some(*detail))
                    {
                        *part = CustomToolOutputContent::text(placeholder);
                        prepared += 1;
                    }
                }
            }
            _ => {}
        }
    }
    prepared
}

fn is_remote_image_url(image_url: &str) -> bool {
    image_url.split_once(':').is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    })
}

fn is_data_url(image_url: &str) -> bool {
    image_url
        .get(.."data:".len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
}

/// Validate an image URL for Codex. Returns `Ok(())` when the URL may be sent
/// as-is, or `Err(placeholder)` when it must be replaced with text.
fn codex_prepare_image_url(
    image_url: &str,
    detail: Option<CustomToolOutputImageDetail>,
) -> Result<(), &'static str> {
    if is_remote_image_url(image_url) {
        return Err(CODEX_REMOTE_IMAGE_URL_PLACEHOLDER);
    }
    if matches!(detail, Some(CustomToolOutputImageDetail::Low)) {
        return Err(CODEX_UNSUPPORTED_LOW_DETAIL_PLACEHOLDER);
    }
    if !is_data_url(image_url) {
        // codex-rs leaves non-data non-remote URLs alone; the Code Mode helper
        // already rejects those at ingest. Allow through here for parity.
        return Ok(());
    }
    if codex_data_url_is_sendable(image_url) {
        Ok(())
    } else {
        Err(CODEX_IMAGE_PROCESSING_ERROR_PLACEHOLDER)
    }
}

/// True when a `data:` URL has an image MIME type and a STANDARD-decodable
/// base64 payload (Codex/OpenAI reject unpadded or corrupt payloads).
fn codex_data_url_is_sendable(image_url: &str) -> bool {
    use base64::Engine as _;
    let Some(rest) = image_url
        .get(.."data:".len())
        .filter(|p| p.eq_ignore_ascii_case("data:"))
        .and_then(|_| image_url.get("data:".len()..))
    else {
        return false;
    };
    let Some((metadata, payload)) = rest.split_once(',') else {
        return false;
    };
    if !metadata
        .split(';')
        .any(|part| part.eq_ignore_ascii_case("base64"))
    {
        return false;
    }
    // First metadata token is the MIME type (may be empty for `data:;base64,`).
    let mime = metadata
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !mime.starts_with("image/") {
        return false;
    }
    // Reject empty or whitespace-tainted payloads early (API is strict).
    if payload.is_empty() || payload.bytes().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    base64::engine::general_purpose::STANDARD
        .decode(payload)
        .is_ok()
}

/// Bounded provider-neutral context used until the selected transport restores
/// a provider-native search item, if that provider supports one.
const PROVIDER_NATIVE_SEARCH_REPLAY_SUMMARY: &str =
    "[A provider-native search was completed earlier in the conversation.]";

/// Reconstruct xAI's current provider-native hosted X-search item for replay.
/// The typed dependency only knows the older CustomToolCall carrier, so the
/// sampler splices this value back into the serialized input at the same index.
fn x_search_call_wire_value(call: &rs::CustomToolCall) -> serde_json::Value {
    let mut value = serde_json::json!({
        "type": "x_search_call",
        "id": call.id,
        "status": "completed",
    });
    if !call.call_id.is_empty() {
        value["call_id"] = serde_json::Value::String(call.call_id.clone());
    }
    if !call.name.is_empty() {
        value["name"] = serde_json::Value::String(call.name.clone());
    }
    if !call.input.is_empty() {
        value["arguments"] = serde_json::Value::String(call.input.clone());
        if let Ok(action) = serde_json::from_str::<serde_json::Value>(&call.input) {
            value["action"] = action;
        }
    }
    value
}

/// Tool choice options
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConversationToolChoice {
    /// Model decides whether to use tools
    Auto,
    /// Model must not use tools
    None,
    /// Model must use a tool
    Required,
    /// Model must use a specific tool
    Function(String),
    /// Model must use a specific native Responses custom tool.
    Custom(String),
}

// ============================================================================
// Conversation Response
// ============================================================================

/// Why the model stopped generating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Model finished naturally
    Stop,
    /// Hit token limit
    Length,
    /// Model wants to call tools
    ToolCalls,
    /// Content was filtered
    ContentFilter,
}

impl StopReason {
    /// Stable lowercase string matching the `#[serde(rename_all = "snake_case")]` output.
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::Stop => "stop",
            StopReason::Length => "length",
            StopReason::ToolCalls => "tool_calls",
            StopReason::ContentFilter => "content_filter",
        }
    }
}

impl From<FinishReason> for StopReason {
    fn from(fr: FinishReason) -> Self {
        match fr {
            FinishReason::Stop | FinishReason::Unknown => StopReason::Stop,
            // Non-streaming callers have no failure channel here; streaming
            // turns these into context-overflow / retryable failures first.
            FinishReason::Length | FinishReason::ModelContextWindowExceeded => StopReason::Length,
            FinishReason::ToolCalls | FinishReason::FunctionCall => StopReason::ToolCalls,
            FinishReason::ContentFilter | FinishReason::Sensitive => StopReason::ContentFilter,
            FinishReason::Error
            | FinishReason::NetworkError
            | FinishReason::InsufficientSystemResource
            | FinishReason::Aborted => StopReason::Stop,
        }
    }
}

/// Token usage statistics, normalized across OpenAI Chat Completions, OpenAI Responses, and
/// Anthropic Messages backends. `prompt_tokens` is always the FULL prompt size (uncached + cache
/// reads + cache writes) and `cached_prompt_tokens` is only the cache-hit subset; do not subtract.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub reasoning_tokens: u32,
    /// Prompt tokens served from cache.
    /// - OpenAI: `prompt_tokens_details.cached_tokens` / `input_tokens_details.cached_tokens`.
    /// - Anthropic Messages: `usage.cache_read_input_tokens`. Cache writes
    ///   (`cache_creation_input_tokens`, billed at ~1.25x) are NOT counted here; they are folded
    ///   into `prompt_tokens` instead.
    #[serde(default)]
    pub cached_prompt_tokens: u32,
    /// Prompt tokens written to cache this call (Messages `cache_creation_input_tokens`,
    /// billed at ~1.25x). Part of `prompt_tokens` but distinct from cache reads; 0 on
    /// backends without a cache-write signal.
    #[serde(default)]
    pub cache_creation_prompt_tokens: u32,
}

impl From<Usage> for TokenUsage {
    fn from(u: Usage) -> Self {
        let details = u
            .prompt_tokens_details
            .as_ref()
            .map(|d| d.cached_tokens)
            .unwrap_or(0);
        let hit = u.prompt_cache_hit_tokens.unwrap_or(0);
        Self {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
            reasoning_tokens: u
                .completion_tokens_details
                .as_ref()
                .map_or(0, |d| d.reasoning_tokens),
            cached_prompt_tokens: if details > 0 { details } else { hit },
            cache_creation_prompt_tokens: 0,
        }
    }
}

impl TokenUsage {
    /// Cache hit rate as a percentage (0.0 to 100.0), or `None` if `prompt_tokens == 0`.
    pub fn cache_hit_rate(&self) -> Option<f64> {
        if self.prompt_tokens == 0 {
            None
        } else {
            Some((f64::from(self.cached_prompt_tokens) / f64::from(self.prompt_tokens)) * 100.0)
        }
    }

    /// Cache hit rate percentage, defaulting to `0.0` if `prompt_tokens == 0`.
    pub fn cache_hit_rate_pct(&self) -> f64 {
        self.cache_hit_rate().unwrap_or(0.0)
    }
}

/// Response from a conversation turn.
///
/// `items` is a flat ordered list mirroring the Responses API's
/// `output: Vec<OutputItem>`: interleaved `Reasoning`, `BackendToolCall`,
/// and a single trailing `Assistant` item (which carries the assistant text
/// and any client-executable `FunctionCall`s as `tool_calls`). Helpers
/// (`assistant()`, `empty_reason()`, etc.) treat the trailing Assistant as
/// "the response message" for backwards-compatible call sites.
#[derive(Debug, Clone)]
pub struct ConversationResponse {
    /// The flat ordered list of items produced by this turn. The trailing
    /// item is always an `Assistant` item (possibly with empty content if
    /// the model only emitted reasoning or tool calls).
    pub items: Vec<ConversationItem>,
    /// Why the model stopped generating
    pub stop_reason: Option<StopReason>,
    /// Token usage statistics
    pub usage: Option<TokenUsage>,
    /// Server cost in USD ticks (1 USD = 1e10). `None` when unreported.
    /// Capture sites must normalize with [`reported_cost_ticks`].
    pub cost_usd_ticks: Option<i64>,
    /// Number of `AgentMessageChunk` (text-only) streaming events emitted
    /// during this response.  Reasoning/thought chunks are **not** counted.
    /// When this is zero but the response contains text, the streaming
    /// events were lost (e.g. after an empty-response retry) and the caller
    /// should emit a fallback `AgentMessageChunk` so downstream consumers
    /// (e.g. the TUI) see the turn as complete.
    pub message_chunks_emitted: u64,
    /// Server-reported doom-loop triggers for this response (Responses API
    /// only, opt-in via the `x-grok-doom-loop-check` header). Empty when the
    /// check is disabled or nothing was reported; deduplicated by raw label.
    /// See [`crate::doom_loop`].
    pub doom_loop_signals: Vec<crate::doom_loop::DoomLoopSignal>,
    /// Provider-supplied human-readable stop detail, when reported (e.g. a
    /// content-filter refusal explanation). Backend-neutral: normalized from
    /// the wire (Messages `message_delta.stop_details.explanation`); `None`
    /// otherwise and on backends that don't report one.
    pub stop_message: Option<String>,
    /// Provider message id (Messages `message.id`); `None` on backends that do
    /// not carry one (OAI Chat Completions / Responses).
    pub message_id: Option<String>,
    /// Verbatim wire stop reason before it collapses into [`StopReason`]
    /// (e.g. `end_turn`, `tool_use`, `pause_turn`); `None` when unreported.
    pub raw_stop_reason: Option<String>,
    /// The provider's matched stop sequence (Messages API
    /// `message_delta.stop_sequence`), present only when the model stopped on a
    /// configured stop sequence; `None` otherwise and on backends that do not
    /// report one (OAI Chat Completions / Responses).
    pub stop_sequence: Option<String>,
}

/// Normalize a wire cost-ticks value at capture.
///
/// The REST layer backfills `0` for unreported cost, and negative ticks are
/// never valid, so both become `None` ("unreported", never "free"). Every
/// ingestion path must route through this before storing
/// [`ConversationResponse::cost_usd_ticks`].
pub fn reported_cost_ticks(raw: Option<i64>) -> Option<i64> {
    raw.filter(|&t| t > 0)
}

impl ConversationResponse {
    /// The trailing `Assistant` item, if any. The producer
    /// (`response_to_conversation_items` and the streaming consumers) always
    /// appends exactly one Assistant item, but this returns `None`
    /// defensively for ad-hoc constructions in tests.
    pub fn assistant(&self) -> Option<&AssistantItem> {
        self.items.iter().rev().find_map(|item| match item {
            ConversationItem::Assistant(a) => Some(a),
            _ => None,
        })
    }

    /// Trailing assistant text content, or empty string when the response
    /// has no assistant item (or the assistant carries no text). Common
    /// shorthand for `self.assistant().map(|a| a.content.as_ref().to_owned())
    /// .unwrap_or_default()` — used by classifier / dream / summarization
    /// call sites that only care about the visible model output.
    pub fn assistant_text(&self) -> String {
        self.assistant()
            .map(|a| a.content.as_ref().to_owned())
            .unwrap_or_default()
    }

    /// Reasoning siblings that precede the trailing `Assistant`, in order.
    /// Used by streaming consumers and the empty-response retry logic that
    /// previously inspected `AssistantItem.reasoning`.
    pub fn reasoning_items(&self) -> impl Iterator<Item = &rs::ReasoningItem> {
        self.items.iter().filter_map(|item| match item {
            ConversationItem::Reasoning(r) => Some(r),
            _ => None,
        })
    }

    /// Classify why the response is empty, if it is.
    ///
    /// Returns `Some(reason)` when the response has no visible content
    /// and no tool calls (the conditions that trigger resampling).
    /// Returns `None` when the response has content or tool calls.
    pub fn empty_reason(&self) -> Option<crate::error::EmptyReason> {
        use crate::error::EmptyReason;
        let Some(a) = self.assistant() else {
            return Some(EmptyReason::NoVisibleContent);
        };
        if !a.content.is_empty() || !a.tool_calls.is_empty() {
            return None;
        }
        let has_reasoning = self
            .reasoning_items()
            .any(|r| !r.summary.is_empty() || r.content.is_some() || r.encrypted_content.is_some());
        if has_reasoning {
            Some(EmptyReason::ReasoningOnly)
        } else {
            Some(EmptyReason::NoVisibleContent)
        }
    }

    /// Check if the response is effectively empty (no content, no tool calls).
    ///
    /// Equivalent to `self.empty_reason().is_some()`. Reasoning-only
    /// responses are considered empty so the retry logic resamples.
    pub fn is_empty(&self) -> bool {
        self.empty_reason().is_some()
    }

    /// Get tool calls from the assistant message, if any
    pub fn tool_calls(&self) -> &[ToolCall] {
        self.assistant()
            .map(|a| a.tool_calls.as_slice())
            .unwrap_or(&[])
    }

    /// Returns the assistant text if `AgentMessageChunk` events were lost
    /// during streaming (e.g. after an empty-response retry) and a fallback
    /// emission is needed.  Returns `None` when streaming already delivered
    /// the text or when the response has no text content.
    pub fn fallback_text(&self) -> Option<String> {
        if self.message_chunks_emitted > 0 {
            return None;
        }
        let text = self
            .assistant()
            .map(|a| a.content.as_ref().to_owned())
            .unwrap_or_default();
        if text.is_empty() { None } else { Some(text) }
    }
}

// ============================================================================
// ConversationItem Constructors
// ============================================================================

impl ConversationItem {
    /// Create a system message
    pub fn system(content: impl Into<String>) -> Self {
        Self::System(SystemItem {
            content: Arc::<str>::from(content.into()),
        })
    }

    /// Create a user message with text content.
    ///
    /// `synthetic_reason` is `None` — this represents real user input.
    /// For synthetic injections, use a dedicated constructor such as
    /// [`ConversationItem::user_meta`] or [`ConversationItem::system_reminder`].
    pub fn user(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: None,
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    pub fn length_continue_reminder(content: impl Into<String>) -> Self {
        let mut item = Self::user(content);
        if let Self::User(user) = &mut item {
            user.synthetic_reason = Some(SyntheticReason::LengthContinue);
        }
        item
    }

    /// Create a user message with multiple content parts.
    ///
    /// `synthetic_reason` is `None` — this represents real user input.
    pub fn user_with_parts(parts: Vec<ContentPart>) -> Self {
        Self::User(UserItem {
            content: parts,
            synthetic_reason: None,
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Create a synthetic user message for metadata injection.
    ///
    /// Used by the compaction pipeline to inject file contents as
    /// plain-text user messages. Tagged with [`SyntheticReason::CompactionMeta`]
    /// so downstream code (pruning, compaction helpers) skips it.
    pub fn user_meta(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::CompactionMeta),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Create a synthetic user message for a runtime system reminder.
    ///
    /// Used for injected `<system-reminder>` content such as skill discovery
    /// updates and plan-mode reminders. Tagged with
    /// [`SyntheticReason::SystemReminder`] so downstream code can skip it when
    /// counting real user prompts.
    pub fn system_reminder(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::SystemReminder),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Return the working-directory generation carried by this switch reminder.
    pub fn working_directory_switch_generation(&self) -> Option<u64> {
        match self {
            Self::User(user)
                if user.synthetic_reason.as_ref()
                    == Some(&SyntheticReason::WorkingDirectorySwitch) =>
            {
                user.cwd_generation
            }
            _ => None,
        }
    }

    /// User message containing project instructions (AGENTS.md / CLAUDE.md),
    /// tagged [`SyntheticReason::ProjectInstructions`] for spawn-time
    /// idempotence. Once in the conversation, MUST NOT be replaced or
    /// re-inserted — see the variant docstring.
    pub fn project_instructions(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::ProjectInstructions),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Working-directory switch reminder with a structural generation marker.
    pub fn working_directory_switch(content: impl Into<String>, cwd_generation: u64) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::WorkingDirectorySwitch),
            cwd_generation: Some(cwd_generation),
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Create a synthetic user message for an auto-continue prompt.
    ///
    /// Used after compaction to tell the agent to keep working. Tagged with
    /// [`SyntheticReason::AutoContinue`] so it is not counted as a real user
    /// prompt by truncation / rewind logic.
    pub fn auto_continue(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::AutoContinue),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Create a synthetic user message for an auto-recovery retry prompt.
    ///
    /// Used by the auto-recovery loop after a transient tool failure. Tagged
    /// with [`SyntheticReason::AutoRecovery`] so it is not counted as a real
    /// user prompt by truncation / rewind logic.
    pub fn auto_recovery(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::AutoRecovery),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Create a synthetic user message for a mid-turn interjection.
    ///
    /// Used when the user sends text via Ctrl+Enter while the model is
    /// running. Tagged with [`SyntheticReason::Interjection`] so
    /// compaction, replay, and analytics can distinguish it from real
    /// prompts and other synthetic injections.
    pub fn interjection(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::Interjection),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Auto-wake synthetic prompt for a completed background bash task.
    pub fn task_completed(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::TaskCompleted),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Auto-wake synthetic prompt for a completed background subagent.
    pub fn subagent_completed(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::SubagentCompleted),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Idle-gated notification drain (batched completions / monitor events).
    pub fn notification_drain(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::NotificationDrain),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Goal orchestrator summary turn.
    pub fn goal_summary(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::GoalSummary),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Goal-achievement classifier nudge injected after the classifier
    /// rejects an `update_goal(completed: true)` attempt. Tagged
    /// distinctly from `goal_summary` so trace tooling can tell the two
    /// synthetic user turns apart even though the wire role/tag is the
    /// same `<system-reminder>` shape.
    pub fn goal_classifier_nudge(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::GoalClassifierNudge),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Scheduled task (`/loop`) prompt fired by the scheduler.
    pub fn scheduler_fired(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::SchedulerFired),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Mailbox message delivered from a peer agent in the same collaboration
    /// team. Tagged distinctly from the completion auto-wakes so trace tooling
    /// and compaction can tell peer traffic apart from lifecycle events.
    pub fn agent_message(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::AgentMessage),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// See [`SyntheticReason::StopHookFeedback`].
    pub fn stop_hook_feedback(content: impl Into<String>) -> Self {
        Self::User(UserItem {
            content: vec![ContentPart::Text {
                text: Arc::<str>::from(content.into()),
            }],
            synthetic_reason: Some(SyntheticReason::StopHookFeedback),
            cwd_generation: None,
            prior_turn_interrupt: None,
            prompt_index: None,
        })
    }

    /// Create an assistant message
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::Assistant(AssistantItem {
            content: Arc::<str>::from(content.into()),
            tool_calls: Vec::new(),
            model_id: None,
            model_fingerprint: None,
            reasoning_effort: None,
        })
    }

    /// Create an assistant message with a model ID.
    ///
    /// Reasoning, when present, lives as a separate sibling
    /// `ConversationItem::Reasoning(_)` placed before this item; callers
    /// should push that item to the conversation list separately.
    pub fn assistant_with_model(content: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self::Assistant(AssistantItem {
            content: Arc::<str>::from(content.into()),
            tool_calls: Vec::new(),
            model_id: Some(model_id.into()),
            model_fingerprint: None,
            reasoning_effort: None,
        })
    }

    /// Create an assistant message that makes tool calls
    pub fn assistant_tool_calls(tool_calls: Vec<ToolCall>) -> Self {
        Self::Assistant(AssistantItem {
            content: Arc::<str>::from(""),
            tool_calls,
            model_id: None,
            model_fingerprint: None,
            reasoning_effort: None,
        })
    }

    /// Create a tool result message
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::ToolResult(ToolResultItem {
            tool_call_id: tool_call_id.into(),
            content: Arc::<str>::from(content.into()),
            images: Vec::new(),
            ordered_content: Vec::new(),
        })
    }

    /// Create a native custom-tool output with ordered content blocks.
    pub fn custom_tool_output(output: CustomToolOutputItem) -> Self {
        Self::CustomToolOutput(output)
    }

    /// Create a tool result message with inline images.
    ///
    /// The images are embedded directly in the tool result message sent to
    /// the API, rather than being deferred to a follow-up user message.
    pub fn tool_result_with_images(
        tool_call_id: impl Into<String>,
        content: impl Into<String>,
        images: Vec<ContentPart>,
    ) -> Self {
        Self::ToolResult(ToolResultItem {
            tool_call_id: tool_call_id.into(),
            content: Arc::<str>::from(content.into()),
            images,
            ordered_content: Vec::new(),
        })
    }

    /// Create a function-tool result whose mixed content order and image
    /// fidelity must survive Responses replay (for example Code Mode `wait`).
    pub fn tool_result_with_ordered_content(
        tool_call_id: impl Into<String>,
        ordered_content: Vec<CustomToolOutputContent>,
    ) -> Self {
        let text = ordered_content
            .iter()
            .filter_map(|part| match part {
                CustomToolOutputContent::Text { text } => Some(text.as_ref()),
                CustomToolOutputContent::Image { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("");
        Self::ToolResult(ToolResultItem {
            tool_call_id: tool_call_id.into(),
            content: Arc::<str>::from(text),
            images: Vec::new(),
            ordered_content,
        })
    }

    /// Get the role of this item
    pub fn role(&self) -> Role {
        match self {
            Self::System(_) => Role::System,
            Self::User(_) => Role::User,
            Self::Assistant(_) => Role::Assistant,
            Self::ToolResult(_) => Role::Tool,
            Self::CustomToolOutput(_) => Role::Tool,
            Self::BackendToolCall(item) => match &item.kind {
                BackendToolKind::CodexRawInput(raw) => raw.placeholder_role(),
                _ => Role::Assistant,
            },
            // Reasoning is semantically part of the assistant's turn.
            Self::Reasoning(_) => Role::Assistant,
        }
    }

    /// Add an image to a user message. No-op for other message types.
    pub fn add_image(&mut self, url: impl Into<String>) {
        if let Self::User(user) = self {
            user.content.push(ContentPart::Image {
                url: Arc::<str>::from(url.into()),
            });
        }
    }

    /// Add a multimodal file attachment (PDF, Office document, audio, video,
    /// etc.) to a user message. No-op for other message types.
    pub fn add_file(&mut self, filename: Option<String>, url: impl Into<String>) {
        if let Self::User(user) = self {
            user.content.push(ContentPart::File {
                filename: filename.map(Arc::<str>::from),
                url: Arc::<str>::from(url.into()),
            });
        }
    }

    /// Extract text content from this item
    pub fn text_content(&self) -> String {
        match self {
            Self::System(s) => s.content.as_ref().to_owned(),
            Self::User(u) => u
                .content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text { text } => Some(text.as_ref()),
                    ContentPart::Image { .. } | ContentPart::File { .. } => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
            Self::Assistant(a) => a.content.as_ref().to_owned(),
            Self::ToolResult(t) => t.content.as_ref().to_owned(),
            Self::CustomToolOutput(output) => output.text_content(),
            Self::BackendToolCall(b) => b.text_summary(),
            Self::Reasoning(r) => reasoning_item_text(r),
        }
    }
}

// ---------------------------------------------------------------------------
// Shared-compaction L1 bridge: `CompactionItem` / `CompactionItemFactory`
// for `ConversationItem`
// ---------------------------------------------------------------------------
//
// Part of the Grok Compaction unification. Lets the shared, transport-agnostic
// engine in `crates/common/xai-grok-compaction` operate over grok-build's
// `ConversationItem` without depending on this crate — the orphan rule forces
// the impls to live here, next to the type. Mirrors the harness's
// `impl CompactionItem` for its own turn type.
//
// `CompactionItem` is the read seam (role/text/tool classification);
// `CompactionItemFactory` is the write seam the full-replace assembler
// (`apply_full_replace_compaction` / `assemble_compacted_history`) uses to
// rebuild the compacted history. Each factory constructor maps to the matching
// `ConversationItem` constructor so the `SyntheticReason` tags that the
// replay / spawn-time idempotence guards rely on are preserved.
impl xai_grok_compaction::CompactionItem for ConversationItem {
    fn role(&self) -> xai_grok_compaction::CompactionRole {
        use xai_grok_compaction::CompactionRole;
        // grok-build has no distinct `Developer` role; everything maps onto
        // the four `Role` variants `ConversationItem::role()` already returns.
        match self.role() {
            Role::System => CompactionRole::System,
            Role::User => CompactionRole::User,
            Role::Assistant => CompactionRole::Assistant,
            Role::Tool => CompactionRole::Tool,
        }
    }

    fn text(&self) -> Option<String> {
        // Tool results and tool-only assistant turns can be textless; the
        // shared algorithms expect `None` rather than an empty string there.
        let text = self.text_content();
        if text.is_empty() { None } else { Some(text) }
    }

    fn has_tool_requests(&self) -> bool {
        matches!(self, Self::Assistant(a) if !a.tool_calls.is_empty())
    }

    fn is_compaction_summary(&self) -> bool {
        // grok-build has no structural marker that uniquely identifies a prior
        // compaction summary: the carrier is a `user_meta` item whose
        // `SyntheticReason::CompactionMeta` is also used for re-injected file
        // contents. Returning `false` is safe for the full-replace path, which
        // does not consult this (it summarizes the whole conversation). Revisit
        // (add a dedicated marker) before routing grok-build history through
        // the shared `history`/`inter` filter.
        false
    }

    fn attachment_refs(&self) -> Vec<xai_grok_compaction::CompactionFileRef> {
        // grok-build `UserItem`s carry only `Text`/`Image { url }` content
        // parts — there is no id+name attachment-ref concept like the chat harness's
        // `GrokTurn`. The full-replace path does not read this; revisit if
        // image attachments need to survive into the `<grok_user_queries>`
        // preamble.
        Vec::new()
    }
}

impl xai_grok_compaction::CompactionItemFactory for ConversationItem {
    fn new_user(text: String) -> Self {
        Self::user(text)
    }

    fn new_user_meta(text: String) -> Self {
        Self::user_meta(text)
    }

    fn new_project_instructions(text: String) -> Self {
        Self::project_instructions(text)
    }

    fn new_system_reminder(text: String) -> Self {
        Self::system_reminder(text)
    }
}

/// Extract human-readable text from a Responses-API reasoning item by
/// joining its `summary` parts (in order) followed by its `content`
/// blocks. Both fields are optional; encrypted-only reasoning items
/// (e.g. `tco_*` backend-tool blobs) return an empty string since
/// their text is not user-visible.
///
/// Ordering contract: summary parts come first, then content blocks.
/// Streaming consumers and the Anthropic `Thinking` emitter rely on
/// this ordering to round-trip display text consistently.
pub fn reasoning_item_text(r: &rs::ReasoningItem) -> String {
    let mut parts: Vec<String> = Vec::new();
    for sp in &r.summary {
        match sp {
            rs::SummaryPart::SummaryText(t) => parts.push(t.text.clone()),
        }
    }
    if let Some(ref content) = r.content {
        for c in content {
            parts.push(c.text.clone());
        }
    }
    // Blank-line join: each part is its own paragraph and must render as
    // one in markdown (a single `\n` is only a soft break).
    parts.join("\n\n")
}

/// Prefix marking a Google `thoughtSignature` stored in
/// `ReasoningItem::encrypted_content`. The full form is
/// `ogsig:<provider>:<signature>`, so a signature captured from one provider
/// (direct Gemini, an OpenCode Go Gemini route, OpenRouter, a custom Google
/// AI Studio endpoint, ...) is never replayed to another provider, and never
/// confused with a Responses / Messages encrypted reasoning blob.
const THOUGHT_SIGNATURE_PREFIX: &str = "ogsig:";
/// Prefix marking a route-scoped opaque encrypted reasoning / thinking
/// signature stored in `ReasoningItem::encrypted_content`. Full form is
/// `ogenc:<origin>:<backend>:<payload>` where `<origin>` is `provider.as_str()`
/// (or `custom@<endpoint_hash>` for `ModelProvider::Custom`), ensuring opaque
/// ciphertext never leaks across providers, backends, or distinct Custom hosts.
const ENCRYPTED_REASONING_PREFIX: &str = "ogenc:";

fn backend_scope_tag(backend: crate::ApiBackend) -> &'static str {
    match backend {
        crate::ApiBackend::Responses => "responses",
        crate::ApiBackend::Messages => "messages",
        crate::ApiBackend::ChatCompletions => "chat",
        crate::ApiBackend::GoogleAiStudio => "google_ai_studio",
        crate::ApiBackend::GeminiInteractions => "gemini_interactions",
    }
}

/// Deterministic 64-bit FNV-1a fingerprint of a normalized endpoint URL so
/// distinct `Custom` endpoints never share thought signatures or encrypted
/// reasoning payloads without persisting raw URLs inside opaque blobs.
fn endpoint_origin_fingerprint(base_url: &str) -> String {
    let normalized = base_url.trim().trim_end_matches('/').to_ascii_lowercase();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in normalized.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn route_origin_id(provider: crate::ModelProvider, base_url: Option<&str>) -> String {
    if provider == crate::ModelProvider::Custom
        && let Some(url) = base_url.map(str::trim).filter(|s| !s.is_empty())
    {
        return format!("custom@{}", endpoint_origin_fingerprint(url));
    }
    provider.as_str().to_owned()
}

/// Encode a provider-scoped Google thought signature for storage in
/// `ReasoningItem::encrypted_content`.
pub fn encode_thought_signature(provider: crate::ModelProvider, signature: &str) -> String {
    encode_thought_signature_for_endpoint(provider, None, signature)
}

/// Encode a provider- and endpoint-scoped Google thought signature. For
/// `ModelProvider::Custom`, distinct `base_url` endpoints receive distinct
/// origin tags so signatures never replay across Custom hosts.
pub fn encode_thought_signature_for_endpoint(
    provider: crate::ModelProvider,
    base_url: Option<&str>,
    signature: &str,
) -> String {
    format!(
        "{THOUGHT_SIGNATURE_PREFIX}{}:{signature}",
        route_origin_id(provider, base_url)
    )
}

/// Decode a value produced by [`encode_thought_signature`] into its
/// originating provider/endpoint id and the raw signature.
pub fn decode_thought_signature(value: &str) -> Option<(&str, &str)> {
    value
        .strip_prefix(THOUGHT_SIGNATURE_PREFIX)?
        .split_once(':')
}

/// Encode a route-scoped Responses/Messages opaque encrypted reasoning blob.
pub fn encode_encrypted_reasoning(
    provider: crate::ModelProvider,
    backend: crate::ApiBackend,
    base_url: Option<&str>,
    payload: &str,
) -> String {
    format!(
        "{ENCRYPTED_REASONING_PREFIX}{}:{}:{payload}",
        route_origin_id(provider, base_url),
        backend_scope_tag(backend),
    )
}

/// Decode a value produced by [`encode_encrypted_reasoning`] into
/// `(origin_id, backend_tag, raw_payload)`.
pub fn decode_encrypted_reasoning(value: &str) -> Option<(&str, &str, &str)> {
    let rest = value.strip_prefix(ENCRYPTED_REASONING_PREFIX)?;
    let (origin, rest) = rest.split_once(':')?;
    let (backend, payload) = rest.split_once(':')?;
    Some((origin, backend, payload))
}

/// Stamp route-origin scoping onto opaque reasoning payloads captured from a
/// model response so subsequent turns on a different provider, backend, or
/// Custom endpoint automatically strip them before serialization.
pub fn tag_response_reasoning_for_route(
    items: &mut [ConversationItem],
    provider: crate::ModelProvider,
    backend: crate::ApiBackend,
    base_url: Option<&str>,
) {
    let signature_route = matches!(
        backend,
        crate::ApiBackend::ChatCompletions
            | crate::ApiBackend::GoogleAiStudio
            | crate::ApiBackend::GeminiInteractions
    );
    for item in items {
        match item {
            ConversationItem::Reasoning(reasoning) => {
                let Some(existing) = reasoning.encrypted_content.as_deref() else {
                    continue;
                };
                if existing.is_empty() {
                    continue;
                }
                if signature_route {
                    if provider == crate::ModelProvider::Custom
                        && base_url.is_some()
                        && let Some((origin, sig)) = decode_thought_signature(existing)
                        && origin == provider.as_str()
                    {
                        reasoning.encrypted_content = Some(encode_thought_signature_for_endpoint(
                            provider, base_url, sig,
                        ));
                    }
                } else if !existing.starts_with(ENCRYPTED_REASONING_PREFIX)
                    && !existing.starts_with(THOUGHT_SIGNATURE_PREFIX)
                {
                    reasoning.encrypted_content = Some(encode_encrypted_reasoning(
                        provider, backend, base_url, existing,
                    ));
                }
            }
            ConversationItem::Assistant(assistant) => {
                if signature_route && provider == crate::ModelProvider::Custom && base_url.is_some()
                {
                    for tool_call in &mut assistant.tool_calls {
                        if let Some(existing) = tool_call.thought_signature.as_deref()
                            && let Some((origin, sig)) = decode_thought_signature(existing)
                            && origin == provider.as_str()
                        {
                            tool_call.thought_signature = Some(
                                encode_thought_signature_for_endpoint(provider, base_url, sig),
                            );
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Read `extra_content.google.thought_signature` from a Chat Completions
/// message or tool-call envelope.
pub fn google_thought_signature_from_extra(extra: &serde_json::Value) -> Option<&str> {
    extra
        .pointer("/google/thought_signature")
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.is_empty())
}

/// Gemini Chat Completions thought-signature envelope.
pub fn google_thought_signature_extra(signature: &str) -> serde_json::Value {
    serde_json::json!({ "google": { "thought_signature": signature } })
}

fn scoped_reasoning_payload(
    payload: Option<&str>,
    provider: crate::ModelProvider,
    backend: crate::ApiBackend,
    expected_origin: &str,
    signature_route: bool,
) -> Option<Option<String>> {
    let payload = payload?;
    if let Some((origin, signature)) = decode_thought_signature(payload) {
        return Some(
            (signature_route && origin == expected_origin && !signature.is_empty())
                .then(|| signature.to_owned()),
        );
    }
    if let Some((origin, orig_backend, raw)) = decode_encrypted_reasoning(payload) {
        return Some(
            (!signature_route
                && origin == expected_origin
                && orig_backend == backend_scope_tag(backend)
                && !raw.is_empty())
            .then(|| raw.to_owned()),
        );
    }
    // Untagged raw payload:
    // - Never accepted on signature routes.
    // - Never accepted on untrusted `Custom` endpoints (fail-closed against
    //   replaying legacy/untagged xAI or Codex ciphertext to third-party hosts).
    if signature_route || provider == crate::ModelProvider::Custom {
        return Some(None);
    }
    None
}

/// Scope opaque reasoning payloads to the route a request is about to use.
///
/// The Chat Completions and Google AI Studio conversions read
/// `encrypted_content` as a Google thought signature, while the Responses and
/// Messages conversions replay it as provider-encrypted reasoning. Neither
/// may receive the other's payload or another provider's signature/ciphertext:
///
/// - Chat Completions / Google AI Studio / Gemini Interactions keep only
///   `ogsig:` signatures matching `(provider, base_url)`; every other payload
///   is dropped.
/// - Responses / Messages drop every `ogsig:` signature and keep `ogenc:`
///   encrypted blobs only when `(provider, backend, base_url)` matches. Untrusted
///   `Custom` endpoints also drop all untagged opaque blobs fail-closed.
pub fn scope_reasoning_payloads_for_route(
    items: &mut [ConversationItem],
    provider: crate::ModelProvider,
    backend: crate::ApiBackend,
) {
    scope_reasoning_payloads_for_route_with_endpoint(items, provider, backend, None);
}

pub fn scope_reasoning_payloads_for_route_with_endpoint(
    items: &mut [ConversationItem],
    provider: crate::ModelProvider,
    backend: crate::ApiBackend,
    base_url: Option<&str>,
) {
    let signature_route = matches!(
        backend,
        crate::ApiBackend::ChatCompletions
            | crate::ApiBackend::GoogleAiStudio
            | crate::ApiBackend::GeminiInteractions
    );
    let expected_origin = route_origin_id(provider, base_url);
    for item in items {
        match item {
            ConversationItem::Reasoning(reasoning) => {
                if let Some(next) = scoped_reasoning_payload(
                    reasoning.encrypted_content.as_deref(),
                    provider,
                    backend,
                    &expected_origin,
                    signature_route,
                ) {
                    reasoning.encrypted_content = next;
                }
            }
            ConversationItem::Assistant(assistant) => {
                for tool_call in &mut assistant.tool_calls {
                    if let Some(next) = scoped_reasoning_payload(
                        tool_call.thought_signature.as_deref(),
                        provider,
                        backend,
                        &expected_origin,
                        signature_route,
                    ) {
                        tool_call.thought_signature = next;
                    }
                }
            }
            _ => {}
        }
    }
}

/// Construct an `rs::ReasoningItem` carrying a single `SummaryText`
/// part — the shape every non-Responses-API streaming consumer
/// (`stream/chat_completions`, `stream/messages`, `stream/responses`
/// fallback) synthesizes when adapting a non-typed reasoning string to
/// the sibling-`Reasoning` data model.
///
/// `id` is left empty because none of the synthesizing paths carry a
/// stable upstream id; `encrypted_content` is `None` because the only
/// source of `encrypted_content` is the Responses API itself (which
/// hits the typed-`OutputItem::Reasoning` path, not this helper).
pub fn synthesized_reasoning_item(text: impl Into<String>) -> rs::ReasoningItem {
    rs::ReasoningItem {
        id: String::new(),
        summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
            text: text.into(),
        })],
        content: None,
        encrypted_content: None,
        status: None,
    }
}

/// Splice a streaming-fallback reasoning text into a `Vec<ConversationItem>`
/// produced by `response_to_conversation_items`.
///
/// Called by `stream_responses` when the final non-streaming `Response`
/// arrives without `content` / `summary` populated but reasoning deltas
/// were observed mid-stream. Behavior:
///
/// - If any existing `Reasoning` sibling already carries text, leave
///   `items` untouched (the deltas are redundant).
/// - Otherwise, if there is a `Reasoning` sibling with no text, append
///   a `SummaryText` part to it (avoids introducing a phantom sibling).
/// - Otherwise, insert a new `Reasoning(synthesized_reasoning_item(text))`
///   immediately before the trailing `Assistant`.
pub fn inject_streaming_reasoning_fallback(items: &mut Vec<ConversationItem>, text: String) {
    if text.is_empty() {
        return;
    }
    let any_with_text = items.iter().any(|i| match i {
        ConversationItem::Reasoning(reasoning) => !reasoning_item_text(reasoning).is_empty(),
        _ => false,
    });
    if any_with_text {
        return;
    }
    if let Some(idx) = items
        .iter()
        .position(|i| matches!(i, ConversationItem::Reasoning(_)))
    {
        if let ConversationItem::Reasoning(r) = &mut items[idx] {
            r.summary
                .push(rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text,
                }));
        }
        return;
    }
    let pos = items
        .iter()
        .rposition(|i| matches!(i, ConversationItem::Assistant(_)))
        .unwrap_or(items.len());
    items.insert(
        pos,
        ConversationItem::Reasoning(synthesized_reasoning_item(text)),
    );
}

/// Restore streamed reasoning summaries onto the exact reasoning output item
/// that produced them when the terminal `Response` omits summary content.
///
/// Each tuple is `(output_index, item_id, summary_parts)`. `summary_index` has
/// already been used by the caller to order `summary_parts`; it is scoped to
/// one reasoning item and therefore must never be merged across item IDs.
/// Terminal response content remains authoritative when it is present.
pub fn inject_streaming_reasoning_summary_fallbacks(
    items: &mut Vec<ConversationItem>,
    summaries: Vec<(u32, String, Vec<String>)>,
) {
    for (_output_index, item_id, summary_parts) in summaries {
        let summary_parts = summary_parts
            .into_iter()
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>();
        if summary_parts.is_empty() {
            continue;
        }

        if let Some(reasoning) = items.iter_mut().find_map(|item| match item {
            ConversationItem::Reasoning(reasoning) if reasoning.id == item_id => Some(reasoning),
            _ => None,
        }) {
            let has_terminal_text = reasoning.summary.iter().any(|part| match part {
                rs::SummaryPart::SummaryText(text) => !text.text.is_empty(),
            });
            if !has_terminal_text {
                reasoning.summary.extend(
                    summary_parts
                        .into_iter()
                        .map(|text| rs::SummaryPart::SummaryText(rs::SummaryTextContent { text })),
                );
            }
            continue;
        }

        let mut reasoning = synthesized_reasoning_item(String::new());
        reasoning.id = item_id;
        reasoning.summary = summary_parts
            .into_iter()
            .map(|text| rs::SummaryPart::SummaryText(rs::SummaryTextContent { text }))
            .collect();
        let pos = items
            .iter()
            .rposition(|item| matches!(item, ConversationItem::Assistant(_)))
            .unwrap_or(items.len());
        items.insert(pos, ConversationItem::Reasoning(reasoning));
    }
}

/// Reconstruct sibling `Reasoning` + `BackendToolCall` items from a
/// legacy chat-history row's raw JSON.
///
/// Legacy sessions stored reasoning either inline on the assistant
/// item (`AssistantItem.reasoning: Option<ReasoningContent>`) or, for
/// earlier backend-search sessions, in `AssistantItem.raw_output:
/// Option<Vec<serde_json::Value>>` (the full ordered Responses-API output
/// list including N parallel `tco_*` blobs). In the current format those fields no
/// longer exist on `AssistantItem`, so serde silently drops them on
/// deserialize. This function recovers them as sibling
/// `ConversationItem::Reasoning(_)` / `BackendToolCall(_)` items that
/// should be inserted immediately *before* the resulting assistant in the
/// loaded conversation — matching the order
/// `response_to_conversation_items` would emit if the new binary had
/// captured the original response.
///
/// Returns an empty `Vec` for non-assistant rows, already-current-format
/// rows, and rows with no recoverable reasoning data.
///
/// ## Dedup with sibling `BackendToolCall` rows
///
/// `BackendToolCall` was already a sibling variant in legacy rows, so the
/// same web-search / x-search / code-interpreter call can appear *both*
/// as a sibling line *and* inside the following assistant's
/// `raw_output`. The caller threads `sibling_btc_ids_seen` across calls
/// (updating it when it sees a `BackendToolCall` row in the JSONL stream)
/// so we don't double-emit. We also write any newly-emitted ids back
/// into the set so subsequent assistants don't re-emit.
///
/// ## Lossless fields preserved
///
/// `raw_output` path: the entry is the literal `rs::OutputItem` JSON, so
/// we round-trip it through `serde_json::from_value::<rs::OutputItem>`.
/// `id`, `summary`, `content`, `encrypted_content`, `status` all survive.
///
/// Singular `reasoning` path: builds a synthetic `rs::ReasoningItem`
/// from the legacy `ReasoningContent { text, encrypted, id }`. `id` is
/// preserved when present; Anthropic Thinking blocks never carried one
/// ([stream/messages.rs:340](crates/codegen/xai-grok-sampler/src/stream/messages.rs))
/// so the synthesized id is the empty string in that case.
///
/// v0 `ChatRequestMessage` path: top-level `reasoning_content: String`
/// becomes a single `SummaryText`-only sibling. No id / encrypted.
pub fn upgrade_legacy_reasoning(
    raw: &serde_json::Value,
    sibling_btc_ids_seen: &mut std::collections::HashSet<String>,
) -> Vec<ConversationItem> {
    let mut siblings: Vec<ConversationItem> = Vec::new();
    let Some(obj) = raw.as_object() else {
        return siblings;
    };

    // v1 assistant: type == "assistant"
    let is_v1_assistant = obj.get("type").and_then(|t| t.as_str()) == Some("assistant");
    // v0 assistant: role == "assistant" with top-level reasoning_content
    let is_v0_assistant = obj.get("role").and_then(|r| r.as_str()) == Some("assistant");

    if !is_v1_assistant && !is_v0_assistant {
        return siblings;
    }

    // Path A — v1 with `raw_output` (backend-search era). Expand each entry
    // as `rs::OutputItem` and lift Reasoning / backend-tool items to
    // siblings. `Message` / `FunctionCall` are already on the assistant
    // row (content / tool_calls), so skip them.
    if let Some(raw_output) = obj.get("raw_output").and_then(|v| v.as_array()) {
        for entry in raw_output {
            let Ok(item) = serde_json::from_value::<rs::OutputItem>(entry.clone()) else {
                continue;
            };
            match item {
                rs::OutputItem::Reasoning(r) => {
                    siblings.push(ConversationItem::Reasoning(r));
                }
                rs::OutputItem::WebSearchCall(ws) if sibling_btc_ids_seen.insert(ws.id.clone()) => {
                    siblings.push(ConversationItem::BackendToolCall(BackendToolCallItem {
                        kind: BackendToolKind::WebSearch(ws),
                    }));
                }
                rs::OutputItem::CustomToolCall(ct)
                    if sibling_btc_ids_seen.insert(ct.id.clone()) =>
                {
                    siblings.push(ConversationItem::BackendToolCall(BackendToolCallItem {
                        kind: BackendToolKind::XSearch(ct),
                    }));
                }
                rs::OutputItem::CodeInterpreterCall(ci)
                    if sibling_btc_ids_seen.insert(ci.id.clone()) =>
                {
                    siblings.push(ConversationItem::BackendToolCall(BackendToolCallItem {
                        kind: BackendToolKind::CodeInterpreter(ci),
                    }));
                }
                _ => {}
            }
        }
        // raw_output is the most fidelitous source; if it was present we
        // ignore singular `reasoning` (the two are mutually exclusive in
        // practice and raw_output is the superset).
        return siblings;
    }

    // Path B — v1 with singular `reasoning: ReasoningContent` (earlier
    // clients or chat-completions written as v1).
    if is_v1_assistant && let Some(reasoning) = obj.get("reasoning").and_then(|r| r.as_object()) {
        let text = reasoning.get("text").and_then(|t| t.as_str());
        let encrypted = reasoning.get("encrypted").and_then(|t| t.as_str());
        let id = reasoning
            .get("id")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();
        if let Some(item) = build_synthetic_reasoning(id, text, encrypted) {
            siblings.push(ConversationItem::Reasoning(item));
        }
        return siblings;
    }

    // Path C — v0 `ChatRequestMessage` with top-level `reasoning_content`.
    if is_v0_assistant
        && let Some(rc) = obj.get("reasoning_content").and_then(|t| t.as_str())
        && !rc.is_empty()
        && let Some(item) = build_synthetic_reasoning(String::new(), Some(rc), None)
    {
        siblings.push(ConversationItem::Reasoning(item));
    }

    siblings
}

/// Build a `rs::ReasoningItem` from legacy text / encrypted strings.
/// Returns `None` when there's nothing to preserve.
fn build_synthetic_reasoning(
    id: String,
    text: Option<&str>,
    encrypted: Option<&str>,
) -> Option<rs::ReasoningItem> {
    let text = text.filter(|t| !t.is_empty());
    let encrypted = encrypted.filter(|e| !e.is_empty());
    if text.is_none() && encrypted.is_none() {
        return None;
    }
    let summary = match text {
        Some(t) => vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
            text: t.to_string(),
        })],
        None => Vec::new(),
    };
    Some(rs::ReasoningItem {
        id,
        summary,
        content: None,
        encrypted_content: encrypted.map(String::from),
        status: None,
    })
}

impl UserItem {
    /// Add an image to this user message
    pub fn add_image(&mut self, url: impl Into<String>) {
        self.content.push(ContentPart::Image {
            url: Arc::<str>::from(url.into()),
        });
    }
}

impl AssistantItem {
    /// Set the model ID for this assistant message
    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = Some(model_id.into());
        self
    }
}

impl ConversationItem {
    /// Set the model ID if this is an assistant message. No-op for other types.
    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        if let Self::Assistant(ref mut a) = self {
            a.model_id = Some(model_id.into());
        }
        self
    }

    /// Mark this message as the genuine user turn that directly followed a
    /// user-interrupted turn (see [`PriorTurnInterrupt`]). No-op for any
    /// non-`User` variant, so callers can apply it unconditionally.
    pub fn set_prior_turn_interrupt(&mut self, interrupt: PriorTurnInterrupt) {
        if let Self::User(u) = self {
            u.prior_turn_interrupt = Some(interrupt);
        }
    }

    /// Record the prompt-turn index this user item starts (see
    /// [`UserItem::prompt_index`]). No-op for any non-`User` variant, so
    /// callers can apply it unconditionally.
    pub fn set_prompt_index(&mut self, prompt_index: usize) {
        if let Self::User(u) = self {
            u.prompt_index = Some(prompt_index);
        }
    }
}

// ============================================================================
// Conversion: ConversationItem <-> ChatRequestMessage
// ============================================================================

impl From<ChatRequestMessage> for ConversationItem {
    fn from(msg: ChatRequestMessage) -> Self {
        match msg.role {
            Role::System => ConversationItem::System(SystemItem {
                content: Arc::<str>::from(msg.text_content()),
            }),
            Role::User => {
                let parts = msg
                    .content
                    .blocks()
                    .into_iter()
                    .map(|block| match block {
                        ChatContentBlock::Text { text } => ContentPart::Text {
                            text: Arc::<str>::from(text),
                        },
                        ChatContentBlock::ImageUrl { image_url } => ContentPart::Image {
                            url: Arc::<str>::from(image_url.url),
                        },
                        ChatContentBlock::File { file } => ContentPart::File {
                            filename: file.filename.map(Arc::<str>::from),
                            url: Arc::<str>::from(
                                file.file_data.or(file.file_url).unwrap_or_default(),
                            ),
                        },
                    })
                    .collect();
                ConversationItem::User(UserItem {
                    content: parts,
                    synthetic_reason: None,
                    ..Default::default()
                })
            }
            Role::Assistant => {
                // Note: chat-completions `reasoning_content` (plain text) is
                // dropped here. Reasoning is modelled as a sibling
                // `ConversationItem::Reasoning(_)` item, but this single-
                // item conversion has no way to emit a sibling alongside the
                // assistant. Callers that need reasoning continuity should
                // construct the conversation directly via the Responses API
                // path (`response_to_conversation_items`).
                let content = msg.text_content();
                let model_id = msg.model_id;

                let tool_calls: Vec<ToolCall> = msg
                    .tool_calls
                    .into_iter()
                    .map(|tc| ToolCall {
                        id: Arc::<str>::from(tc.id.unwrap_or_default()),
                        name: tc.function.name,
                        arguments: Arc::<str>::from(tc.function.arguments),
                        thought_signature: None,
                    })
                    .collect();

                ConversationItem::Assistant(AssistantItem {
                    content: Arc::<str>::from(content),
                    tool_calls,
                    model_id,
                    model_fingerprint: None,
                    reasoning_effort: None,
                })
            }
            Role::Tool => {
                let content = msg.text_content();
                ConversationItem::ToolResult(ToolResultItem {
                    tool_call_id: msg.tool_call_id.unwrap_or_default(),
                    content: Arc::<str>::from(content),
                    images: Vec::new(),
                    ordered_content: Vec::new(),
                })
            }
        }
    }
}

/// Truncate `s` to at most `max_bytes` bytes, walking back to a valid UTF-8
/// char boundary if the cut would fall in the middle of a multi-byte sequence.
///
/// Plain byte-index slicing (`&s[..n]`) panics when `n` lands inside a
/// multi-byte character.  Tool-call arguments often contain non-ASCII content
/// (file paths with CJK characters, `old_string`/`new_string` with accented
/// letters or emoji), so this helper must be used whenever we take a prefix
/// of an argument string.
///
/// This is `pub` so downstream crates (`xai-grok-shell`) can re-use it
/// without duplicating the logic (R3).
pub fn truncate_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Validate that `arguments` is valid JSON.  If it is not, return `"{}"` and
/// log a warning.
///
/// Some models (e.g. kimi-k2.5 via OpenRouter) occasionally emit malformed
/// JSON in tool-call arguments — for example a missing opening `"` before a
/// key name.  When such a call is stored in the conversation history and then
/// re-sent to a provider that validates `function.arguments` as JSON (rather
/// than treating it as an opaque string), the provider rejects the **entire**
/// request with a 400 error, breaking all subsequent turns.
///
/// Replacing the broken arguments with `"{}"` is safe: the call already
/// failed (the matching `tool_result` will carry the parse-error message), so
/// the model has full context to recover.  The alternative — letting every
/// retry hit the same deterministic 400 — is far worse.
///
/// ## Conversation history note
///
/// After sanitization, the stored `ConversationItem::Assistant` will show
/// `arguments = "{}"` while the corresponding `ConversationItem::ToolResult`
/// (generated by `build_tool_parse_error_message`) still contains the
/// original broken arguments.  This is intentional: the tool_result is the
/// model-visible record; `"{}"` is only the wire representation sent to the
/// provider to prevent a 400.
fn sanitize_tool_arguments(id: &str, name: &str, arguments: Arc<str>) -> Arc<str> {
    if codex_private_function_arguments(id, name) {
        return Arc::from("{}");
    }
    // Use `IgnoredAny` instead of `serde_json::Value`: we only need to know
    // whether the JSON is valid, not build a DOM.  `IgnoredAny` validates
    // structure without allocating any data, making this zero-cost on the
    // hot path (every tool call in every provider request).
    if serde_json::from_str::<serde::de::IgnoredAny>(&arguments).is_err() {
        tracing::warn!(
            tool_call_id = id,
            tool_name = name,
            args_preview = truncate_bytes(&arguments, 200),
            "Tool call has invalid JSON arguments; replacing with {{}} to prevent provider 400"
        );
        Arc::<str>::from("{}")
    } else {
        arguments
    }
}

/// Convert a single non-`Reasoning` [`ConversationItem`] into the
/// chat-completions wire format.
///
/// `Reasoning` is intentionally unsupported: it has no single-item Chat
/// Completions equivalent (the wire format only carries `reasoning_content`
/// *on the following assistant message*, which a single item can't see).
/// Callers that need reasoning folded in must either use
/// [`conversation_to_chat_messages`] (the batch path) or thread the
/// reasoning onto the following assistant themselves; both filter out
/// `Reasoning` items before reaching this function, so the `Reasoning` arm
/// below is structurally unreachable.
///
/// Replaces the old `From<ConversationItem> for ChatRequestMessage` impl,
/// which `panic!`ed on a lone `Reasoning` item and could be tripped
/// implicitly via `.into()`.
pub fn conversation_item_to_chat_message(item: ConversationItem) -> ChatRequestMessage {
    match item {
        ConversationItem::System(s) => ChatRequestMessage::system(s.content.as_ref()),
        ConversationItem::User(u) => {
            let has_non_text = u
                .content
                .iter()
                .any(|p| matches!(p, ContentPart::Image { .. } | ContentPart::File { .. }));
            // if the user message does not contain images, prefer to collapse the content into a single text block
            // this is aligned with the legacy behavior before introducing the blocks support
            let content = if !has_non_text {
                let text = u
                    .content
                    .iter()
                    .filter_map(|p| match p {
                        ContentPart::Text { text } => Some(text.as_ref()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                MessageContent::Text(text)
            } else {
                let blocks: Vec<ChatContentBlock> = u
                    .content
                    .into_iter()
                    .map(|part| match part {
                        ContentPart::Text { text } => ChatContentBlock::Text {
                            text: text.as_ref().to_owned(),
                        },
                        ContentPart::Image { url } => ChatContentBlock::ImageUrl {
                            image_url: ImageUrl {
                                url: url.as_ref().to_owned(),
                            },
                        },
                        ContentPart::File { filename, url } => {
                            let url = url.as_ref().to_owned();
                            let is_data = url.starts_with("data:");
                            ChatContentBlock::File {
                                file: crate::ChatFilePart {
                                    filename: filename
                                        .as_ref()
                                        .map(|name| name.as_ref().to_owned()),
                                    file_data: is_data.then(|| url.clone()),
                                    file_url: (!is_data).then_some(url),
                                },
                            }
                        }
                    })
                    .collect();
                MessageContent::Blocks(blocks)
            };
            ChatRequestMessage {
                role: Role::User,
                content,
                name: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                model_id: None,
                reasoning_content: None,
                reasoning: None,
                extra_content: None,
            }
        }
        ConversationItem::Assistant(a) => {
            let tool_calls: Vec<ToolCallRequest> = a
                .tool_calls
                .into_iter()
                .map(|tc| {
                    let arguments = sanitize_tool_arguments(&tc.id, &tc.name, tc.arguments.clone());
                    let mut request =
                        ToolCallRequest::function(tc.name, arguments.as_ref().to_owned())
                            .with_id(tc.id.as_ref().to_owned());
                    if let Some(signature) = tc
                        .thought_signature
                        .as_deref()
                        .filter(|value| !value.is_empty())
                    {
                        request.extra_content = Some(google_thought_signature_extra(signature));
                    }
                    request
                })
                .collect();

            // Reasoning is no longer stored on AssistantItem; the
            // chat-completions wire path that wants `reasoning_content`
            // filled in should use `conversation_to_chat_messages` instead
            // of this per-item conversion, since reasoning lives as
            // preceding sibling items.
            ChatRequestMessage {
                role: Role::Assistant,
                content: MessageContent::Text(a.content.as_ref().to_owned()),
                name: None,
                tool_calls,
                tool_call_id: None,
                model_id: a.model_id,
                reasoning_content: None,
                reasoning: None,
                extra_content: None,
            }
        }
        ConversationItem::ToolResult(t) => {
            if !t.ordered_content.is_empty() {
                let blocks = t
                    .ordered_content
                    .into_iter()
                    .map(|part| match part {
                        CustomToolOutputContent::Text { text } => ChatContentBlock::Text {
                            text: text.as_ref().to_owned(),
                        },
                        CustomToolOutputContent::Image { url, .. } => ChatContentBlock::ImageUrl {
                            image_url: ImageUrl {
                                url: url.as_ref().to_owned(),
                            },
                        },
                    })
                    .collect();
                ChatRequestMessage {
                    role: Role::Tool,
                    content: MessageContent::Blocks(blocks),
                    name: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(t.tool_call_id),
                    model_id: None,
                    reasoning_content: None,
                    reasoning: None,
                    extra_content: None,
                }
            } else if t.images.is_empty() {
                ChatRequestMessage::tool(t.tool_call_id, t.content.as_ref().to_owned())
            } else {
                let mut blocks = vec![ChatContentBlock::Text {
                    text: t.content.as_ref().to_owned(),
                }];
                for img in t.images {
                    if let ContentPart::Image { url } = img {
                        blocks.push(ChatContentBlock::ImageUrl {
                            image_url: ImageUrl {
                                url: url.as_ref().to_owned(),
                            },
                        });
                    }
                }
                ChatRequestMessage {
                    role: Role::Tool,
                    content: MessageContent::Blocks(blocks),
                    name: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(t.tool_call_id),
                    model_id: None,
                    reasoning_content: None,
                    reasoning: None,
                    extra_content: None,
                }
            }
        }
        ConversationItem::CustomToolOutput(output) => {
            let has_non_text = output
                .content
                .iter()
                .any(|part| matches!(part, CustomToolOutputContent::Image { .. }));
            let content = if output.content.len() == 1 && !has_non_text {
                match &output.content[0] {
                    CustomToolOutputContent::Text { text } => {
                        MessageContent::Text(text.as_ref().to_owned())
                    }
                    CustomToolOutputContent::Image { .. } => unreachable!(),
                }
            } else {
                MessageContent::Blocks(
                    output
                        .content
                        .iter()
                        .map(|part| match part {
                            CustomToolOutputContent::Text { text } => ChatContentBlock::Text {
                                text: text.as_ref().to_owned(),
                            },
                            CustomToolOutputContent::Image { url, .. } => {
                                ChatContentBlock::ImageUrl {
                                    image_url: ImageUrl {
                                        url: url.as_ref().to_owned(),
                                    },
                                }
                            }
                        })
                        .collect(),
                )
            };
            ChatRequestMessage {
                role: Role::Tool,
                content,
                name: output.name,
                tool_calls: Vec::new(),
                tool_call_id: Some(output.call_id),
                model_id: None,
                reasoning_content: None,
                reasoning: None,
                extra_content: None,
            }
        }
        // Backend tool calls have no Chat Completions equivalent.
        // Emit a synthetic assistant message so the model sees context
        // about what was searched, without breaking the message sequence.
        ConversationItem::BackendToolCall(b) => ChatRequestMessage {
            role: match &b.kind {
                BackendToolKind::CodexRawInput(raw) => raw.placeholder_role(),
                _ => Role::Assistant,
            },
            content: MessageContent::Text(b.text_summary()),
            name: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            model_id: None,
            reasoning_content: None,
            reasoning: None,
            extra_content: None,
        },
        // Unreachable: `conversation_to_chat_messages` (the only caller)
        // folds `Reasoning` siblings into the following assistant and
        // never passes one to this function.
        ConversationItem::Reasoning(_) => unreachable!(
            "conversation_to_chat_messages folds Reasoning siblings; \
                 conversation_item_to_chat_message is never called with one"
        ),
    }
}

/// Convert a sequence of [`ConversationItem`]s into the chat-completions
/// wire format, joining each run of `Reasoning` siblings into the
/// `reasoning_content` of the following `Assistant` message. An intervening
/// `BackendToolCall` (emitted as its own synthetic assistant message) does
/// not break this fold, so the canonical
/// `[Reasoning, BackendToolCall, Assistant]` turn keeps its reasoning; any
/// other intervening item (user / tool result) clears it.
///
/// `Reasoning` items not followed by an `Assistant` (e.g. trailing
/// reasoning from a canceled response, or reasoning orphaned by an
/// intervening user turn) are dropped. This is the canonical
/// `ConversationItem` → `ChatRequestMessage` conversion for the
/// chat-completions backend; it attaches reasoning to the right assistant
/// turn (there is intentionally no public single-item conversion, since a
/// lone `Reasoning` item has no chat-completions equivalent).
pub fn conversation_to_chat_messages(items: Vec<ConversationItem>) -> Vec<ChatRequestMessage> {
    let mut out: Vec<ChatRequestMessage> = Vec::with_capacity(items.len());
    let mut pending_reasoning: Vec<String> = Vec::new();
    let mut pending_thought_signature: Option<String> = None;

    for item in items {
        match item {
            ConversationItem::Reasoning(r) => {
                let text = reasoning_item_text(&r);
                if !text.is_empty() {
                    pending_reasoning.push(text);
                }
                if let Some(signature) = r
                    .encrypted_content
                    .as_deref()
                    .filter(|value| !value.is_empty())
                {
                    pending_thought_signature = Some(signature.to_owned());
                }
            }
            ConversationItem::Assistant(_) => {
                let mut msg = conversation_item_to_chat_message(item);
                if !pending_reasoning.is_empty() {
                    msg.reasoning_content = Some(pending_reasoning.join("\n\n"));
                    pending_reasoning.clear();
                }
                if let Some(signature) = pending_thought_signature.take() {
                    let extra = google_thought_signature_extra(&signature);
                    if let Some(first_call) = msg
                        .tool_calls
                        .iter_mut()
                        .find(|call| call.extra_content.is_none())
                    {
                        first_call.extra_content = Some(extra);
                    } else if msg.tool_calls.is_empty() {
                        msg.extra_content = Some(extra);
                    }
                }
                out.push(msg);
            }
            ConversationItem::BackendToolCall(_) => {
                // A backend tool call sits between the reasoning and the
                // assistant in the canonical `[Reasoning, BackendToolCall,
                // Assistant]` turn ordering. Emit its synthetic assistant
                // message but keep `pending_reasoning` intact so it still
                // folds onto the following assistant — matching the Responses
                // API path, which preserves reasoning across backend tool
                // calls.
                out.push(conversation_item_to_chat_message(item));
            }
            other => {
                // Trailing reasoning is held until the next assistant;
                // intervening user/tool messages clear it, matching the
                // pre-refactor behavior where reasoning lived on the
                // immediately-following assistant turn only.
                pending_reasoning.clear();
                pending_thought_signature = None;
                out.push(conversation_item_to_chat_message(other));
            }
        }
    }

    out
}

// ============================================================================
// Conversion: ChatResponseMessage -> ConversationItem
// ============================================================================

impl From<ChatResponseMessage> for ConversationItem {
    fn from(msg: ChatResponseMessage) -> Self {
        // Response messages are always from the assistant.
        //
        // Note: chat-completions `reasoning_content` (plain text) is dropped
        // here. Reasoning is modelled as a sibling
        // `ConversationItem::Reasoning(_)` item which this single-item
        // conversion cannot emit. The streaming chat-completions consumer
        // ([crates/codegen/xai-grok-sampler/src/stream/chat_completions.rs])
        // synthesizes a sibling Reasoning item directly into the
        // conversation; this `From` impl is only used in tests and legacy
        // paths.
        let content = msg.content.unwrap_or_default();

        let tool_calls: Vec<ToolCall> = msg
            .tool_calls
            .into_iter()
            .map(|tc| ToolCall {
                id: Arc::<str>::from(tc.id),
                name: tc.function.name,
                arguments: Arc::<str>::from(tc.function.arguments),
                thought_signature: tc
                    .extra_content
                    .as_ref()
                    .and_then(google_thought_signature_from_extra)
                    .map(str::to_owned),
            })
            .collect();

        ConversationItem::Assistant(AssistantItem {
            content: Arc::<str>::from(content),
            tool_calls,
            model_id: None,
            model_fingerprint: None,
            reasoning_effort: None,
        })
    }
}

// ============================================================================
// Conversion: rs::Response (Responses API) -> ConversationItem
// ============================================================================

/// Convert a Responses API `Response` into a flat ordered list of
/// `ConversationItem`s, mirroring the shape of `response.output`.
///
/// Returns the items in the **exact order they were emitted** by the model:
/// interleaved `Reasoning`, `BackendToolCall`, and finally a single
/// `Assistant` item carrying accumulated text + client-executable
/// `FunctionCall`s. Byte-stable replay of this ordering on the next turn
/// is what keeps the server-side prefix KV-cache hot.
///
/// All N parallel `tco_*` reasoning items from a single response round-trip
/// losslessly as N sibling `Reasoning` items — there is no longer a
/// last-write-wins `Option<ReasoningContent>` collapse on the assistant.
pub fn response_to_conversation_items(response: rs::Response) -> Vec<ConversationItem> {
    response_to_conversation_items_with_client_custom_tools(response, &[])
}

/// Responses conversion with request-scoped knowledge of client-executed
/// custom tools. xAI backend search also arrives as `CustomToolCall`, so the
/// declaration names are the authoritative discriminator: matching calls join
/// the trailing assistant's executable tool calls; all others retain the
/// historical backend x_search representation.
pub fn response_to_conversation_items_with_client_custom_tools(
    response: rs::Response,
    client_custom_tool_names: &[String],
) -> Vec<ConversationItem> {
    let model_id = response.model.clone();
    let model_fingerprint = response
        .metadata
        .as_ref()
        .and_then(|m| m.get("system_fingerprint"))
        .cloned()
        .filter(|s| !s.is_empty());
    // The server echoes the applied reasoning config; record the effort with
    // the same per-response provenance as `model`/`system_fingerprint`.
    let reasoning_effort = response
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.clone())
        .map(crate::ReasoningEffort::from_responses_api);

    let mut items: Vec<ConversationItem> = Vec::with_capacity(response.output.len() + 1);
    let mut content = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut backend_tool_count: usize = 0;

    for item in response.output {
        match item {
            rs::OutputItem::Message(msg) => {
                // Accumulate output text into the trailing Assistant item;
                // there is at most one Message per response in practice.
                for content_part in msg.content {
                    if let rs::OutputMessageContent::OutputText(text_content) = content_part {
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(&text_content.text);
                    }
                }
            }
            rs::OutputItem::FunctionCall(fc) => {
                // Client-side tool calls aggregate into the trailing
                // Assistant item — they are NOT separate siblings because
                // their lifecycle is tied to the assistant turn (a
                // ToolResult must follow each one in conversation order).
                tool_calls.push(ToolCall {
                    id: Arc::<str>::from(fc.call_id),
                    name: fc.name,
                    arguments: Arc::<str>::from(fc.arguments),
                    thought_signature: None,
                });
            }
            rs::OutputItem::Reasoning(r) => {
                // Each reasoning item — real `rs_*` from the model and
                // `tco_*` encrypted blobs from parallel backend tool
                // calls — is emitted as its own sibling, preserving order.
                items.push(ConversationItem::Reasoning(r));
            }
            rs::OutputItem::Compaction(compaction) => {
                // Remote compaction v2 emits its encrypted replacement as a
                // normal Responses output item. Keep the provider payload
                // opaque and in-order so it can be replayed exactly on the
                // next Codex turn. async-openai requires an `id` even though
                // the wire permits it to be absent; an empty typed-boundary
                // sentinel must never become a fabricated provider ID.
                let rs::CompactionBody {
                    id,
                    encrypted_content,
                    created_by,
                } = compaction;
                let local_id = if id.is_empty() {
                    format!("codex_compaction_{}", items.len())
                } else {
                    id.clone()
                };
                let mut raw = serde_json::json!({
                    "type": "compaction",
                    "encrypted_content": encrypted_content,
                });
                if !id.is_empty() {
                    raw["id"] = serde_json::Value::String(id);
                }
                if let Some(created_by) = created_by {
                    raw["created_by"] = serde_json::Value::String(created_by);
                }
                backend_tool_count += 1;
                items.push(ConversationItem::BackendToolCall(BackendToolCallItem {
                    kind: BackendToolKind::CodexRawInput(CodexRawInputItem {
                        id: local_id,
                        raw,
                        cross_provider_fallback: None,
                    }),
                }));
            }
            // Backend-executed tools: the server already ran these and
            // fed results into the model's context. We capture them as
            // BackendToolCall siblings so they're persisted and sent back
            // on subsequent turns for context continuity.
            rs::OutputItem::WebSearchCall(ws) => {
                backend_tool_count += 1;
                items.push(ConversationItem::BackendToolCall(BackendToolCallItem {
                    kind: BackendToolKind::WebSearch(ws),
                }));
            }
            rs::OutputItem::CustomToolCall(ct) => {
                if client_custom_tool_names.iter().any(|name| name == &ct.name) {
                    tool_calls.push(ToolCall::custom(ct.call_id, ct.id, ct.name, ct.input));
                } else {
                    backend_tool_count += 1;
                    items.push(ConversationItem::BackendToolCall(BackendToolCallItem {
                        kind: BackendToolKind::XSearch(ct),
                    }));
                }
            }
            rs::OutputItem::CodeInterpreterCall(ci) => {
                backend_tool_count += 1;
                items.push(ConversationItem::BackendToolCall(BackendToolCallItem {
                    kind: BackendToolKind::CodeInterpreter(ci),
                }));
            }
            rs::OutputItem::McpCall(_) => {
                backend_tool_count += 1;
            }
            _ => {}
        }
    }

    if backend_tool_count > 0 {
        tracing::info!(
            backend_tool_count,
            "response contained backend-executed tool calls"
        );
    }

    tracing::info!(model_id = %model_id, ?model_fingerprint, ?reasoning_effort, "response_to_conversation_items setting model metadata on AssistantItem");
    items.push(ConversationItem::Assistant(AssistantItem {
        content: Arc::<str>::from(content),
        tool_calls,
        model_id: Some(model_id),
        model_fingerprint,
        reasoning_effort,
    }));

    items
}

/// Preserve the exact replacement history returned by OpenAI's
/// `/responses/compact` endpoint.
///
/// Compact output is not a normal `Response`: it is an array of input-ready
/// `ResponseItem`s and can contain the provider-only `compaction` variant.
/// Treat each element as opaque, ordered context so a later Codex turn sends
/// it back byte-for-byte even when the local typed API dependency is older
/// than the server contract.
pub fn codex_compact_output_to_conversation_items(
    output: Vec<serde_json::Value>,
) -> std::result::Result<Vec<ConversationItem>, String> {
    let mut retained = Vec::new();
    for (index, raw) in output.into_iter().enumerate() {
        let object = raw
            .as_object()
            .ok_or_else(|| format!("compact output item {index} is not an object"))?;
        let item_type = object
            .get("type")
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("compact output item {index} has no type"))?;
        // Match codex-rs's post-endpoint retention boundary. Base developer
        // instructions are reattached locally, while transient reasoning and
        // tool plumbing from the compaction operation must not become live
        // conversation history.
        let keep = match item_type {
            "message" => matches!(
                object.get("role").and_then(serde_json::Value::as_str),
                Some("user" | "assistant")
            ),
            "agent_message" | "compaction" | "context_compaction" => true,
            _ => false,
        };
        if !keep {
            continue;
        }
        let provider_id = object
            .get("id")
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("codex_compact_{index}_{item_type}"));
        retained.push(ConversationItem::BackendToolCall(BackendToolCallItem {
            kind: BackendToolKind::CodexRawInput(CodexRawInputItem {
                id: provider_id,
                raw,
                cross_provider_fallback: None,
            }),
        }));
    }
    if retained.is_empty() {
        return Err("compact output contained no supported replacement history".to_owned());
    }
    Ok(retained)
}

// ============================================================================
// Conversion: ConversationRequest -> ChatCompletionRequest
// ============================================================================

const STRUCTURED_OUTPUT_SCHEMA_NAME: &str = "structured_output";

impl From<ConversationRequest> for ChatCompletionRequest {
    fn from(req: ConversationRequest) -> Self {
        let plugins = openrouter_plugins_for_request(&req);
        let extra_tool_entries = extra_tool_entries(&req.hosted_tools);
        // Uses the reasoning-aware helper so `Reasoning` siblings collapse
        // into `reasoning_content` on the following assistant rather than
        // being emitted as empty assistant messages.
        let messages: Vec<ChatRequestMessage> = conversation_to_chat_messages(req.items);

        let tools_is_empty = req.tools.is_empty();
        let tools: Option<Vec<ToolDefinition>> = if tools_is_empty {
            None
        } else {
            Some(
                req.tools
                    .into_iter()
                    .map(|t| ToolDefinition::function(t.name, t.description, t.parameters))
                    .collect(),
            )
        };

        // only set `tool_choice` when there are `tools` to avoid OpenAI client errors
        let tool_choice = req
            .tool_choice
            .filter(|_| !tools_is_empty)
            .and_then(|tc| match tc {
                ConversationToolChoice::Auto => Some(ToolChoice::auto()),
                ConversationToolChoice::None => Some(ToolChoice::none()),
                ConversationToolChoice::Required => Some(ToolChoice::required()),
                ConversationToolChoice::Function(name) => Some(ToolChoice::function(name)),
                // Native custom tools are Responses-only. Never misrepresent
                // one as a JSON function on Chat Completions.
                ConversationToolChoice::Custom(_) => None,
            });

        let response_format = req
            .json_schema
            .map(|schema| rs::ResponseFormat::JsonSchema {
                json_schema: rs::ResponseFormatJsonSchema {
                    description: None,
                    name: STRUCTURED_OUTPUT_SCHEMA_NAME.to_string(),
                    schema: Some(schema),
                    strict: Some(true),
                },
            });

        ChatCompletionRequest {
            model: req.model,
            messages,
            temperature: req.temperature,
            max_tokens: req.max_output_tokens,
            top_p: req.top_p,
            frequency_penalty: None,
            presence_penalty: None,
            user: None,
            tools,
            tool_choice,
            search_parameters: None,
            response_format,
            reasoning_effort: req.reasoning_effort,
            reasoning: None,
            thinking: None,
            service_tier: req.service_tier,
            prompt_cache_key: req.prompt_cache_key,
            session_id: None,
            tool_stream: None,
            x_grok_conv_id: req.x_grok_conv_id,
            x_grok_req_id: req.x_grok_req_id,
            x_grok_session_id: req.x_grok_session_id,
            x_grok_cache_affinity_id: req.x_grok_cache_affinity_id,
            x_grok_turn_idx: req.x_grok_turn_idx,
            x_grok_transient_retry: req.x_grok_transient_retry,
            x_grok_agent_id: req.x_grok_agent_id,
            x_grok_deployment_id: req.x_grok_deployment_id,
            x_grok_user_id: req.x_grok_user_id,
            extra_tool_entries,
            plugins,
            wire_capabilities: crate::ModelWireCapabilities::default(),
            trace: None,
        }
    }
}

/// OpenRouter `file-parser` plugin when the conversation carries a PDF.
pub fn openrouter_file_parser_plugin() -> serde_json::Value {
    serde_json::json!({ "id": "file-parser" })
}

pub fn conversation_has_pdf(req: &ConversationRequest) -> bool {
    req.items.iter().any(conversation_item_has_pdf)
}

fn conversation_item_has_pdf(item: &ConversationItem) -> bool {
    match item {
        ConversationItem::User(user) => user.content.iter().any(content_part_is_pdf),
        ConversationItem::ToolResult(result) => result.images.iter().any(content_part_is_pdf),
        _ => false,
    }
}

fn content_part_is_pdf(part: &ContentPart) -> bool {
    match part {
        ContentPart::File { filename, url } => {
            let name = filename.as_deref().unwrap_or("");
            name.rsplit('.')
                .next()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
                || url.contains("application/pdf")
                || url.to_ascii_lowercase().contains(".pdf")
        }
        _ => false,
    }
}

pub fn openrouter_plugins_for_request(req: &ConversationRequest) -> Option<Vec<serde_json::Value>> {
    conversation_has_pdf(req).then(|| vec![openrouter_file_parser_plugin()])
}

/// Gate OpenRouter `plugins` strictly to `ModelProvider::OpenRouter`.
pub fn openrouter_plugins_for_provider_request(
    req: &ConversationRequest,
    provider: crate::ModelProvider,
) -> Option<Vec<serde_json::Value>> {
    (provider == crate::ModelProvider::OpenRouter)
        .then(|| openrouter_plugins_for_request(req))
        .flatten()
}

// ============================================================================
// Conversion: ConversationRequest -> CreateResponse (Responses API)
// ============================================================================

impl From<&ConversationRequest> for rs::CreateResponse {
    fn from(req: &ConversationRequest) -> Self {
        let input = build_responses_input(req);
        let tools = build_responses_tools(req);

        let tool_choice = req.tool_choice.as_ref().map(|tc| match tc {
            ConversationToolChoice::Auto => rs::ToolChoiceParam::Mode(rs::ToolChoiceOptions::Auto),
            ConversationToolChoice::None => rs::ToolChoiceParam::Mode(rs::ToolChoiceOptions::None),
            ConversationToolChoice::Required => {
                rs::ToolChoiceParam::Mode(rs::ToolChoiceOptions::Required)
            }
            ConversationToolChoice::Function(name) => {
                rs::ToolChoiceParam::Function(rs::ToolChoiceFunction { name: name.clone() })
            }
            ConversationToolChoice::Custom(name) => {
                rs::ToolChoiceParam::Custom(rs::ToolChoiceCustom { name: name.clone() })
            }
        });

        let text = req
            .json_schema
            .as_ref()
            .map(|schema| rs::ResponseTextParam {
                format: rs::TextResponseFormatConfiguration::JsonSchema(
                    rs::ResponseFormatJsonSchema {
                        description: None,
                        name: STRUCTURED_OUTPUT_SCHEMA_NAME.to_string(),
                        schema: Some(schema.clone()),
                        strict: Some(true),
                    },
                ),
                verbosity: None,
            });

        rs::CreateResponse {
            background: None,
            conversation: None,
            include: req
                .hosted_tools
                .iter()
                .any(|tool| matches!(tool, HostedTool::WebSearch { .. }))
                .then_some(vec![rs::IncludeEnum::WebSearchCallActionSources]),
            input,
            instructions: None,
            max_output_tokens: req.max_output_tokens,
            max_tool_calls: None,
            metadata: None,
            model: req.model.clone(),
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: req.prompt_cache_key.clone(),
            prompt_cache_retention: None,
            reasoning: Some(rs::Reasoning {
                effort: req.reasoning_effort.map(|e| e.to_responses_api()),
                summary: Some(rs::ReasoningSummary::Concise),
            }),
            safety_identifier: None,
            service_tier: req
                .service_tier
                .as_deref()
                .and_then(crate::service_tier_to_responses_api),
            store: None,
            stream: None,
            stream_options: None,
            temperature: req.temperature,
            text,
            tool_choice,
            tools: if tools.is_empty() { None } else { Some(tools) },
            top_logprobs: None,
            top_p: req.top_p,
            truncation: None,
        }
    }
}

/// Build the [`rs::InputParam`] for a Responses API request.
///
/// Conversion is a straight 1:1 map: each [`ConversationItem`] becomes its
/// natural Responses-API input shape via [`conversation_item_to_input_items`].
/// Reasoning items are top-level siblings (not bundled into the assistant),
/// so they appear inline in the same order the model originally emitted —
/// which is what lets the server-side prefix KV-cache hit on repeat turns.
fn build_responses_input(req: &ConversationRequest) -> rs::InputParam {
    let items: Vec<rs::InputItem> = req
        .items
        .iter()
        .flat_map(conversation_item_to_input_items)
        .collect();
    rs::InputParam::Items(items)
}

/// Walk a serialized Responses API request body and inject the
/// `type: "reasoning_text"` discriminator that the API requires on
/// `reasoning.content[*]` items.
///
/// `async-openai`'s [`rs::ReasoningTextContent`] struct does not carry a
/// `type` field (only `text`), so its derived `Serialize` emits objects
/// shaped like `{"text": "..."}`. The Responses API rejects content items
/// without `type: "reasoning_text"` with a 400. This walker fixes that
/// post-serialization, scoped narrowly to reasoning items.
///
/// This is the last surviving piece of the old `raw_output` machinery,
/// kept because it papers over a real async-openai gap — not because it's
/// part of any placeholder dance. When upstream `ReasoningTextContent`
/// grows a `type` field, this function can be deleted.
pub fn patch_reasoning_text_types(body: &mut serde_json::Value) {
    let Some(input) = body.get_mut("input").and_then(|v| v.as_array_mut()) else {
        return;
    };
    for item in input.iter_mut() {
        if item.get("type").and_then(|t| t.as_str()) != Some("reasoning") {
            continue;
        }
        let Some(content) = item.get_mut("content").and_then(|c| c.as_array_mut()) else {
            continue;
        };
        for c in content.iter_mut() {
            if let Some(obj) = c.as_object_mut() {
                obj.entry("type")
                    .or_insert_with(|| serde_json::Value::String("reasoning_text".into()));
            }
        }
    }
}

/// Typed-boundary sentinel `action` for `web_search_call` items that arrive
/// without one. async-openai 0.33.1 requires `action` on every
/// `WebSearchToolCall`, while Codex can omit it — including on terminal
/// `response.output_item.done` frames. The sampler fills this exact sentinel
/// at the deserialization boundary; [`strip_sentinel_web_search_actions`]
/// removes it again before a request body reaches the wire, so the fabricated
/// action never replays to the provider.
pub fn sentinel_web_search_action_json() -> serde_json::Value {
    serde_json::json!({"type": "search", "query": ""})
}

/// True when a typed web-search action is the empty-search sentinel from
/// [`sentinel_web_search_action_json`]. An empty query carries no user-facing
/// or provider-facing signal, so misclassifying a genuine empty search is
/// harmless: replay strips a field the provider tolerates omitting.
pub fn is_sentinel_web_search_action(action: &rs::WebSearchToolCallAction) -> bool {
    matches!(
        action,
        rs::WebSearchToolCallAction::Search(search)
            if search.query.is_empty()
                && search.sources.as_ref().is_none_or(|sources| sources.is_empty())
    )
}

/// Remove the sentinel `action` from replayed `web_search_call` input items
/// after request serialization. Codex sent these items without an action;
/// round-tripping them the same way preserves wire fidelity, and the backend
/// accepts actionless items (it produced them).
pub fn strip_sentinel_web_search_actions(body: &mut serde_json::Value) {
    let Some(input) = body.get_mut("input").and_then(|v| v.as_array_mut()) else {
        return;
    };
    for item in input.iter_mut() {
        if item.get("type").and_then(|t| t.as_str()) != Some("web_search_call") {
            continue;
        }
        let is_sentinel = item.get("action").is_some_and(|action| {
            serde_json::from_value::<rs::WebSearchToolCallAction>(action.clone())
                .is_ok_and(|action| is_sentinel_web_search_action(&action))
        });
        if is_sentinel && let Some(obj) = item.as_object_mut() {
            obj.remove("action");
        }
    }
}

/// Convert a ConversationItem to Responses API InputItem(s)
fn custom_tool_output_content_to_responses(part: &CustomToolOutputContent) -> rs::InputContent {
    match part {
        CustomToolOutputContent::Text { text } => {
            rs::InputContent::InputText(rs::InputTextContent {
                text: text.as_ref().to_owned(),
            })
        }
        CustomToolOutputContent::Image { url, detail } => {
            rs::InputContent::InputImage(rs::InputImageContent {
                detail: detail.to_responses_api(),
                file_id: None,
                image_url: Some(url.as_ref().to_owned()),
            })
        }
    }
}

fn conversation_item_to_input_items(item: &ConversationItem) -> Vec<rs::InputItem> {
    match item {
        ConversationItem::System(s) => {
            // System messages become an EasyMessage with system role
            vec![rs::InputItem::EasyMessage(rs::EasyInputMessage {
                r#type: rs::MessageType::Message,
                role: rs::Role::System,
                content: rs::EasyInputContent::Text(s.content.as_ref().to_owned()),
            })]
        }
        ConversationItem::User(u) => {
            let content = content_parts_to_easy_input_content(&u.content);
            vec![rs::InputItem::EasyMessage(rs::EasyInputMessage {
                r#type: rs::MessageType::Message,
                role: rs::Role::User,
                content,
            })]
        }
        ConversationItem::Reasoning(r) => {
            // Reasoning items round-trip back to the Responses API in their
            // native typed form. `status` is output-only (the API rejects it
            // on input), so strip it before emission. Any still-prefixed
            // `ogenc:` / `ogsig:` payload was not unwrapped for this route and
            // must never leak onto the wire.
            let mut r = r.clone();
            r.status = None;
            if r.encrypted_content.as_deref().is_some_and(|v| {
                v.starts_with(ENCRYPTED_REASONING_PREFIX) || v.starts_with(THOUGHT_SIGNATURE_PREFIX)
            }) {
                r.encrypted_content = None;
            }
            vec![rs::InputItem::Item(rs::Item::Reasoning(r))]
        }
        ConversationItem::Assistant(a) => {
            let mut items = Vec::new();

            // Reasoning is no longer carried by AssistantItem — it lives as
            // a sibling `ConversationItem::Reasoning(_)` immediately before
            // this item (when applicable) and is emitted by its own arm.

            // Add text content as assistant message if present
            if !a.content.is_empty() {
                items.push(rs::InputItem::EasyMessage(rs::EasyInputMessage {
                    r#type: rs::MessageType::Message,
                    role: rs::Role::Assistant,
                    content: rs::EasyInputContent::Text(a.content.as_ref().to_owned()),
                }));
            }

            // Add each client-executable tool call in its native Responses
            // shape. Custom inputs are raw text and must never pass through
            // JSON argument sanitization.
            for tc in &a.tool_calls {
                if tc.is_custom() {
                    // `async_openai::CustomToolCall` is non-exhaustive, so
                    // construct it through its stable serde wire contract.
                    let custom_call: rs::CustomToolCall =
                        serde_json::from_value(serde_json::json!({
                            "call_id": tc.call_id(),
                            "input": tc.arguments.as_ref(),
                            "name": tc.name,
                            "id": tc.custom_item_id().unwrap_or(tc.call_id()),
                        }))
                        .expect("native custom tool call fields must satisfy the Responses schema");
                    items.push(rs::InputItem::Item(rs::Item::CustomToolCall(custom_call)));
                } else {
                    let arguments = sanitize_tool_arguments(&tc.id, &tc.name, tc.arguments.clone());
                    items.push(rs::InputItem::Item(rs::Item::FunctionCall(
                        rs::FunctionToolCall {
                            call_id: tc.call_id().to_owned(),
                            name: tc.name.clone(),
                            arguments: arguments.as_ref().to_owned(),
                            id: None,
                            status: None,
                        },
                    )));
                }
            }

            items
        }
        ConversationItem::ToolResult(t) => {
            if let Some((call_id, _)) = decode_custom_tool_call_id(&t.tool_call_id) {
                let output = if !t.ordered_content.is_empty() {
                    rs::CustomToolCallOutputOutput::List(
                        t.ordered_content
                            .iter()
                            .map(custom_tool_output_content_to_responses)
                            .collect(),
                    )
                } else if t.images.is_empty() {
                    rs::CustomToolCallOutputOutput::Text(t.content.as_ref().to_owned())
                } else {
                    let mut parts: Vec<rs::InputContent> =
                        vec![rs::InputContent::InputText(rs::InputTextContent {
                            text: t.content.as_ref().to_owned(),
                        })];
                    for img in &t.images {
                        if let ContentPart::Image { url } = img {
                            parts.push(rs::InputContent::InputImage(rs::InputImageContent {
                                detail: rs::ImageDetail::Auto,
                                file_id: None,
                                image_url: Some(url.as_ref().to_owned()),
                            }));
                        }
                    }
                    rs::CustomToolCallOutputOutput::List(parts)
                };
                return vec![rs::InputItem::Item(rs::Item::CustomToolCallOutput(
                    rs::CustomToolCallOutput {
                        call_id: call_id.to_owned(),
                        output,
                        id: None,
                    },
                ))];
            }
            // Tool results are sent as FunctionCallOutput items.
            // When images are present, use Content variant with text + image blocks.
            let output = if !t.ordered_content.is_empty() {
                rs::FunctionCallOutput::Content(
                    t.ordered_content
                        .iter()
                        .map(custom_tool_output_content_to_responses)
                        .collect(),
                )
            } else if t.images.is_empty() {
                rs::FunctionCallOutput::Text(t.content.as_ref().to_owned())
            } else {
                let mut parts: Vec<rs::InputContent> =
                    vec![rs::InputContent::InputText(rs::InputTextContent {
                        text: t.content.as_ref().to_owned(),
                    })];
                for img in &t.images {
                    if let ContentPart::Image { url } = img {
                        parts.push(rs::InputContent::InputImage(rs::InputImageContent {
                            detail: rs::ImageDetail::Auto,
                            file_id: None,
                            image_url: Some(url.as_ref().to_owned()),
                        }));
                    }
                }
                rs::FunctionCallOutput::Content(parts)
            };
            vec![rs::InputItem::Item(rs::Item::FunctionCallOutput(
                rs::FunctionCallOutputItemParam {
                    call_id: decode_codex_function_call_id(&t.tool_call_id)
                        .map(|(call_id, _)| call_id.to_owned())
                        .unwrap_or_else(|| t.tool_call_id.clone()),
                    output,
                    id: None,
                    status: None,
                },
            ))]
        }
        ConversationItem::CustomToolOutput(output) => {
            let wire_output =
                if let [CustomToolOutputContent::Text { text }] = output.content.as_slice() {
                    rs::CustomToolCallOutputOutput::Text(text.as_ref().to_owned())
                } else {
                    rs::CustomToolCallOutputOutput::List(
                        output
                            .content
                            .iter()
                            .map(custom_tool_output_content_to_responses)
                            .collect(),
                    )
                };
            vec![rs::InputItem::Item(rs::Item::CustomToolCallOutput(
                rs::CustomToolCallOutput {
                    call_id: output.call_id.clone(),
                    output: wire_output,
                    id: output.item_id.clone(),
                },
            ))]
        }
        ConversationItem::BackendToolCall(b) => {
            // Round-trip backend tool calls back to the Responses API as
            // their native item types, preserving full context continuity.
            vec![match &b.kind {
                BackendToolKind::WebSearch(ws) => {
                    rs::InputItem::Item(rs::Item::WebSearchCall(ws.clone()))
                }
                // `CustomToolCall` is only a persistence carrier for xAI's
                // backend-executed X Search. Letting that carrier serialize
                // directly would create an orphan client custom-tool call on
                // Codex, where neither an x_search tool definition nor a
                // matching output exists. Keep the generic typed request
                // provider-neutral and bounded; the xAI transport replaces
                // this exact slot with the native `x_search_call` wire item.
                BackendToolKind::XSearch(_) => rs::InputItem::EasyMessage(rs::EasyInputMessage {
                    r#type: rs::MessageType::Message,
                    role: rs::Role::Assistant,
                    content: rs::EasyInputContent::Text(
                        PROVIDER_NATIVE_SEARCH_REPLAY_SUMMARY.to_owned(),
                    ),
                }),
                BackendToolKind::CodeInterpreter(ci) => {
                    rs::InputItem::Item(rs::Item::CodeInterpreterCall(ci.clone()))
                }
                // async-openai does not model the `compaction` input item (or
                // future replacement-history variants). Emit one typed,
                // harmless placeholder here; the sampler replaces this exact
                // flattened input position with `item.raw` immediately after
                // request serialization and only for the Codex provider.
                BackendToolKind::CodexRawInput(raw) => {
                    rs::InputItem::EasyMessage(rs::EasyInputMessage {
                        r#type: rs::MessageType::Message,
                        role: raw.responses_placeholder_role(),
                        // A non-Codex request deliberately does not receive
                        // the opaque provider item. Give cross-provider model
                        // switches the safe retained-message summary instead
                        // of leaking encrypted JSON or losing all context.
                        content: rs::EasyInputContent::Text(raw.text_summary()),
                    })
                }
            }]
        }
    }
}

fn responses_input_file(filename: Option<&str>, url: &str) -> rs::InputContent {
    let mut body = serde_json::Map::new();
    if let Some(name) = filename.filter(|name| !name.is_empty()) {
        body.insert(
            "filename".to_owned(),
            serde_json::Value::String(name.to_owned()),
        );
    }
    if url.starts_with("data:") {
        body.insert(
            "file_data".to_owned(),
            serde_json::Value::String(url.to_owned()),
        );
    } else {
        body.insert(
            "file_url".to_owned(),
            serde_json::Value::String(url.to_owned()),
        );
    }
    rs::InputContent::InputFile(
        serde_json::from_value(serde_json::Value::Object(body))
            .expect("async-openai InputFileContent accepts filename plus file_url or file_data"),
    )
}

/// Convert ContentParts to Responses API EasyInputContent
fn content_parts_to_easy_input_content(parts: &[ContentPart]) -> rs::EasyInputContent {
    if parts.len() == 1
        && let ContentPart::Text { text } = &parts[0]
    {
        return rs::EasyInputContent::Text(text.as_ref().to_owned());
    }

    let items: Vec<rs::InputContent> = parts
        .iter()
        .map(|part| match part {
            ContentPart::Text { text } => rs::InputContent::InputText(rs::InputTextContent {
                text: text.as_ref().to_owned(),
            }),
            ContentPart::Image { url } => rs::InputContent::InputImage(rs::InputImageContent {
                image_url: Some(url.as_ref().to_owned()),
                file_id: None,
                detail: rs::ImageDetail::default(),
            }),
            ContentPart::File { filename, url } => {
                responses_input_file(filename.as_deref(), url.as_ref())
            }
        })
        .collect();

    rs::EasyInputContent::ContentList(items)
}

/// The request's client function tools plus `rs::Tool::Custom` hosted tools.
/// A function tool whose name collides with a backend-hosted tool is dropped,
/// because sending both is rejected as a duplicate, so the hosted tool wins.
///
/// `web_search` and `x_search` are not emitted here. Both ride the raw-JSON
/// [`extra_tool_entries`] channel instead.
fn build_responses_tools(req: &ConversationRequest) -> Vec<rs::Tool> {
    let mut tools: Vec<rs::Tool> = req
        .tools
        .iter()
        .filter(|t| {
            let collides = req.hosted_tools.iter().any(|h| h.wire_name() == t.name);
            if collides {
                tracing::warn!(
                    tool = %t.name,
                    "dropping function tool that collides with a backend-hosted tool"
                );
            }
            !collides
        })
        .map(|t| {
            rs::Tool::Function(rs::FunctionTool {
                name: t.name.clone(),
                description: t.description.clone(),
                parameters: Some(t.parameters.clone()),
                strict: None,
            })
        })
        .collect();

    for hosted in &req.hosted_tools {
        match hosted {
            HostedTool::ClientCustom(tool) => {
                tools.push(rs::Tool::Custom(rs::CustomToolParam {
                    name: tool.name.clone(),
                    description: tool.description.clone(),
                    format: tool.format.clone(),
                }));
            }
            // Hosted search and interpreter tools ride the raw-JSON
            // `extra_tool_entries` channel — see that function for why they
            // must not also be emitted as a typed `rs::Tool`.
            _ => {}
        }
    }

    tools
}

/// Every hosted tool that cannot ship as a typed `rs::Tool`, as a raw JSON
/// entry which the sampler client splices into the serialized `tools` array.
///
/// `x_search` rides this channel because it has no `rs::Tool` variant, and
/// `web_search` rides it because async_openai's `rs::WebSearchToolFilters`
/// models only `allowed_domains` and cannot carry `excluded_domains`. Emitting
/// either as a typed `rs::Tool` as well would send it twice, which the API
/// rejects as a duplicate; the JSON built here is byte-identical to the native
/// `rs::Tool::WebSearch` for the no-filter and allowlist-only cases.
/// `client_custom` is skipped because it ships as a typed `rs::Tool::Custom`.
/// Google `googleSearch` / `urlContext` are generateContent fields, not Chat
/// Completions or Responses tools-array entries, so they are omitted here.
pub fn extra_tool_entries(hosted_tools: &[HostedTool]) -> Vec<serde_json::Value> {
    let mut entries = Vec::new();
    for tool in hosted_tools {
        match tool {
            HostedTool::WebSearch { options } => {
                entries.push(match options {
                    Some(o) => o.to_tool_entry(),
                    None => WebSearchOptions::default().to_tool_entry(),
                });
            }
            HostedTool::XSearch { options } => {
                entries.push(match options {
                    Some(o) => o.to_tool_entry(),
                    None => XSearchOptions::default().to_tool_entry(),
                });
            }
            HostedTool::DeepSeekSearch => {
                entries.push(serde_json::json!({ "type": "deepseek_web_search" }));
                entries.push(serde_json::json!({ "type": "deepseek_read_url" }));
            }
            // Native generateContent tools. Google's OpenAI-compat Chat
            // Completions API only accepts function tools; splicing
            // `{ "type": "google_search" }` is invented and rejected.
            // Native mapping lives in `build_google_ai_studio_request`.
            HostedTool::GoogleSearch { .. } | HostedTool::UrlContext => {}
            HostedTool::OpenRouterWebSearch => {
                entries.push(serde_json::json!({
                    "type": "openrouter:web_search",
                    "parameters": { "engine": "auto" },
                }));
            }
            HostedTool::OpenRouterToolSearch => {
                entries.push(serde_json::json!({ "type": "openrouter:tool_search" }));
            }
            HostedTool::FileSearch => {
                entries.push(serde_json::json!({ "type": "file_search" }));
            }
            HostedTool::CodeInterpreter => {
                entries.push(serde_json::json!({ "type": "code_interpreter" }));
            }
            HostedTool::ImageGeneration => {
                entries.push(serde_json::json!({ "type": "image_generation" }));
            }
            HostedTool::ClientCustom(_) => {}
        }
    }
    entries
}

// ============================================================================
// ConversationRequest Builder
// ============================================================================

impl ConversationRequest {
    /// Create a new empty conversation request
    pub fn new() -> Self {
        Self::default()
    }

    /// Create from a list of conversation items
    pub fn from_items(items: Vec<ConversationItem>) -> Self {
        Self {
            items,
            ..Default::default()
        }
    }

    /// Add an item to the conversation
    pub fn push(&mut self, item: ConversationItem) {
        self.items.push(item);
    }

    /// Set the model
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set tools
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }

    /// Set tool choice
    pub fn with_tool_choice(mut self, choice: ConversationToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }

    /// Set temperature
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Set max output tokens
    pub fn with_max_output_tokens(mut self, max_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_tokens);
        self
    }

    /// Set conversation ID header
    pub fn with_conv_id(mut self, conv_id: impl Into<String>) -> Self {
        self.x_grok_conv_id = Some(conv_id.into());
        self
    }

    /// Set request ID header
    pub fn with_req_id(mut self, req_id: impl Into<String>) -> Self {
        self.x_grok_req_id = Some(req_id.into());
        self
    }

    pub fn with_json_schema(mut self, schema: serde_json::Value) -> Self {
        self.json_schema = Some(schema);
        self
    }
}

/// Calculate how many conversation items to keep so that everything from
/// prompt-turn `target_prompt_index` onward is dropped (the cut lands on the
/// user item that **started** that turn).
///
/// Counting is progressive:
/// - **Before the first** [`UserItem::prompt_index`]: legacy rules (first
///   marker-less non-synthetic is the `<user_info>` preamble; later
///   non-synthetics and [`SyntheticReason::starts_prompt_turn`] synthetics
///   are turns).
/// - **From the first marker onward**: only marked rows open turns; unmarked
///   mid-turn phantoms (bash / permission followup) never open a cut.
///
/// Exception: when the first marker's absolute index is **not** contiguous
/// with the unmarked prefix turn count (post-compaction rebuilds with high
/// absolute indices), fall back to pure marker mode so structural unmarked
/// rows in the rebuild prefix are not treated as historic turns.
pub fn conversation_truncate_for_prompt(
    conversation: &[ConversationItem],
    target_prompt_index: usize,
) -> usize {
    let first_marker = conversation.iter().find_map(|item| match item {
        ConversationItem::User(u) => u.prompt_index,
        _ => None,
    });

    let Some(first_marker_idx) = first_marker else {
        return conversation_truncate_legacy(conversation, target_prompt_index);
    };

    let unmarked_prefix_turns = count_legacy_turns_until_marker(conversation);
    if unmarked_prefix_turns != first_marker_idx {
        return conversation_truncate_markers_only(conversation, target_prompt_index);
    }

    conversation_truncate_progressive(conversation, target_prompt_index)
}

fn conversation_truncate_markers_only(
    conversation: &[ConversationItem],
    target_prompt_index: usize,
) -> usize {
    for (i, item) in conversation.iter().enumerate() {
        let ConversationItem::User(user) = item else {
            continue;
        };
        if let Some(idx) = user.prompt_index
            && idx >= target_prompt_index
        {
            return i;
        }
    }
    conversation.len()
}

fn conversation_truncate_legacy(
    conversation: &[ConversationItem],
    target_prompt_index: usize,
) -> usize {
    let mut next_unmarked_index = 0usize;
    let mut seen_unmarked_preamble = false;

    for (i, item) in conversation.iter().enumerate() {
        let ConversationItem::User(user) = item else {
            continue;
        };

        let effective_index = match &user.synthetic_reason {
            None if !seen_unmarked_preamble => {
                seen_unmarked_preamble = true;
                None
            }
            None => Some(next_unmarked_index),
            Some(reason) if reason.starts_prompt_turn() => Some(next_unmarked_index),
            Some(_) => None,
        };

        if let Some(idx) = effective_index {
            if idx >= target_prompt_index {
                return i;
            }
            next_unmarked_index = idx + 1;
        }
    }

    conversation.len()
}

/// Count legacy turns in the unmarked prefix (stops at the first marker).
fn count_legacy_turns_until_marker(conversation: &[ConversationItem]) -> usize {
    let mut turns = 0usize;
    let mut seen_unmarked_preamble = false;

    for item in conversation {
        let ConversationItem::User(user) = item else {
            continue;
        };
        if user.prompt_index.is_some() {
            break;
        }
        match &user.synthetic_reason {
            None if !seen_unmarked_preamble => {
                seen_unmarked_preamble = true;
            }
            None => turns += 1,
            Some(reason) if reason.starts_prompt_turn() => turns += 1,
            Some(_) => {}
        }
    }
    turns
}

fn conversation_truncate_progressive(
    conversation: &[ConversationItem],
    target_prompt_index: usize,
) -> usize {
    let mut next_unmarked_index = 0usize;
    let mut seen_unmarked_preamble = false;
    let mut seen_marker = false;

    for (i, item) in conversation.iter().enumerate() {
        let ConversationItem::User(user) = item else {
            continue;
        };

        let effective_index = if let Some(idx) = user.prompt_index {
            seen_marker = true;
            Some(idx)
        } else if seen_marker {
            None
        } else {
            match &user.synthetic_reason {
                None if !seen_unmarked_preamble => {
                    seen_unmarked_preamble = true;
                    None
                }
                None => Some(next_unmarked_index),
                Some(reason) if reason.starts_prompt_turn() => Some(next_unmarked_index),
                Some(_) => None,
            }
        };

        if let Some(idx) = effective_index {
            if idx >= target_prompt_index {
                return i;
            }
            if user.prompt_index.is_none() {
                next_unmarked_index = idx + 1;
            }
        }
    }

    conversation.len()
}

/// Transform CWD paths in conversation items (used for forked sessions).
/// This replaces source_cwd with target_cwd in text content.
pub fn transform_conversation_cwd(
    items: &mut [ConversationItem],
    source_cwd: &str,
    target_cwd: &str,
) {
    for item in items.iter_mut() {
        match item {
            ConversationItem::System(s) => {
                if s.content.contains(source_cwd) {
                    s.content = Arc::<str>::from(s.content.replace(source_cwd, target_cwd));
                }
            }
            ConversationItem::User(u) => {
                for part in u.content.iter_mut() {
                    if let ContentPart::Text { text } = part
                        && text.contains(source_cwd)
                    {
                        *text = Arc::<str>::from(text.replace(source_cwd, target_cwd));
                    }
                }
            }
            ConversationItem::Assistant(a) => {
                if a.content.contains(source_cwd) {
                    a.content = Arc::<str>::from(a.content.replace(source_cwd, target_cwd));
                }
                // Tool call arguments contain file paths that must also be rewritten.
                // The arguments field is a JSON-encoded string; source_cwd appears as
                // a literal substring (serde_json does not escape `/`), so str::replace
                // is safe. This is needed in both directions:
                //   Forward (root → worktree): so the fork session's history uses worktree paths.
                //   Reverse (worktree → root): so the synced-back session doesn't reference
                //     a deleted worktree directory on the next turn.
                for tc in &mut a.tool_calls {
                    if !codex_private_function_arguments(&tc.id, &tc.name)
                        && tc.arguments.contains(source_cwd)
                    {
                        tc.arguments =
                            Arc::<str>::from(tc.arguments.replace(source_cwd, target_cwd));
                    }
                }
            }
            ConversationItem::ToolResult(t) => {
                if t.content.contains(source_cwd) {
                    t.content = Arc::<str>::from(t.content.replace(source_cwd, target_cwd));
                }
                for part in &mut t.ordered_content {
                    if let CustomToolOutputContent::Text { text } = part
                        && text.contains(source_cwd)
                    {
                        *text = Arc::<str>::from(text.replace(source_cwd, target_cwd));
                    }
                }
            }
            ConversationItem::CustomToolOutput(output) => {
                for part in &mut output.content {
                    if let CustomToolOutputContent::Text { text } = part
                        && text.contains(source_cwd)
                    {
                        *text = Arc::<str>::from(text.replace(source_cwd, target_cwd));
                    }
                }
            }
            // Backend tool calls don't contain workspace paths — no-op.
            ConversationItem::BackendToolCall(_) => {}
            // Reasoning items rarely reference CWD paths, but they can —
            // patch both summary parts and content blocks defensively.
            ConversationItem::Reasoning(r) => {
                for sp in r.summary.iter_mut() {
                    match sp {
                        rs::SummaryPart::SummaryText(t) => {
                            if t.text.contains(source_cwd) {
                                t.text = t.text.replace(source_cwd, target_cwd);
                            }
                        }
                    }
                }
                if let Some(ref mut content) = r.content {
                    for c in content.iter_mut() {
                        if c.text.contains(source_cwd) {
                            c.text = c.text.replace(source_cwd, target_cwd);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Conversation Repair
// ============================================================================

/// Why a tool call ended up dangling — controls the synthetic-result wording.
///
/// Each variant maps to a distinct synthetic `ToolResult` body produced by
/// [`repair_dangling_tool_calls`]. The wording is model-actionable: the
/// model needs to know whether to retry, switch strategy, or treat the
/// failure as terminal.
///
/// A `PostProcessingFailed` variant existed in an earlier revision for
/// a mid-turn tool post-processing error path. It is now intentionally
/// absent because that path no longer returns `Err` between
/// `tool_completed` and `push_tool_result` — every error mode is
/// degraded inline. The variant would have shipped without any
/// production producer. If a future error path between
/// `tool_completed` and `push_tool_result` is added, add a fresh
/// variant here so [`synthetic_dangling_result_text`]'s exhaustive
/// match flags every renderer.
#[derive(Debug, Clone, Copy)]
pub enum DanglingToolCallReason {
    /// User pressed Ctrl+C / aborted, or the cause cannot be determined.
    ///
    /// Default fallback when no more specific reason is plumbed through.
    UserCancelled,
    /// Harness halted the turn (internal error, policy guard, etc.).
    ///
    /// `class` is a stable taxonomy tag used by metrics and the synthetic
    /// message; it is `&'static str` because every call site is known at
    /// compile time.
    HarnessHalted { class: &'static str },
}

fn tool_output_call_id(item: &ConversationItem) -> Option<&str> {
    match item {
        ConversationItem::ToolResult(result) => Some(
            decode_custom_tool_call_id(&result.tool_call_id)
                .map(|(call_id, _)| call_id)
                .or_else(|| {
                    decode_codex_function_call_id(&result.tool_call_id).map(|(call_id, _)| call_id)
                })
                .unwrap_or(result.tool_call_id.as_str()),
        ),
        ConversationItem::CustomToolOutput(output) => Some(output.call_id.as_str()),
        _ => None,
    }
}

fn is_tool_output(item: &ConversationItem) -> bool {
    tool_output_call_id(item).is_some()
}

/// Insert synthetic `ToolResult` items for any tool calls that lack a result.
///
/// When a turn is cancelled mid-tool-execution, the conversation can have an
/// assistant message with `tool_calls` but no matching `ToolResult`. The API
/// rejects this with "No tool output found for function call …".
///
/// Scans the entire conversation front-to-back. For every assistant message
/// that has `tool_calls`, it checks which calls are answered by the
/// immediately following run of generic results and native custom outputs,
/// and inserts synthetic results for any calls that are missing, preserving
/// the original call order. `reason` controls the wording of those synthetic
/// results.
///
/// A full scan is necessary because old sessions (or sessions that switched
/// API providers) may have dangling tool calls anywhere in the history, not
/// just at the tail.
///
/// Returns the number of synthetic tool results inserted.
pub fn repair_dangling_tool_calls(
    conversation: &mut Vec<ConversationItem>,
    reason: DanglingToolCallReason,
) -> usize {
    repair_dangling_tool_calls_with(conversation, |_, name| {
        synthetic_dangling_result_text(name, reason)
    })
}

/// `resolve(tool_call_id, tool_name)` is only asked for tool calls that still
/// have no result; answered calls keep their existing result.
pub fn repair_dangling_tool_calls_with(
    conversation: &mut Vec<ConversationItem>,
    mut resolve: impl FnMut(&str, &str) -> String,
) -> usize {
    // Phase 1: forward scan to find every assistant with unanswered tool calls.
    // We record (insert_position, synthetic_items) for each repair site.
    let mut repairs: Vec<(usize, Vec<ConversationItem>)> = Vec::new();
    let mut i = 0;

    while i < conversation.len() {
        if let ConversationItem::Assistant(a) = &conversation[i]
            && !a.tool_calls.is_empty()
        {
            // Snapshot the call metadata we need (avoids borrowing `conversation`).
            let tool_calls: Vec<(Arc<str>, String, bool, String)> = a
                .tool_calls
                .iter()
                .map(|tc| {
                    (
                        tc.id.clone(),
                        tc.name.clone(),
                        tc.is_custom(),
                        tc.call_id().to_owned(),
                    )
                })
                .collect();

            // Collect answered IDs from the immediately following ToolResult items.
            let mut answered = std::collections::HashSet::new();
            let mut j = i + 1;
            while j < conversation.len() {
                if let Some(call_id) = tool_output_call_id(&conversation[j]) {
                    answered.insert(call_id.to_owned());
                    j += 1;
                } else {
                    break;
                }
            }

            // Build synthetic results for unanswered calls, preserving call order.
            let synthetic: Vec<ConversationItem> = tool_calls
                .iter()
                .filter(|(_, _, _, call_id)| !answered.contains(call_id))
                .map(|(id, name, is_custom, call_id)| {
                    let text = resolve(id.as_ref(), name);
                    if *is_custom {
                        ConversationItem::custom_tool_output(
                            CustomToolOutputItem::text(call_id, text).with_name(name),
                        )
                    } else {
                        ConversationItem::tool_result(id.as_ref(), text)
                    }
                })
                .collect();

            if !synthetic.is_empty() {
                repairs.push((j, synthetic));
            }

            i = j;
            continue;
        }
        i += 1;
    }

    // Phase 2: apply repairs in reverse index order so earlier indices stay valid.
    let total: usize = repairs.iter().map(|(_, s)| s.len()).sum();
    for (insert_at, synthetic) in repairs.into_iter().rev() {
        conversation.splice(insert_at..insert_at, synthetic);
    }
    total
}

/// Read-only counterpart to [`repair_dangling_tool_calls`]: returns `true` if
/// any assistant message has a tool call that is not answered by a generic
/// result or native custom output in the immediately-following output run.
///
/// Lets callers decide whether the repair *would* fire (and therefore already
/// signal a cancellation to the model) without mutating the conversation. Uses
/// the same forward-scan / immediately-following-results logic as
/// [`repair_dangling_tool_calls`], short-circuiting on the first unanswered call.
pub fn has_dangling_tool_calls(conversation: &[ConversationItem]) -> bool {
    let mut i = 0;
    while i < conversation.len() {
        if let ConversationItem::Assistant(a) = &conversation[i]
            && !a.tool_calls.is_empty()
        {
            // Collect answered IDs from the immediately following ToolResults.
            let mut answered = std::collections::HashSet::new();
            let mut j = i + 1;
            while j < conversation.len() {
                if let Some(call_id) = tool_output_call_id(&conversation[j]) {
                    answered.insert(call_id.to_owned());
                    j += 1;
                } else {
                    break;
                }
            }
            if a.tool_calls
                .iter()
                .any(|tc| !answered.contains(tc.call_id()))
            {
                return true;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    false
}

pub fn declares_tool_call(conversation: &[ConversationItem], call_id: &str) -> bool {
    let call_id = provider_tool_call_id(call_id);
    conversation.iter().any(|item| match item {
        ConversationItem::Assistant(a) => a.tool_calls.iter().any(|tc| tc.call_id() == call_id),
        _ => false,
    })
}

/// Remove outputs with no declared owner, leaving adjacency repair to callers
/// that explicitly request a full history repair.
pub fn strip_orphaned_tool_results(conversation: &mut Vec<ConversationItem>) -> usize {
    let declared: std::collections::HashSet<String> = conversation
        .iter()
        .filter_map(|item| match item {
            ConversationItem::Assistant(a) => Some(a.tool_calls.iter()),
            _ => None,
        })
        .flatten()
        .map(|tc| tc.call_id().to_owned())
        .collect();
    let before = conversation.len();
    conversation.retain(|item| match tool_output_call_id(item) {
        Some(call_id) => declared.contains(call_id),
        None => true,
    });
    before - conversation.len()
}

pub fn synthetic_dangling_result_text(name: &str, reason: DanglingToolCallReason) -> String {
    // Exhaustive match — no `_ =>` guard — so adding a new variant is a
    // compile-time error at every call site that renders these messages.
    match reason {
        DanglingToolCallReason::UserCancelled => {
            format!("Tool execution was cancelled by the user (tool `{name}` was not executed).")
        }
        DanglingToolCallReason::HarnessHalted { class } => format!(
            "Tool execution was halted by the harness ({class}); the tool `{name}` was not executed.",
        ),
    }
}

/// Remove duplicate `ToolResult` entries for the same `tool_call_id`.
///
/// When a tool call is cancelled (e.g. Ctrl-C or crash) and then later the
/// real result also arrives, the conversation can end up with two `ToolResult`
/// entries sharing the same `tool_call_id`.  The LLM API rejects this with
/// "each tool_use must have a single result".
///
/// This function scans the complete tool-output run immediately following
/// each assistant message. If a generic `ToolResult.tool_call_id` appears more
/// than once, only the **last** occurrence is kept (the real result), and
/// earlier duplicates are removed. Native [`ConversationItem::CustomToolOutput`]
/// entries are deliberately never deduplicated because one custom call may
/// emit multiple ordered progress/final output items.
///
/// Returns the number of duplicate entries removed.
pub fn dedup_duplicate_tool_results(conversation: &mut Vec<ConversationItem>) -> usize {
    let mut total_removed = 0;
    let mut i = 0;

    while i < conversation.len() {
        // Look for assistant messages with tool calls.
        if let ConversationItem::Assistant(a) = &conversation[i]
            && !a.tool_calls.is_empty()
        {
            // Scan the run of ToolResult items immediately after.
            let start = i + 1;
            let mut end = start;
            while end < conversation.len() {
                if is_tool_output(&conversation[end]) {
                    end += 1;
                } else {
                    break;
                }
            }

            // Within [start..end), find duplicates by tool_call_id.
            // Keep the *last* occurrence of each id (the real result).
            if end > start {
                let mut seen = std::collections::HashMap::<String, usize>::new();
                let mut to_remove = Vec::<usize>::new();

                for (idx, item) in conversation.iter().enumerate().take(end).skip(start) {
                    if let ConversationItem::ToolResult(tr) = item
                        && let Some(prev) = seen.insert(tr.tool_call_id.clone(), idx)
                    {
                        // We've seen this id before — mark the *previous* for removal.
                        to_remove.push(prev);
                    }
                }

                if !to_remove.is_empty() {
                    // Remove in reverse order so indices stay valid.
                    to_remove.sort_unstable();
                    to_remove.reverse();
                    for idx in &to_remove {
                        conversation.remove(*idx);
                    }
                    total_removed += to_remove.len();
                    // Don't advance i — the window shifted, re-scan from same spot.
                    continue;
                }
            }

            i = end;
            continue;
        }
        i += 1;
    }

    total_removed
}

// ============================================================================
// Anthropic Messages API Conversion
// ============================================================================

/// Marks the last block that can carry one, scanning back past `Thinking`,
/// which the API rejects a breakpoint on.
fn mark_message_cache_breakpoint(msg: &mut crate::messages::Message) -> bool {
    use crate::messages::{CacheControl, ContentBlock, MessageContent};

    match &mut msg.content {
        MessageContent::Blocks(blocks) => {
            for block in blocks.iter_mut().rev() {
                let cache_control = match block {
                    ContentBlock::Text { cache_control, .. }
                    | ContentBlock::ToolResult { cache_control, .. }
                    | ContentBlock::Image { cache_control, .. }
                    | ContentBlock::ToolUse { cache_control, .. } => cache_control,
                    ContentBlock::Thinking { .. } | ContentBlock::RedactedThinking { .. } => {
                        continue;
                    }
                };
                *cache_control = Some(CacheControl::ephemeral());
                return true;
            }
            false
        }
        // Plain text cannot carry a breakpoint, so promote it to block form.
        MessageContent::Text(text) => {
            let text = std::mem::take(text);
            msg.content = MessageContent::Blocks(vec![ContentBlock::Text {
                text,
                cache_control: Some(CacheControl::ephemeral()),
            }]);
            true
        }
    }
}

/// An entry is written only at a breakpoint, so marking the system prompt alone
/// leaves the transcript uncached. The third covers a turn that appends more
/// than the API's 20 block lookback. The fourth slot stays free: a gateway that
/// turns on automatic caching takes it, and five is rejected outright.
fn apply_cache_breakpoints(
    system_blocks: &mut [crate::messages::TextBlock],
    messages: &mut [crate::messages::Message],
) {
    use crate::messages::{CacheControl, MessageRole};

    if let Some(last) = system_blocks.last_mut() {
        last.cache_control = Some(CacheControl::ephemeral());
    }

    let tip = (0..messages.len())
        .rev()
        .find(|&i| mark_message_cache_breakpoint(&mut messages[i]));

    // Where the previous request ended. A turn can append several user messages
    // in a row, so skip the whole trailing run rather than a neighbour of the tip.
    if let Some(tip) = tip
        && let Some(prev) = messages[..tip]
            .iter()
            .rposition(|m| matches!(m.role, MessageRole::Assistant))
            .and_then(|assistant| {
                messages[..assistant]
                    .iter()
                    .rposition(|m| matches!(m.role, MessageRole::User))
            })
    {
        mark_message_cache_breakpoint(&mut messages[prev]);
    }
}

/// Convert a ConversationRequest to Anthropic MessagesRequest.
pub fn build_messages_request(req: &ConversationRequest) -> crate::messages::MessagesRequest {
    use crate::messages::{
        ContentBlock, ImageSource, Message, MessageContent, MessageRole, MessagesRequest,
        OutputConfig, SystemParam, TextBlock, ToolChoiceParam, ToolParam, ToolResultContent,
    };

    let mut system_blocks: Vec<TextBlock> = Vec::new();
    let mut messages: Vec<Message> = Vec::new();
    let mut pending_assistant: Vec<ContentBlock> = Vec::new();
    let mut pending_tool_results: Vec<ContentBlock> = Vec::new();

    // Helper to sanitize tool call IDs (replace [^a-zA-Z0-9_-] with _)
    let sanitize_tool_call_id = |id: &str| -> String {
        id.chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };

    // Helper to convert ContentPart to Anthropic ContentBlock
    let content_parts_to_anthropic_blocks = |parts: &[ContentPart]| -> Vec<ContentBlock> {
        parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => ContentBlock::Text {
                    text: text.as_ref().to_owned(),
                    cache_control: None,
                },
                ContentPart::Image { url } => {
                    // Parse data: URI vs HTTP(S) URL
                    if url.starts_with("data:") {
                        // data:image/png;base64,ABC123...
                        if let Some((header, data)) = url.split_once(',') {
                            // Extract media type from header: data:image/png;base64
                            let media_type = header
                                .strip_prefix("data:")
                                .and_then(|h| h.strip_suffix(";base64"))
                                .unwrap_or("image/png")
                                .to_string();
                            ContentBlock::Image {
                                source: ImageSource::Base64 {
                                    media_type,
                                    data: data.to_string(),
                                },
                                cache_control: None,
                            }
                        } else {
                            // Malformed data URI, treat as text
                            ContentBlock::Text {
                                text: format!("[invalid image: {}]", url),
                                cache_control: None,
                            }
                        }
                    } else if url.starts_with("http://") || url.starts_with("https://") {
                        ContentBlock::Image {
                            source: ImageSource::Url {
                                url: url.as_ref().to_owned(),
                            },
                            cache_control: None,
                        }
                    } else {
                        // Unknown format, treat as text
                        ContentBlock::Text {
                            text: format!("[image: {}]", url),
                            cache_control: None,
                        }
                    }
                }
                ContentPart::File { filename, url } => ContentBlock::Text {
                    text: format!("[file: {}]", filename.as_deref().unwrap_or(url.as_ref())),
                    cache_control: None,
                },
            })
            .collect()
    };

    let custom_tool_output_content_to_anthropic = |part: &CustomToolOutputContent| -> ContentBlock {
        match part {
            CustomToolOutputContent::Text { text } => ContentBlock::Text {
                text: text.as_ref().to_owned(),
                cache_control: None,
            },
            CustomToolOutputContent::Image { url, .. } => {
                let source = if let Some(rest) = url.strip_prefix("data:") {
                    if let Some((media_type, data)) = rest.split_once(";base64,") {
                        ImageSource::Base64 {
                            media_type: media_type.to_string(),
                            data: data.to_string(),
                        }
                    } else {
                        ImageSource::Url {
                            url: url.as_ref().to_owned(),
                        }
                    }
                } else {
                    ImageSource::Url {
                        url: url.as_ref().to_owned(),
                    }
                };
                ContentBlock::Image {
                    source,
                    cache_control: None,
                }
            }
        }
    };

    // Flush pending assistant blocks into a message
    let flush_assistant = |pending: &mut Vec<ContentBlock>, msgs: &mut Vec<Message>| {
        if !pending.is_empty() {
            msgs.push(Message {
                role: MessageRole::Assistant,
                content: MessageContent::Blocks(pending.clone()),
            });
            pending.clear();
        }
    };

    // Flush pending tool results into a user message
    let flush_tool_results = |pending: &mut Vec<ContentBlock>, msgs: &mut Vec<Message>| {
        if !pending.is_empty() {
            msgs.push(Message {
                role: MessageRole::User,
                content: MessageContent::Blocks(pending.clone()),
            });
            pending.clear();
        }
    };

    // Process all conversation items
    for item in &req.items {
        match item {
            ConversationItem::System(s) => {
                flush_assistant(&mut pending_assistant, &mut messages);
                flush_tool_results(&mut pending_tool_results, &mut messages);
                system_blocks.push(TextBlock {
                    r#type: "text".to_string(),
                    text: s.content.as_ref().to_owned(),
                    cache_control: None,
                });
            }
            ConversationItem::User(u) => {
                flush_assistant(&mut pending_assistant, &mut messages);
                flush_tool_results(&mut pending_tool_results, &mut messages);
                let blocks = content_parts_to_anthropic_blocks(&u.content);
                messages.push(Message {
                    role: MessageRole::User,
                    content: MessageContent::Blocks(blocks),
                });
            }
            ConversationItem::Assistant(a) => {
                flush_tool_results(&mut pending_tool_results, &mut messages);

                // Reasoning is no longer carried inline on AssistantItem;
                // it lives as preceding sibling `Reasoning` items which
                // emit their own Thinking blocks via the arm below.

                // Text block from content (if non-empty)
                if !a.content.is_empty() {
                    pending_assistant.push(ContentBlock::Text {
                        text: a.content.as_ref().to_owned(),
                        cache_control: None,
                    });
                }

                // Tool use blocks from tool_calls
                for tc in &a.tool_calls {
                    let input =
                        serde_json::from_str(&tc.arguments).unwrap_or(serde_json::json!({}));
                    pending_assistant.push(ContentBlock::ToolUse {
                        id: sanitize_tool_call_id(&tc.id),
                        name: tc.name.clone(),
                        input,
                        cache_control: None,
                    });
                }
            }
            ConversationItem::ToolResult(t) => {
                flush_assistant(&mut pending_assistant, &mut messages);
                let content = if !t.ordered_content.is_empty() {
                    ToolResultContent::Blocks(
                        t.ordered_content
                            .iter()
                            .map(custom_tool_output_content_to_anthropic)
                            .collect(),
                    )
                } else if t.images.is_empty() {
                    ToolResultContent::Text(t.content.as_ref().to_owned())
                } else {
                    let mut blocks = vec![ContentBlock::Text {
                        text: t.content.as_ref().to_owned(),
                        cache_control: None,
                    }];
                    for img in &t.images {
                        if let ContentPart::Image { url } = img {
                            let source = if let Some(rest) = url.strip_prefix("data:") {
                                if let Some((media_type, data)) = rest.split_once(";base64,") {
                                    ImageSource::Base64 {
                                        media_type: media_type.to_string(),
                                        data: data.to_string(),
                                    }
                                } else {
                                    ImageSource::Url {
                                        url: url.as_ref().to_owned(),
                                    }
                                }
                            } else {
                                ImageSource::Url {
                                    url: url.as_ref().to_owned(),
                                }
                            };
                            blocks.push(ContentBlock::Image {
                                source,
                                cache_control: None,
                            });
                        }
                    }
                    ToolResultContent::Blocks(blocks)
                };
                pending_tool_results.push(ContentBlock::ToolResult {
                    tool_use_id: sanitize_tool_call_id(&t.tool_call_id),
                    content,
                    cache_control: None,
                });
            }
            ConversationItem::CustomToolOutput(output) => {
                flush_assistant(&mut pending_assistant, &mut messages);
                let blocks: Vec<ContentBlock> = output
                    .content
                    .iter()
                    .map(custom_tool_output_content_to_anthropic)
                    .collect();
                let content = match blocks.as_slice() {
                    [ContentBlock::Text { text, .. }] => ToolResultContent::Text(text.clone()),
                    _ => ToolResultContent::Blocks(blocks),
                };
                pending_tool_results.push(ContentBlock::ToolResult {
                    tool_use_id: sanitize_tool_call_id(&output.call_id),
                    content,
                    cache_control: None,
                });
            }
            // Anthropic Messages API has no native backend-tool-call concept.
            // Emit a synthetic assistant text block so the model retains
            // context about what was searched.
            ConversationItem::BackendToolCall(b) => {
                flush_tool_results(&mut pending_tool_results, &mut messages);
                pending_assistant.push(ContentBlock::Text {
                    text: b.text_summary(),
                    cache_control: None,
                });
            }
            // Reasoning sibling — emit as Anthropic `thinking` block on the
            // pending assistant turn. `tco_*` encrypted blobs only set
            // `signature`; real model reasoning sets `thinking`.
            ConversationItem::Reasoning(r) => {
                flush_tool_results(&mut pending_tool_results, &mut messages);
                let thinking = reasoning_item_text(r);
                let signature = r
                    .encrypted_content
                    .as_deref()
                    .filter(|v| {
                        !v.starts_with(ENCRYPTED_REASONING_PREFIX)
                            && !v.starts_with(THOUGHT_SIGNATURE_PREFIX)
                    })
                    .map(str::to_owned)
                    .unwrap_or_default();
                if !thinking.is_empty() || !signature.is_empty() {
                    pending_assistant.push(ContentBlock::Thinking {
                        thinking,
                        signature,
                    });
                }
            }
        }
    }

    // Final flush
    flush_assistant(&mut pending_assistant, &mut messages);
    flush_tool_results(&mut pending_tool_results, &mut messages);

    apply_cache_breakpoints(&mut system_blocks, &mut messages);

    // Build system param
    let system: Option<SystemParam> = if system_blocks.is_empty() {
        None
    } else if system_blocks.len() == 1 && system_blocks[0].cache_control.is_none() {
        // Single block without cache_control - can use text form
        Some(SystemParam::Text(system_blocks[0].text.clone()))
    } else {
        Some(SystemParam::Blocks(system_blocks))
    };

    // Build tools
    let tools: Option<Vec<ToolParam>> = if req.tools.is_empty() {
        None
    } else {
        Some(
            req.tools
                .iter()
                .map(|t| ToolParam {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    input_schema: t.parameters.clone(),
                    cache_control: None,
                    defer_loading: None,
                })
                .collect(),
        )
    };

    // Build tool_choice
    let tool_choice: Option<ToolChoiceParam> = req.tool_choice.as_ref().and_then(|tc| match tc {
        ConversationToolChoice::Auto => Some(ToolChoiceParam::Auto),
        ConversationToolChoice::Required => Some(ToolChoiceParam::Any),
        ConversationToolChoice::Function(name) => {
            Some(ToolChoiceParam::Tool { name: name.clone() })
        }
        ConversationToolChoice::None => Some(ToolChoiceParam::Auto), // default
        // Anthropic Messages has no native custom/free-form tool shape.
        ConversationToolChoice::Custom(_) => None,
    });

    let effort = req
        .reasoning_effort
        .and_then(|e| e.to_messages_api())
        .map(|s| s.to_string());

    // Faithful native mapping for callers that opt into Anthropic structured
    // output without tools. The grok-shell agent does NOT use this path — a
    // wire schema here suppresses tool calls, so it routes Messages-backend
    // structured output through the StructuredOutput tool instead (see
    // `ApiBackend::supports_native_schema`).
    let format = req
        .json_schema
        .as_ref()
        .map(|schema| crate::messages::OutputFormat::JsonSchema {
            schema: schema.clone(),
        });

    // thinking is driven by reasoning_effort only, not by json_schema.
    let thinking = effort
        .as_ref()
        .map(|_| crate::messages::ThinkingConfig::Adaptive {
            display: Some(crate::messages::ThinkingDisplay::Summarized),
        });

    let output_config = if effort.is_some() || format.is_some() {
        Some(OutputConfig { effort, format })
    } else {
        None
    };

    MessagesRequest {
        model: req.model.clone().unwrap_or_default(),
        messages,
        max_tokens: req.max_output_tokens.unwrap_or(0),
        system,
        tools,
        tool_choice,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: None,
        stream: None, // Set by caller
        stop_sequences: None,
        thinking,
        output_config,
        metadata: None,
        cache_control: None,
    }
}

/// Convert a MessagesResponse to a single Assistant `ConversationItem`.
///
/// Note: Anthropic `Thinking` blocks are dropped here because this `From`
/// can only return one item; the streaming Anthropic consumer
/// ([crates/codegen/xai-grok-sampler/src/stream/messages.rs]) instead
/// emits a sibling `ConversationItem::Reasoning(_)` directly into the
/// conversation so reasoning text survives display + token estimation.
impl From<crate::messages::MessagesResponse> for ConversationItem {
    fn from(resp: crate::messages::MessagesResponse) -> Self {
        use crate::messages::ContentBlock;

        let mut content = String::new();
        let mut tool_calls = Vec::new();

        for block in resp.content {
            match block {
                ContentBlock::Text { text, .. } => {
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str(&text);
                }
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    tool_calls.push(ToolCall {
                        id: Arc::<str>::from(id),
                        name,
                        arguments: Arc::<str>::from(
                            serde_json::to_string(&input).unwrap_or_default(),
                        ),
                        thought_signature: None,
                    });
                }
                // Thinking dropped — see doc comment above.
                ContentBlock::Thinking { .. } => {}
                _ => {} // Image, ToolResult not expected in assistant responses
            }
        }

        ConversationItem::Assistant(AssistantItem {
            content: Arc::<str>::from(content),
            tool_calls,
            model_id: Some(resp.model),
            model_fingerprint: None,
            reasoning_effort: None,
        })
    }
}

fn gemini_native_omits_sampling(model: Option<&str>) -> bool {
    let Some(model) = model else {
        return false;
    };
    let lower = model.to_ascii_lowercase();
    lower.contains("gemini-4")
        || lower.contains("gemini-3.6")
        || lower.contains("gemini-3.7")
        || lower.contains("gemini-3.8")
        || lower.contains("gemini-3.9")
}

pub fn build_google_ai_studio_request(
    req: &ConversationRequest,
) -> crate::google_ai_studio::GenerateContentRequest {
    use crate::google_ai_studio::{
        Content, FunctionCallingConfig, FunctionCallingMode, FunctionDeclaration,
        GenerateContentRequest, GenerationConfig, GoogleSearch, Part, ThinkingConfig, Tool,
        ToolConfig, UrlContext,
    };
    use std::collections::HashMap;

    let mut system_parts: Vec<Part> = Vec::new();
    let mut contents: Vec<Content> = Vec::new();
    let mut tool_call_names: HashMap<String, String> = HashMap::new();

    let content_parts_to_ai_studio_parts = |parts: &[ContentPart]| -> Vec<Part> {
        parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => Part::text(text.as_ref().to_owned()),
                ContentPart::Image { url } => {
                    if let Some(rest) = url.strip_prefix("data:") {
                        if let Some((header, data)) = rest.split_once(',') {
                            let mime_type = parse_data_uri_mime(header)
                                .unwrap_or_else(|| "image/png".to_owned());
                            Part::inline_data(mime_type, data)
                        } else {
                            Part::text(format!("[invalid image: {url}]"))
                        }
                    } else if is_remote_media_uri(url.as_ref()) {
                        let mime = infer_media_mime_from_path_or_url(None, url.as_ref())
                            .map(str::to_owned);
                        Part::file_data(url.as_ref(), mime)
                    } else {
                        Part::text(format!("[image: {url}]"))
                    }
                }
                ContentPart::File { filename, url } => {
                    if let Some(rest) = url.strip_prefix("data:") {
                        if let Some((header, data)) = rest.split_once(',') {
                            let mime_type = parse_data_uri_mime(header)
                                .or_else(|| {
                                    infer_media_mime_from_path_or_url(
                                        filename.as_deref(),
                                        url.as_ref(),
                                    )
                                    .map(str::to_owned)
                                })
                                .unwrap_or_else(|| "application/pdf".to_owned());
                            Part::inline_data(mime_type, data)
                        } else {
                            Part::text(format!(
                                "[invalid file: {}]",
                                filename.as_deref().unwrap_or(url.as_ref())
                            ))
                        }
                    } else if is_remote_media_uri(url.as_ref()) {
                        let mime = if is_youtube_url(url.as_ref()) {
                            None
                        } else {
                            infer_media_mime_from_path_or_url(filename.as_deref(), url.as_ref())
                                .map(str::to_owned)
                        };
                        Part::file_data(url.as_ref(), mime)
                    } else {
                        Part::text(format!(
                            "[file: {}]",
                            filename.as_deref().unwrap_or(url.as_ref())
                        ))
                    }
                }
            })
            .collect()
    };

    let mut pending_user_parts: Vec<Part> = Vec::new();
    let mut pending_thought_signature: Option<String> = None;

    let flush_user_parts = |pending: &mut Vec<Part>, contents: &mut Vec<Content>| {
        if !pending.is_empty() {
            contents.push(Content::user(std::mem::take(pending)));
        }
    };

    for item in &req.items {
        match item {
            ConversationItem::System(s) => {
                system_parts.push(Part::text(s.content.as_ref().to_owned()));
            }
            ConversationItem::User(u) => {
                flush_user_parts(&mut pending_user_parts, &mut contents);
                let parts = content_parts_to_ai_studio_parts(&u.content);
                contents.push(Content::user(parts));
            }
            ConversationItem::Assistant(a) => {
                flush_user_parts(&mut pending_user_parts, &mut contents);
                let mut parts = Vec::new();
                if !a.content.is_empty() {
                    parts.push(Part::text(a.content.as_ref().to_owned()));
                }
                for (index, tc) in a.tool_calls.iter().enumerate() {
                    tool_call_names.insert(tc.id.to_string(), tc.name.clone());
                    let args = serde_json::from_str(&tc.arguments).unwrap_or(serde_json::json!({}));
                    let thought_signature = tc
                        .thought_signature
                        .clone()
                        .filter(|value| !value.is_empty())
                        .or_else(|| {
                            if index == 0 {
                                pending_thought_signature.take()
                            } else {
                                None
                            }
                        });
                    parts.push(Part {
                        function_call: Some(crate::google_ai_studio::FunctionCall {
                            name: tc.name.clone(),
                            args,
                            id: Some(tc.id.to_string()),
                        }),
                        thought_signature,
                        ..Default::default()
                    });
                }
                if !parts.is_empty() {
                    contents.push(Content::model(parts));
                }
            }
            ConversationItem::ToolResult(t) => {
                let name = tool_call_names
                    .get(&t.tool_call_id)
                    .cloned()
                    .unwrap_or_else(|| t.tool_call_id.clone());
                let text_output = if !t.ordered_content.is_empty() {
                    t.ordered_content
                        .iter()
                        .filter_map(|part| match part {
                            CustomToolOutputContent::Text { text } => Some(text.as_ref()),
                            CustomToolOutputContent::Image { .. } => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    t.content.as_ref().to_owned()
                };
                let response = match serde_json::from_str::<serde_json::Value>(&text_output) {
                    Ok(val @ serde_json::Value::Object(_)) => val,
                    _ => serde_json::json!({ "output": text_output }),
                };
                pending_user_parts.push(Part {
                    function_response: Some(crate::google_ai_studio::FunctionResponse {
                        name,
                        response,
                        id: Some(t.tool_call_id.clone()),
                    }),
                    ..Default::default()
                });
                if !t.ordered_content.is_empty() {
                    for part in &t.ordered_content {
                        if let CustomToolOutputContent::Image { url, .. } = part {
                            if let Some(rest) = url.strip_prefix("data:")
                                && let Some((header, data)) = rest.split_once(',')
                            {
                                let mime_type = parse_data_uri_mime(header)
                                    .unwrap_or_else(|| "image/png".to_owned());
                                pending_user_parts.push(Part::inline_data(mime_type, data));
                            } else if is_remote_media_uri(url.as_ref()) {
                                let mime = infer_media_mime_from_path_or_url(None, url.as_ref())
                                    .map(str::to_owned);
                                pending_user_parts.push(Part::file_data(url.as_ref(), mime));
                            }
                        }
                    }
                } else {
                    for media in &t.images {
                        match media {
                            ContentPart::Image { url } => {
                                if let Some(rest) = url.strip_prefix("data:")
                                    && let Some((header, data)) = rest.split_once(',')
                                {
                                    let mime_type = parse_data_uri_mime(header)
                                        .unwrap_or_else(|| "image/png".to_owned());
                                    pending_user_parts.push(Part::inline_data(mime_type, data));
                                } else if is_remote_media_uri(url.as_ref()) {
                                    let mime =
                                        infer_media_mime_from_path_or_url(None, url.as_ref())
                                            .map(str::to_owned);
                                    pending_user_parts.push(Part::file_data(url.as_ref(), mime));
                                }
                            }
                            ContentPart::File { filename, url } => {
                                if let Some(rest) = url.strip_prefix("data:")
                                    && let Some((header, data)) = rest.split_once(',')
                                {
                                    let mime_type = parse_data_uri_mime(header)
                                        .or_else(|| {
                                            infer_media_mime_from_path_or_url(
                                                filename.as_deref(),
                                                url.as_ref(),
                                            )
                                            .map(str::to_owned)
                                        })
                                        .unwrap_or_else(|| "application/pdf".to_owned());
                                    pending_user_parts.push(Part::inline_data(mime_type, data));
                                } else if is_remote_media_uri(url.as_ref()) {
                                    let mime = if is_youtube_url(url.as_ref()) {
                                        None
                                    } else {
                                        infer_media_mime_from_path_or_url(
                                            filename.as_deref(),
                                            url.as_ref(),
                                        )
                                        .map(str::to_owned)
                                    };
                                    pending_user_parts.push(Part::file_data(url.as_ref(), mime));
                                }
                            }
                            ContentPart::Text { .. } => {}
                        }
                    }
                }
            }
            ConversationItem::CustomToolOutput(output) => {
                let name = output.name.clone().unwrap_or_else(|| {
                    tool_call_names
                        .get(&output.call_id)
                        .cloned()
                        .unwrap_or_else(|| output.call_id.clone())
                });
                let response = serde_json::json!({ "output": output.text_content() });
                pending_user_parts.push(Part {
                    function_response: Some(crate::google_ai_studio::FunctionResponse {
                        name,
                        response,
                        id: Some(output.call_id.clone()),
                    }),
                    ..Default::default()
                });
                for part in &output.content {
                    if let CustomToolOutputContent::Image { url, .. } = part {
                        if let Some(rest) = url.strip_prefix("data:")
                            && let Some((header, data)) = rest.split_once(',')
                        {
                            let mime_type = parse_data_uri_mime(header)
                                .unwrap_or_else(|| "image/png".to_owned());
                            pending_user_parts.push(Part::inline_data(mime_type, data));
                        } else if is_remote_media_uri(url.as_ref()) {
                            let mime = infer_media_mime_from_path_or_url(None, url.as_ref())
                                .map(str::to_owned);
                            pending_user_parts.push(Part::file_data(url.as_ref(), mime));
                        }
                    }
                }
            }
            ConversationItem::BackendToolCall(b) => {
                flush_user_parts(&mut pending_user_parts, &mut contents);
                contents.push(Content::model(vec![Part::text(b.text_summary())]));
            }
            ConversationItem::Reasoning(r) => {
                flush_user_parts(&mut pending_user_parts, &mut contents);
                let text = reasoning_item_text(r);
                let signature = r
                    .encrypted_content
                    .as_deref()
                    .filter(|value| !value.is_empty())
                    .map(str::to_owned);
                if let Some(signature) = signature.clone() {
                    pending_thought_signature = Some(signature);
                }
                if !text.is_empty() || signature.is_some() {
                    contents.push(Content {
                        role: Some("model".to_string()),
                        parts: vec![Part {
                            thought: Some(true),
                            text: (!text.is_empty()).then_some(text),
                            thought_signature: signature,
                            ..Default::default()
                        }],
                    });
                }
            }
        }
    }

    flush_user_parts(&mut pending_user_parts, &mut contents);
    if contents.last().and_then(|content| content.role.as_deref()) == Some("model") {
        contents.push(Content::user(vec![Part::text("Continue.")]));
    }

    let system_instruction = if system_parts.is_empty() {
        None
    } else {
        Some(Content {
            role: None,
            parts: system_parts,
        })
    };

    let mut tools: Vec<Tool> = Vec::new();
    let has_google_search = req.hosted_tools.iter().any(|tool| {
        matches!(
            tool,
            HostedTool::GoogleSearch { .. } | HostedTool::WebSearch { .. }
        )
    });
    let has_url_context = req
        .hosted_tools
        .iter()
        .any(|tool| matches!(tool, HostedTool::UrlContext));
    if has_google_search || has_url_context {
        tools.push(Tool {
            google_search: has_google_search.then(GoogleSearch::default),
            url_context: has_url_context.then(UrlContext::default),
            ..Default::default()
        });
    }
    if !req.tools.is_empty() {
        tools.push(Tool {
            function_declarations: Some(
                req.tools
                    .iter()
                    .map(|t| FunctionDeclaration {
                        name: t.name.clone(),
                        description: t.description.clone(),
                        parameters: Some(t.parameters.clone()),
                    })
                    .collect(),
            ),
            ..Default::default()
        });
    }
    let tools = (!tools.is_empty()).then_some(tools);

    let tool_config = req.tool_choice.as_ref().map(|tc| ToolConfig {
        function_calling_config: Some(match tc {
            ConversationToolChoice::Auto => FunctionCallingConfig {
                mode: Some(FunctionCallingMode::Auto),
                allowed_function_names: None,
            },
            ConversationToolChoice::Required => FunctionCallingConfig {
                mode: Some(FunctionCallingMode::Any),
                allowed_function_names: None,
            },
            ConversationToolChoice::Function(name) => FunctionCallingConfig {
                mode: Some(FunctionCallingMode::Any),
                allowed_function_names: Some(vec![name.clone()]),
            },
            ConversationToolChoice::None => FunctionCallingConfig {
                mode: Some(FunctionCallingMode::None),
                allowed_function_names: None,
            },
            ConversationToolChoice::Custom(_) => FunctionCallingConfig {
                mode: Some(FunctionCallingMode::Auto),
                allowed_function_names: None,
            },
        }),
    });

    let thinking_config = req.reasoning_effort.map(|effort| {
        let model = req.model.as_deref().unwrap_or("");
        let gemini_3_or_4 = model.contains("gemini-3") || model.contains("gemini-4");
        if gemini_3_or_4 {
            let level = match effort {
                crate::ReasoningEffort::None => None,
                crate::ReasoningEffort::Minimal => Some("minimal"),
                crate::ReasoningEffort::Low => Some("low"),
                crate::ReasoningEffort::Medium => Some("medium"),
                crate::ReasoningEffort::High => Some("high"),
                crate::ReasoningEffort::Xhigh
                | crate::ReasoningEffort::Max
                | crate::ReasoningEffort::Ultra => {
                    if model.contains("hydrogen") || model.contains("neon") {
                        Some("xhigh")
                    } else {
                        Some("high")
                    }
                }
            };
            ThinkingConfig {
                thinking_budget: None,
                include_thoughts: Some(true),
                thinking_level: level.map(str::to_owned),
            }
        } else {
            let budget = match effort {
                crate::ReasoningEffort::None => Some(0),
                crate::ReasoningEffort::Minimal => Some(1024),
                crate::ReasoningEffort::Low => Some(2048),
                crate::ReasoningEffort::Medium => Some(8192),
                crate::ReasoningEffort::High
                | crate::ReasoningEffort::Xhigh
                | crate::ReasoningEffort::Max
                | crate::ReasoningEffort::Ultra => Some(16384),
            };
            ThinkingConfig {
                thinking_budget: budget,
                include_thoughts: Some(true),
                thinking_level: None,
            }
        }
    });

    let omit_sampling = gemini_native_omits_sampling(req.model.as_deref());
    let temperature = if omit_sampling { None } else { req.temperature };
    let top_p = if omit_sampling { None } else { req.top_p };
    let (response_mime_type, response_schema) = match req.json_schema.as_ref() {
        Some(schema) => (Some("application/json".to_owned()), Some(schema.clone())),
        None => (None, None),
    };
    let generation_config = if temperature.is_some()
        || top_p.is_some()
        || req.max_output_tokens.is_some()
        || thinking_config.is_some()
        || response_mime_type.is_some()
    {
        Some(GenerationConfig {
            temperature,
            top_p,
            max_output_tokens: req.max_output_tokens,
            thinking_config,
            response_mime_type,
            response_schema,
            ..Default::default()
        })
    } else {
        None
    };

    let cached_content = resolved_gemini_cached_content(req);
    let (system_instruction, tools, tool_config) = if cached_content.is_some() {
        (None, None, None)
    } else {
        (system_instruction, tools, tool_config)
    };

    GenerateContentRequest {
        contents,
        system_instruction,
        tools,
        tool_config,
        generation_config,
        safety_settings: None,
        cached_content,
    }
}

fn resolved_gemini_cached_content(req: &ConversationRequest) -> Option<String> {
    if !crate::google_ai_studio::gemini_supports_explicit_cache(req.model.as_deref()) {
        return None;
    }
    req.cached_content.clone().or_else(|| {
        req.prompt_cache_key
            .as_ref()
            .filter(|key| key.starts_with("cachedContents/"))
            .cloned()
    })
}

/// Build a `cachedContents.create` body from the stable prefix of a Gemini request.
pub fn cached_contents_create_request_from_conversation(
    req: &ConversationRequest,
    ttl: &str,
    default_model: &str,
) -> crate::google_ai_studio::CachedContentsCreateRequest {
    let built = build_google_ai_studio_request(&ConversationRequest {
        cached_content: None,
        prompt_cache_key: None,
        items: req.items.clone(),
        tools: req.tools.clone(),
        hosted_tools: req.hosted_tools.clone(),
        tool_choice: req.tool_choice.clone(),
        model: req.model.clone(),
        temperature: None,
        max_output_tokens: None,
        top_p: None,
        reasoning_effort: None,
        json_schema: None,
        ..Default::default()
    });
    let model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .unwrap_or(default_model);
    let model = if model.starts_with("models/") {
        model.to_owned()
    } else {
        format!("models/{model}")
    };
    crate::google_ai_studio::CachedContentsCreateRequest {
        model,
        display_name: req.prompt_cache_key.clone(),
        system_instruction: built.system_instruction,
        contents: built.contents,
        tools: built.tools,
        tool_config: built.tool_config,
        ttl: Some(ttl.to_owned()),
    }
}

impl From<crate::google_ai_studio::GenerateContentResponse> for ConversationItem {
    fn from(resp: crate::google_ai_studio::GenerateContentResponse) -> Self {
        let mut content = String::new();
        let mut tool_calls = Vec::new();

        if let Some(candidate) = resp.candidates.into_iter().next() {
            if let Some(c) = candidate.content {
                for part in c.parts {
                    if part.thought == Some(true) {
                        continue;
                    }
                    if let Some(text) = part.text {
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(&text);
                    }
                    if let Some(fc) = part.function_call {
                        let id = fc
                            .id
                            .unwrap_or_else(|| format!("call_{}_{}", tool_calls.len(), fc.name));
                        tool_calls.push(ToolCall {
                            id: Arc::<str>::from(id),
                            name: fc.name,
                            arguments: Arc::<str>::from(fc.args.to_string()),
                            thought_signature: None,
                        });
                    }
                }
            }
        }

        ConversationItem::Assistant(AssistantItem {
            content: Arc::<str>::from(content),
            tool_calls,
            model_id: resp.model_version,
            model_fingerprint: None,
            reasoning_effort: None,
        })
    }
}

impl From<crate::google_ai_studio::GenerateContentResponse> for ConversationResponse {
    fn from(resp: crate::google_ai_studio::GenerateContentResponse) -> Self {
        use crate::google_ai_studio::FinishReason;

        let model = resp.model_version.clone().unwrap_or_default();
        let usage = resp.usage_metadata.as_ref().map(|u| TokenUsage {
            prompt_tokens: u.prompt_token_count.unwrap_or(0),
            completion_tokens: u.candidates_token_count.unwrap_or(0),
            total_tokens: u.total_token_count.unwrap_or(0),
            reasoning_tokens: u.thoughts_token_count.unwrap_or(0),
            cached_prompt_tokens: u.cached_content_token_count.unwrap_or(0),
            cache_creation_prompt_tokens: 0,
        });

        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut stop_reason = StopReason::Stop;

        if let Some(candidate) = resp.candidates.into_iter().next() {
            if let Some(finish_reason) = candidate.finish_reason {
                stop_reason = match finish_reason {
                    FinishReason::Stop => StopReason::Stop,
                    FinishReason::MaxTokens => StopReason::Length,
                    FinishReason::Safety
                    | FinishReason::Blocklist
                    | FinishReason::ProhibitedContent
                    | FinishReason::Spii
                    | FinishReason::ImageSafety => StopReason::ContentFilter,
                    _ => StopReason::Stop,
                };
            }
            if let Some(c) = candidate.content {
                for part in c.parts {
                    if part.thought == Some(true) {
                        continue;
                    }
                    if let Some(text) = part.text {
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(&text);
                    }
                    if let Some(fc) = part.function_call {
                        let id = fc
                            .id
                            .unwrap_or_else(|| format!("call_{}_{}", tool_calls.len(), fc.name));
                        tool_calls.push(ToolCall {
                            id: Arc::<str>::from(id),
                            name: fc.name,
                            arguments: Arc::<str>::from(fc.args.to_string()),
                            thought_signature: None,
                        });
                    }
                }
            }
        }

        let items = vec![ConversationItem::Assistant(AssistantItem {
            content: Arc::<str>::from(content),
            tool_calls,
            model_id: Some(model),
            model_fingerprint: None,
            reasoning_effort: None,
        })];

        ConversationResponse {
            items,
            usage,
            stop_reason: Some(stop_reason),
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        }
    }
}

// ============================================================================
// Gemini Interactions API Conversion
// ============================================================================

/// Normalize common MIME-type aliases to the canonical media MIME strings
/// accepted by the Gemini Interactions and Google AI Studio APIs.
pub fn normalize_gemini_media_mime(raw: &str) -> String {
    let base = raw
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match base.as_str() {
        "image/jpg" => "image/jpeg".to_owned(),
        "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => "audio/wav".to_owned(),
        "audio/mp4" | "audio/x-m4a" => "audio/m4a".to_owned(),
        "audio/x-flac" => "audio/flac".to_owned(),
        "audio/x-aiff" => "audio/aiff".to_owned(),
        "audio/x-aac" => "audio/aac".to_owned(),
        "audio/x-mpeg" => "audio/mpeg".to_owned(),
        "video/quicktime" => "video/mov".to_owned(),
        "video/x-msvideo" => "video/avi".to_owned(),
        "video/x-ms-wmv" => "video/wmv".to_owned(),
        _ => base,
    }
}

/// Infer a canonical Gemini-supported multimodal MIME type from a file
/// extension (case-insensitive, with or without a leading `.`).
pub fn infer_media_mime_from_extension(ext: &str) -> Option<&'static str> {
    let clean = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    match clean.as_str() {
        // Images
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "heic" => Some("image/heic"),
        "heif" => Some("image/heif"),
        "gif" => Some("image/gif"),
        "bmp" => Some("image/bmp"),
        "tif" | "tiff" => Some("image/tiff"),
        // Audio
        "wav" => Some("audio/wav"),
        "mp3" => Some("audio/mpeg"),
        "aiff" | "aif" => Some("audio/aiff"),
        "aac" => Some("audio/aac"),
        "ogg" | "oga" => Some("audio/ogg"),
        "flac" => Some("audio/flac"),
        "m4a" => Some("audio/m4a"),
        "opus" => Some("audio/opus"),
        "weba" => Some("audio/webm"),
        "pcm" | "l16" => Some("audio/l16"),
        // Video
        "mp4" | "m4v" => Some("video/mp4"),
        "mpeg" => Some("video/mpeg"),
        "mpg" => Some("video/mpg"),
        "mov" => Some("video/mov"),
        "avi" => Some("video/avi"),
        "flv" => Some("video/x-flv"),
        "webm" => Some("video/webm"),
        "wmv" => Some("video/wmv"),
        "3gp" | "3gpp" => Some("video/3gpp"),
        // Documents (PDF, CSV, Office, OpenDocument)
        "pdf" => Some("application/pdf"),
        "csv" => Some("text/csv"),
        "pptx" => Some("application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        "ppt" => Some("application/vnd.ms-powerpoint"),
        "odp" => Some("application/vnd.oasis.opendocument.presentation"),
        "docx" => Some("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        "doc" => Some("application/msword"),
        "dotx" => Some("application/vnd.openxmlformats-officedocument.wordprocessingml.template"),
        "odt" => Some("application/vnd.oasis.opendocument.text"),
        "xlsx" => Some("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        "xls" => Some("application/vnd.ms-excel"),
        "ods" => Some("application/vnd.oasis.opendocument.spreadsheet"),
        _ => None,
    }
}

fn parse_data_uri_mime(header: &str) -> Option<String> {
    let normalized = normalize_gemini_media_mime(header);
    (!normalized.is_empty() && normalized != "base64").then_some(normalized)
}

fn is_remote_media_uri(url: &str) -> bool {
    url.starts_with("https://") || url.starts_with("http://") || url.starts_with("gs://")
}

fn is_youtube_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.starts_with("https://www.youtube.com/")
        || lower.starts_with("https://youtube.com/")
        || lower.starts_with("https://m.youtube.com/")
        || lower.starts_with("https://youtu.be/")
        || lower.starts_with("http://www.youtube.com/")
        || lower.starts_with("http://youtube.com/")
        || lower.starts_with("http://youtu.be/")
}

fn infer_media_mime_from_path_or_url(filename: Option<&str>, url: &str) -> Option<&'static str> {
    fn ext_of(s: &str) -> Option<&str> {
        let no_frag = s.split(['?', '#']).next().unwrap_or(s);
        let segment = no_frag.rsplit('/').next().unwrap_or(no_frag);
        let (_, ext) = segment.rsplit_once('.')?;
        Some(ext)
    }
    if let Some(name) = filename
        && let Some(ext) = ext_of(name)
        && let Some(mime) = infer_media_mime_from_extension(ext)
    {
        return Some(mime);
    }
    if !url.starts_with("data:")
        && let Some(ext) = ext_of(url)
        && let Some(mime) = infer_media_mime_from_extension(ext)
    {
        return Some(mime);
    }
    None
}

fn image_url_to_interaction_content(url: &str) -> crate::gemini_interactions::InteractionContent {
    use crate::gemini_interactions::InteractionContent;
    if let Some(rest) = url.strip_prefix("data:") {
        if let Some((header, data)) = rest.split_once(',') {
            let mime_type = parse_data_uri_mime(header).unwrap_or_else(|| "image/png".to_owned());
            if mime_type.starts_with("audio/") {
                InteractionContent::audio_data(mime_type, data)
            } else if mime_type.starts_with("video/") {
                InteractionContent::video_data(mime_type, data)
            } else if mime_type.starts_with("image/") {
                InteractionContent::image_data(mime_type, data)
            } else {
                InteractionContent::document_data(mime_type, data)
            }
        } else {
            InteractionContent::text(format!("[invalid image: {url}]"))
        }
    } else if is_remote_media_uri(url) {
        InteractionContent::image_uri(url, None)
    } else {
        InteractionContent::text(format!("[image: {url}]"))
    }
}

fn file_url_to_interaction_content(
    filename: Option<&str>,
    url: &str,
) -> crate::gemini_interactions::InteractionContent {
    use crate::gemini_interactions::InteractionContent;
    if let Some(rest) = url.strip_prefix("data:") {
        if let Some((header, data)) = rest.split_once(',') {
            let mime_type = parse_data_uri_mime(header)
                .or_else(|| infer_media_mime_from_path_or_url(filename, url).map(str::to_owned))
                .unwrap_or_else(|| "application/pdf".to_owned());
            if mime_type.starts_with("image/") {
                InteractionContent::image_data(mime_type, data)
            } else if mime_type.starts_with("audio/") {
                InteractionContent::audio_data(mime_type, data)
            } else if mime_type.starts_with("video/") {
                InteractionContent::video_data(mime_type, data)
            } else {
                InteractionContent::document_data(mime_type, data)
            }
        } else {
            InteractionContent::text(format!("[invalid file: {}]", filename.unwrap_or(url)))
        }
    } else if is_remote_media_uri(url) {
        if is_youtube_url(url) {
            return InteractionContent::video_uri(url, None);
        }
        let inferred = infer_media_mime_from_path_or_url(filename, url);
        match inferred {
            Some(mime) if mime.starts_with("image/") => {
                InteractionContent::image_uri(url, Some(mime.to_owned()))
            }
            Some(mime) if mime.starts_with("audio/") => {
                InteractionContent::audio_uri(url, Some(mime.to_owned()))
            }
            Some(mime) if mime.starts_with("video/") => {
                InteractionContent::video_uri(url, Some(mime.to_owned()))
            }
            other => InteractionContent::document_uri(url, other.map(str::to_owned)),
        }
    } else {
        InteractionContent::text(format!("[file: {}]", filename.unwrap_or(url)))
    }
}

fn gemini_interactions_thinking_level(
    model: Option<&str>,
    effort: crate::ReasoningEffort,
) -> Option<crate::gemini_interactions::ThinkingLevel> {
    use crate::gemini_interactions::ThinkingLevel;
    let lower = model.unwrap_or("").to_ascii_lowercase();
    let rejects_minimal =
        lower.contains("gemini-4") || lower.contains("3.1-pro") || lower.contains("3.7-flash");
    let supports_xhigh = lower.contains("hydrogen") || lower.contains("neon");
    match effort {
        crate::ReasoningEffort::None => None,
        crate::ReasoningEffort::Minimal => Some(if rejects_minimal {
            ThinkingLevel::Low
        } else {
            ThinkingLevel::Minimal
        }),
        crate::ReasoningEffort::Low => Some(ThinkingLevel::Low),
        crate::ReasoningEffort::Medium => Some(ThinkingLevel::Medium),
        crate::ReasoningEffort::High => Some(ThinkingLevel::High),
        crate::ReasoningEffort::Xhigh
        | crate::ReasoningEffort::Max
        | crate::ReasoningEffort::Ultra => Some(if supports_xhigh {
            ThinkingLevel::Xhigh
        } else {
            ThinkingLevel::High
        }),
    }
}

/// Google's documented placeholder thought signature for a function call
/// whose real signature is unavailable. Gemini then skips signature
/// validation for that call instead of rejecting the request.
pub const GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR: &str = "skip_thought_signature_validator";

/// Convert a [`ConversationRequest`] into a stateless Gemini Interactions API
/// [`CreateInteractionRequest`].
///
/// Images and documents are serialized using Interactions' native `image` and
/// `document` content blocks (never Chat Completions `image_url`), in both
/// `user_input` and `function_result` steps.
pub fn build_gemini_interactions_request(
    req: &ConversationRequest,
) -> crate::gemini_interactions::CreateInteractionRequest {
    use crate::gemini_interactions::{
        AllowedTools, CreateInteractionRequest, FunctionResultValue, GenerationConfig,
        InteractionContent, InteractionInput, InteractionTool, InteractionToolChoice,
        ResponseFormat, Step, ThinkingSummaries, ToolChoiceConfig, ToolChoiceMode,
    };
    use std::collections::HashMap;

    let mut system_parts: Vec<String> = Vec::new();
    let mut steps: Vec<Step> = Vec::new();
    let mut tool_call_names: HashMap<String, String> = HashMap::new();
    let mut last_thought_signature: Option<String> = None;

    for item in &req.items {
        match item {
            ConversationItem::System(s) => {
                if !s.content.is_empty() {
                    system_parts.push(s.content.as_ref().to_owned());
                }
            }
            ConversationItem::User(u) => {
                last_thought_signature = None;
                let mut content: Vec<InteractionContent> = u
                    .content
                    .iter()
                    .map(|part| match part {
                        ContentPart::Text { text } => InteractionContent::text(text.as_ref()),
                        ContentPart::Image { url } => {
                            image_url_to_interaction_content(url.as_ref())
                        }
                        ContentPart::File { filename, url } => {
                            file_url_to_interaction_content(filename.as_deref(), url.as_ref())
                        }
                    })
                    .collect();
                if content.is_empty() {
                    content.push(InteractionContent::text(""));
                }
                steps.push(Step::UserInput { content });
            }
            ConversationItem::Reasoning(r) => {
                let signature = r
                    .encrypted_content
                    .as_deref()
                    .filter(|value| !value.is_empty())
                    .map(str::to_owned);
                // Stateless Interactions replay requires a valid signature on
                // every `thought` step. Drop unsigned reasoning items (e.g. from
                // cross-provider history) so Gemini does not reject the turn.
                if let Some(sig) = signature {
                    let summary_text = reasoning_item_text(r);
                    let summary = (!summary_text.is_empty())
                        .then(|| vec![InteractionContent::text(summary_text)]);
                    last_thought_signature = Some(sig.clone());
                    steps.push(Step::Thought {
                        signature: Some(sig),
                        summary,
                    });
                }
            }
            ConversationItem::Assistant(a) => {
                if !a.content.is_empty() {
                    steps.push(Step::ModelOutput {
                        content: vec![InteractionContent::text(a.content.as_ref())],
                    });
                }
                for tc in &a.tool_calls {
                    tool_call_names.insert(tc.id.to_string(), tc.name.clone());
                    if let Some(sig) = tc
                        .thought_signature
                        .as_deref()
                        .filter(|value| !value.is_empty())
                        && last_thought_signature.as_deref() != Some(sig)
                    {
                        steps.push(Step::Thought {
                            signature: Some(sig.to_owned()),
                            summary: None,
                        });
                        last_thought_signature = Some(sig.to_owned());
                    } else if last_thought_signature.is_none() {
                        // Gemini rejects the whole request (400 "Function call
                        // is missing a thought_signature") when a replayed call
                        // has no signed thought before it: a signature lost in
                        // transit, or calls from another provider. Google's
                        // documented placeholder keeps the turn valid.
                        steps.push(Step::Thought {
                            signature: Some(GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR.to_owned()),
                            summary: None,
                        });
                        last_thought_signature =
                            Some(GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR.to_owned());
                    }
                    let arguments = match serde_json::from_str::<serde_json::Value>(&tc.arguments) {
                        Ok(val @ serde_json::Value::Object(_)) => val,
                        _ => serde_json::json!({}),
                    };
                    steps.push(Step::FunctionCall {
                        id: tc.id.to_string(),
                        name: tc.name.clone(),
                        arguments,
                        signature: None,
                    });
                }
                last_thought_signature = None;
            }
            ConversationItem::ToolResult(t) => {
                last_thought_signature = None;
                let name = tool_call_names
                    .get(&t.tool_call_id)
                    .cloned()
                    .unwrap_or_else(|| t.tool_call_id.clone());
                let mut parts: Vec<InteractionContent> = if !t.ordered_content.is_empty() {
                    t.ordered_content
                        .iter()
                        .map(|part| match part {
                            CustomToolOutputContent::Text { text } => {
                                InteractionContent::text(text.as_ref())
                            }
                            CustomToolOutputContent::Image { url, .. } => {
                                image_url_to_interaction_content(url.as_ref())
                            }
                        })
                        .collect()
                } else {
                    let mut out = Vec::new();
                    if !t.content.is_empty() || t.images.is_empty() {
                        out.push(InteractionContent::text(t.content.as_ref()));
                    }
                    for img in &t.images {
                        match img {
                            ContentPart::Image { url } => {
                                out.push(image_url_to_interaction_content(url.as_ref()));
                            }
                            ContentPart::File { filename, url } => {
                                out.push(file_url_to_interaction_content(
                                    filename.as_deref(),
                                    url.as_ref(),
                                ));
                            }
                            ContentPart::Text { text } => {
                                out.push(InteractionContent::text(text.as_ref()));
                            }
                        }
                    }
                    out
                };
                if parts.is_empty() {
                    parts.push(InteractionContent::text(""));
                }
                steps.push(Step::FunctionResult {
                    call_id: t.tool_call_id.clone(),
                    name: Some(name),
                    result: FunctionResultValue::Parts(parts),
                    is_error: None,
                });
            }
            ConversationItem::CustomToolOutput(output) => {
                last_thought_signature = None;
                let name = output.name.clone().unwrap_or_else(|| {
                    tool_call_names
                        .get(&output.call_id)
                        .cloned()
                        .unwrap_or_else(|| output.call_id.clone())
                });
                let mut parts: Vec<InteractionContent> = output
                    .content
                    .iter()
                    .map(|part| match part {
                        CustomToolOutputContent::Text { text } => {
                            InteractionContent::text(text.as_ref())
                        }
                        CustomToolOutputContent::Image { url, .. } => {
                            image_url_to_interaction_content(url.as_ref())
                        }
                    })
                    .collect();
                if parts.is_empty() {
                    parts.push(InteractionContent::text(""));
                }
                steps.push(Step::FunctionResult {
                    call_id: output.call_id.clone(),
                    name: Some(name),
                    result: FunctionResultValue::Parts(parts),
                    is_error: None,
                });
            }
            ConversationItem::BackendToolCall(b) => {
                last_thought_signature = None;
                steps.push(Step::ModelOutput {
                    content: vec![InteractionContent::text(b.text_summary())],
                });
            }
        }
    }

    if matches!(
        steps.last(),
        Some(Step::ModelOutput { .. } | Step::Thought { .. })
    ) {
        steps.push(Step::UserInput {
            content: vec![InteractionContent::text("Continue.")],
        });
    }

    let system_instruction = (!system_parts.is_empty()).then(|| system_parts.join("\n\n"));

    let mut tools: Vec<InteractionTool> = Vec::new();
    let has_google_search = req.hosted_tools.iter().any(|tool| {
        matches!(
            tool,
            HostedTool::GoogleSearch { .. } | HostedTool::WebSearch { .. }
        )
    });
    let has_url_context = req
        .hosted_tools
        .iter()
        .any(|tool| matches!(tool, HostedTool::UrlContext));
    if has_google_search {
        tools.push(InteractionTool::GoogleSearch { search_types: None });
    }
    if has_url_context {
        tools.push(InteractionTool::UrlContext {});
    }
    for t in &req.tools {
        tools.push(InteractionTool::Function {
            name: t.name.clone(),
            description: t.description.clone(),
            parameters: Some(t.parameters.clone()),
            defer_loading: None,
            short_description: None,
        });
    }
    let tools = (!tools.is_empty()).then_some(tools);

    let tool_choice = req.tool_choice.as_ref().map(|tc| match tc {
        ConversationToolChoice::Auto | ConversationToolChoice::Custom(_) => {
            InteractionToolChoice::Mode(ToolChoiceMode::Auto)
        }
        ConversationToolChoice::Required => InteractionToolChoice::Mode(ToolChoiceMode::Any),
        ConversationToolChoice::None => InteractionToolChoice::Mode(ToolChoiceMode::None),
        ConversationToolChoice::Function(name) => InteractionToolChoice::Config(ToolChoiceConfig {
            allowed_tools: Some(AllowedTools {
                mode: Some(ToolChoiceMode::Any),
                tools: vec![name.clone()],
            }),
        }),
    });

    let thinking_level = req
        .reasoning_effort
        .and_then(|effort| gemini_interactions_thinking_level(req.model.as_deref(), effort));
    let thinking_summaries = thinking_level.map(|_| ThinkingSummaries::Auto);

    let omit_sampling = gemini_native_omits_sampling(req.model.as_deref());
    let temperature = if omit_sampling { None } else { req.temperature };
    let top_p = if omit_sampling { None } else { req.top_p };

    let generation_config = if temperature.is_some()
        || top_p.is_some()
        || req.max_output_tokens.is_some()
        || tool_choice.is_some()
        || thinking_level.is_some()
    {
        Some(GenerationConfig {
            temperature,
            top_p,
            seed: None,
            stop_sequences: None,
            tool_choice,
            thinking_level,
            thinking_summaries,
            max_output_tokens: req.max_output_tokens,
        })
    } else {
        None
    };

    let response_format = req.json_schema.as_ref().map(|schema| ResponseFormat::Text {
        mime_type: Some("application/json".to_owned()),
        schema: Some(schema.clone()),
    });

    let service_tier = req.service_tier.as_deref().and_then(|tier| {
        let lower = tier.trim().to_ascii_lowercase();
        matches!(lower.as_str(), "flex" | "priority" | "standard").then_some(lower)
    });

    CreateInteractionRequest {
        model: req.model.clone().unwrap_or_default(),
        system_instruction,
        input: InteractionInput::Steps(steps),
        tools,
        generation_config,
        response_format,
        previous_interaction_id: None,
        service_tier,
        store: Some(false),
        stream: None,
        background: None,
    }
}

impl From<crate::gemini_interactions::Interaction> for ConversationItem {
    fn from(resp: crate::gemini_interactions::Interaction) -> Self {
        use crate::gemini_interactions::Step;
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        for step in resp.steps {
            match step {
                Step::ModelOutput { content: parts } => {
                    for part in parts {
                        if let Some(text) = part.as_text() {
                            if !content.is_empty() && !text.is_empty() {
                                content.push('\n');
                            }
                            content.push_str(text);
                        }
                    }
                }
                Step::FunctionCall {
                    id,
                    name,
                    arguments,
                    signature: _,
                } => {
                    let call_id = if id.is_empty() {
                        format!("call_{}_{}", tool_calls.len(), name)
                    } else {
                        id
                    };
                    tool_calls.push(ToolCall {
                        id: Arc::<str>::from(call_id),
                        name,
                        arguments: Arc::<str>::from(arguments.to_string()),
                        thought_signature: None,
                    });
                }
                _ => {}
            }
        }
        ConversationItem::Assistant(AssistantItem {
            content: Arc::<str>::from(content),
            tool_calls,
            model_id: resp.model,
            model_fingerprint: None,
            reasoning_effort: None,
        })
    }
}

impl From<crate::gemini_interactions::Interaction> for ConversationResponse {
    fn from(resp: crate::gemini_interactions::Interaction) -> Self {
        use crate::gemini_interactions::{InteractionStatus, Step};

        let model = resp.model.clone();
        let usage = resp.usage.as_ref().map(|u| TokenUsage {
            prompt_tokens: u.total_input_tokens.unwrap_or(0),
            completion_tokens: u.total_output_tokens.unwrap_or(0),
            total_tokens: u.total_tokens.unwrap_or(0),
            reasoning_tokens: u.total_thought_tokens.unwrap_or(0),
            cached_prompt_tokens: u.total_cached_tokens.unwrap_or(0),
            cache_creation_prompt_tokens: 0,
        });

        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut items = Vec::new();

        for step in resp.steps {
            match step {
                Step::Thought { signature, summary } => {
                    let summary_parts: Vec<rs::SummaryPart> = summary
                        .unwrap_or_default()
                        .into_iter()
                        .filter_map(|c| {
                            c.as_text().map(|t| {
                                rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                                    text: t.to_owned(),
                                })
                            })
                        })
                        .collect();
                    let sig = signature.filter(|s| !s.is_empty());
                    if !summary_parts.is_empty() || sig.is_some() {
                        items.push(ConversationItem::Reasoning(rs::ReasoningItem {
                            id: String::new(),
                            summary: summary_parts,
                            content: None,
                            encrypted_content: sig,
                            status: None,
                        }));
                    }
                }
                Step::ModelOutput { content: parts } => {
                    for part in parts {
                        if let Some(text) = part.as_text() {
                            if !content.is_empty() && !text.is_empty() {
                                content.push('\n');
                            }
                            content.push_str(text);
                        }
                    }
                }
                Step::FunctionCall {
                    id,
                    name,
                    arguments,
                    signature: _,
                } => {
                    let call_id = if id.is_empty() {
                        format!("call_{}_{}", tool_calls.len(), name)
                    } else {
                        id
                    };
                    tool_calls.push(ToolCall {
                        id: Arc::<str>::from(call_id),
                        name,
                        arguments: Arc::<str>::from(arguments.to_string()),
                        thought_signature: None,
                    });
                }
                _ => {}
            }
        }

        let stop_reason = match resp.status {
            Some(InteractionStatus::Incomplete) => StopReason::Length,
            Some(InteractionStatus::RequiresAction) => StopReason::ToolCalls,
            _ if !tool_calls.is_empty() => StopReason::ToolCalls,
            _ => StopReason::Stop,
        };

        items.push(ConversationItem::Assistant(AssistantItem {
            content: Arc::<str>::from(content),
            tool_calls,
            model_id: model,
            model_fingerprint: None,
            reasoning_effort: None,
        }));

        ConversationResponse {
            items,
            usage,
            stop_reason: Some(stop_reason),
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: resp.id,
            raw_stop_reason: resp.status.map(|s| format!("{s:?}")),
            stop_sequence: None,
        }
    }
}

#[cfg(test)]
mod gemini_interactions_tests {
    use super::*;
    use crate::gemini_interactions::{
        FunctionResultValue, Interaction, InteractionContent, InteractionInput, InteractionStatus,
        InteractionTool, InteractionUsage, ResponseFormat, Step, ThinkingLevel, ThinkingSummaries,
    };

    #[test]
    fn multimodal_user_and_tool_images_use_native_image_parts_never_image_url() {
        let mut user = ConversationItem::user("Inspect this screenshot");
        user.add_image("data:image/png;base64,iVBORw0KGgo=");
        let assistant = ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: Arc::from("call_read_1"),
            name: "read".to_owned(),
            arguments: Arc::from(r#"{"path":"diagram.png"}"#),
            thought_signature: None,
        }]);
        let tool_result = ConversationItem::tool_result_with_images(
            "call_read_1",
            "Read image file: diagram.png",
            vec![ContentPart::Image {
                url: Arc::from("data:image/jpeg;base64,/9j/4AAQ"),
            }],
        );
        let ordered_tool_result = ConversationItem::tool_result_with_ordered_content(
            "call_read_2",
            vec![
                CustomToolOutputContent::text("Captured page"),
                CustomToolOutputContent::image(
                    "data:image/webp;base64,UklGRg==",
                    CustomToolOutputImageDetail::Auto,
                ),
            ],
        );

        let req = ConversationRequest {
            model: Some("gemini-4-hydrogen".to_owned()),
            items: vec![
                ConversationItem::system("Be concise."),
                user,
                assistant,
                tool_result,
                ordered_tool_result,
            ],
            tools: vec![ToolSpec {
                name: "read".to_owned(),
                description: Some("Read a file".to_owned()),
                parameters: serde_json::json!({"type": "object"}),
            }],
            hosted_tools: vec![
                HostedTool::GoogleSearch { options: None },
                HostedTool::UrlContext,
            ],
            temperature: Some(0.7),
            top_p: Some(0.95),
            reasoning_effort: Some(crate::ReasoningEffort::Minimal),
            json_schema: Some(serde_json::json!({"type": "object"})),
            ..Default::default()
        };

        let wire = build_gemini_interactions_request(&req);
        let json = serde_json::to_value(&wire).expect("serializes");
        let serialized = json.to_string();
        assert!(
            !serialized.contains("\"image_url\""),
            "Interactions API must never emit Chat Completions image_url parts: {serialized}"
        );
        assert_eq!(wire.store, Some(false));
        assert_eq!(wire.system_instruction.as_deref(), Some("Be concise."));

        let InteractionInput::Steps(steps) = &wire.input else {
            panic!("expected StepList input");
        };
        assert_eq!(
            steps[0],
            Step::UserInput {
                content: vec![
                    InteractionContent::text("Inspect this screenshot"),
                    InteractionContent::image_data("image/png", "iVBORw0KGgo="),
                ],
            }
        );
        // The unsigned call gets Google's placeholder signature step first.
        assert_eq!(
            steps[1],
            Step::Thought {
                signature: Some(GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR.to_owned()),
                summary: None,
            }
        );
        assert_eq!(
            steps[3],
            Step::FunctionResult {
                call_id: "call_read_1".to_owned(),
                name: Some("read".to_owned()),
                result: FunctionResultValue::Parts(vec![
                    InteractionContent::text("Read image file: diagram.png"),
                    InteractionContent::image_data("image/jpeg", "/9j/4AAQ"),
                ]),
                is_error: None,
            }
        );
        assert_eq!(
            steps[4],
            Step::FunctionResult {
                call_id: "call_read_2".to_owned(),
                name: Some("call_read_2".to_owned()),
                result: FunctionResultValue::Parts(vec![
                    InteractionContent::text("Captured page"),
                    InteractionContent::image_data("image/webp", "UklGRg=="),
                ]),
                is_error: None,
            }
        );

        let gen_cfg = wire.generation_config.as_ref().expect("generation_config");
        assert!(gen_cfg.temperature.is_none(), "Gemini 4 omits temperature");
        assert!(gen_cfg.top_p.is_none(), "Gemini 4 omits top_p");
        assert_eq!(
            gen_cfg.thinking_level,
            Some(ThinkingLevel::Low),
            "Gemini 4 clamps minimal to low"
        );
        assert_eq!(gen_cfg.thinking_summaries, Some(ThinkingSummaries::Auto));
        assert_eq!(
            wire.response_format,
            Some(ResponseFormat::Text {
                mime_type: Some("application/json".to_owned()),
                schema: Some(serde_json::json!({"type": "object"})),
            })
        );
        let tools = wire.tools.as_ref().expect("tools");
        assert!(matches!(tools[0], InteractionTool::GoogleSearch { .. }));
        assert!(matches!(tools[1], InteractionTool::UrlContext {}));
        assert!(matches!(tools[2], InteractionTool::Function { .. }));
    }

    #[test]
    fn interactions_replay_never_sends_an_unsigned_function_call() {
        let call = |id: &str, signature: Option<&str>| ToolCall {
            id: Arc::from(id),
            name: "read".to_owned(),
            arguments: Arc::from("{}"),
            thought_signature: signature.map(str::to_owned),
        };
        let signed_reasoning = ConversationItem::Reasoning(rs::ReasoningItem {
            id: String::new(),
            summary: Vec::new(),
            content: None,
            encrypted_content: Some("sig_real".to_owned()),
            status: None,
        });
        let unsigned_reasoning = ConversationItem::Reasoning(synthesized_reasoning_item(
            "summary whose signature was lost",
        ));
        let req = ConversationRequest {
            model: Some("gemini-4-neon".to_owned()),
            items: vec![
                ConversationItem::user("go"),
                // Signed turn: the real signature, no placeholder.
                signed_reasoning,
                ConversationItem::assistant_tool_calls(vec![call("a1", None), call("a2", None)]),
                ConversationItem::tool_result("a1", "ok"),
                ConversationItem::tool_result("a2", "ok"),
                // Signature lost in transit: one placeholder covers the batch.
                unsigned_reasoning,
                ConversationItem::assistant_tool_calls(vec![call("b1", None), call("b2", None)]),
                ConversationItem::tool_result("b1", "ok"),
                ConversationItem::tool_result("b2", "ok"),
                // Signature carried on the call itself.
                ConversationItem::assistant_tool_calls(vec![call("c1", Some("sig_on_call"))]),
                ConversationItem::tool_result("c1", "ok"),
            ],
            ..Default::default()
        };

        let wire = build_gemini_interactions_request(&req);
        let InteractionInput::Steps(steps) = &wire.input else {
            panic!("expected StepList input");
        };
        let signature = |index: usize| match &steps[index] {
            Step::Thought { signature, .. } => signature.as_deref(),
            other => panic!("step {index} is not a thought: {other:?}"),
        };
        let call_id = |index: usize| match &steps[index] {
            Step::FunctionCall { id, signature, .. } => {
                assert!(signature.is_none(), "requests never set a call signature");
                id.as_str()
            }
            other => panic!("step {index} is not a function call: {other:?}"),
        };
        assert_eq!(signature(1), Some("sig_real"));
        assert_eq!((call_id(2), call_id(3)), ("a1", "a2"));
        assert_eq!(signature(6), Some(GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR));
        assert_eq!((call_id(7), call_id(8)), ("b1", "b2"));
        assert_eq!(signature(11), Some("sig_on_call"));
        assert_eq!(call_id(12), "c1");
        assert_eq!(steps.len(), 14);
    }

    #[test]
    fn multimodal_video_audio_pdf_and_office_documents_route_to_native_blocks() {
        let mut user = ConversationItem::user("Analyze all of these");
        user.add_file(
            Some("clip.mov".to_owned()),
            "data:video/quicktime;base64,AAAA",
        );
        user.add_file(None, "https://www.youtube.com/watch?v=9hE5-98ZeCg");
        user.add_file(Some("memo.wav".to_owned()), "data:audio/x-wav;base64,BBBB");
        user.add_file(
            Some("spec.pdf".to_owned()),
            "data:application/pdf;base64,CCCC",
        );
        user.add_file(
            Some("budget.xlsx".to_owned()),
            "data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,DDDD",
        );
        let assistant = ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: Arc::from("call_media"),
            name: "read".to_owned(),
            arguments: Arc::from(r#"{"path":"meeting.mp3"}"#),
            thought_signature: None,
        }]);
        let tool_result = ConversationItem::tool_result_with_images(
            "call_media",
            "Read media file: meeting.mp3",
            vec![
                ContentPart::File {
                    filename: Some(Arc::from("meeting.mp3")),
                    url: Arc::from("data:audio/mpeg;base64,EEEE"),
                },
                ContentPart::File {
                    filename: Some(Arc::from("demo.mp4")),
                    url: Arc::from("data:video/mp4;base64,FFFF"),
                },
            ],
        );

        let req = ConversationRequest {
            model: Some("gemini-4-hydrogen".to_owned()),
            items: vec![user, assistant, tool_result],
            ..Default::default()
        };

        let wire = build_gemini_interactions_request(&req);
        let InteractionInput::Steps(steps) = &wire.input else {
            panic!("expected StepList input");
        };
        assert_eq!(
            steps[0],
            Step::UserInput {
                content: vec![
                    InteractionContent::text("Analyze all of these"),
                    InteractionContent::video_data("video/mov", "AAAA"),
                    InteractionContent::video_uri(
                        "https://www.youtube.com/watch?v=9hE5-98ZeCg",
                        None,
                    ),
                    InteractionContent::audio_data("audio/wav", "BBBB"),
                    InteractionContent::document_data("application/pdf", "CCCC"),
                    InteractionContent::document_data(
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        "DDDD",
                    ),
                ],
            }
        );
        assert_eq!(
            steps[3],
            Step::FunctionResult {
                call_id: "call_media".to_owned(),
                name: Some("read".to_owned()),
                result: FunctionResultValue::Parts(vec![
                    InteractionContent::text("Read media file: meeting.mp3"),
                    InteractionContent::audio_data("audio/mpeg", "EEEE"),
                    InteractionContent::video_data("video/mp4", "FFFF"),
                ]),
                is_error: None,
            }
        );

        let ai_studio = build_google_ai_studio_request(&req);
        assert_eq!(ai_studio.contents[0].parts.len(), 6);
        assert_eq!(
            ai_studio.contents[0].parts[1]
                .inline_data
                .as_ref()
                .map(|b| b.mime_type.as_str()),
            Some("video/mov")
        );
        assert_eq!(
            ai_studio.contents[0].parts[2]
                .file_data
                .as_ref()
                .map(|f| f.file_uri.as_str()),
            Some("https://www.youtube.com/watch?v=9hE5-98ZeCg")
        );
        assert_eq!(
            ai_studio.contents[0].parts[3]
                .inline_data
                .as_ref()
                .map(|b| b.mime_type.as_str()),
            Some("audio/wav")
        );
        assert_eq!(
            ai_studio.contents[2].parts.len(),
            3,
            "Google AI Studio tool turn should include functionResponse + audio + video inline_data"
        );
    }

    #[test]
    fn interaction_response_maps_thought_calls_and_usage() {
        let resp = Interaction {
            id: Some("v1_int_1".to_owned()),
            model: Some("gemini-4-hydrogen".to_owned()),
            status: Some(InteractionStatus::RequiresAction),
            steps: vec![
                Step::Thought {
                    signature: Some("sig_xyz".to_owned()),
                    summary: Some(vec![InteractionContent::text("checking file")]),
                },
                Step::ModelOutput {
                    content: vec![InteractionContent::text("Let me read that.")],
                },
                Step::FunctionCall {
                    id: "call_1".to_owned(),
                    name: "read".to_owned(),
                    arguments: serde_json::json!({"path": "a.png"}),
                    signature: None,
                },
            ],
            usage: Some(InteractionUsage {
                total_input_tokens: Some(100),
                total_cached_tokens: Some(40),
                total_output_tokens: Some(25),
                total_thought_tokens: Some(15),
                total_tokens: Some(140),
                ..Default::default()
            }),
            errors: Vec::new(),
        };

        let conv = ConversationResponse::from(resp);
        assert_eq!(conv.stop_reason, Some(StopReason::ToolCalls));
        assert_eq!(conv.message_id.as_deref(), Some("v1_int_1"));
        let usage = conv.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 25);
        assert_eq!(usage.reasoning_tokens, 15);
        assert_eq!(usage.cached_prompt_tokens, 40);
        assert_eq!(usage.total_tokens, 140);
        assert_eq!(conv.items.len(), 2);
        match &conv.items[0] {
            ConversationItem::Reasoning(r) => {
                assert_eq!(r.encrypted_content.as_deref(), Some("sig_xyz"));
            }
            other => panic!("expected Reasoning item, got {other:?}"),
        }
        match &conv.items[1] {
            ConversationItem::Assistant(a) => {
                assert_eq!(a.content.as_ref(), "Let me read that.");
                assert_eq!(a.tool_calls.len(), 1);
                assert_eq!(a.tool_calls[0].id.as_ref(), "call_1");
                assert_eq!(a.tool_calls[0].name, "read");
            }
            other => panic!("expected Assistant item, got {other:?}"),
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod google_ai_studio_tests {
    use super::*;
    use crate::google_ai_studio::{
        Candidate, Content, FinishReason, FunctionCallingMode, GenerateContentResponse, Part,
        UsageMetadata,
    };
    use crate::{
        ConversationRequest, ConversationToolChoice, ReasoningEffort, StopReason, ToolSpec,
    };

    #[test]
    fn build_request_maps_system_user_assistant_and_tools() {
        let request = ConversationRequest {
            items: vec![
                ConversationItem::system("You are a helpful assistant."),
                ConversationItem::user("Hello!"),
                ConversationItem::Assistant(AssistantItem {
                    content: Arc::<str>::from("Calling a tool"),
                    tool_calls: vec![ToolCall {
                        id: Arc::<str>::from("call_1"),
                        name: "bash".to_string(),
                        arguments: Arc::<str>::from(r#"{"cmd":"echo hi"}"#),
                        thought_signature: None,
                    }],
                    model_id: None,
                    model_fingerprint: None,
                    reasoning_effort: None,
                }),
                ConversationItem::tool_result("call_1", r#"{"stdout":"hi"}"#),
            ],
            tools: vec![ToolSpec {
                name: "bash".to_string(),
                description: Some("Execute a bash command".to_string()),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "cmd": { "type": "string" }
                    }
                }),
            }],
            tool_choice: Some(ConversationToolChoice::Auto),
            reasoning_effort: Some(ReasoningEffort::High),
            temperature: Some(0.7),
            max_output_tokens: Some(4096),
            ..Default::default()
        };

        let mapped = build_google_ai_studio_request(&request);

        // System instruction
        assert_eq!(
            mapped.system_instruction,
            Some(Content {
                role: None,
                parts: vec![Part::text("You are a helpful assistant.")],
            })
        );

        // Contents
        assert_eq!(mapped.contents.len(), 3);
        assert_eq!(mapped.contents[0].role, Some("user".to_string()));
        assert_eq!(mapped.contents[0].parts, vec![Part::text("Hello!")]);

        assert_eq!(mapped.contents[1].role, Some("model".to_string()));
        assert_eq!(mapped.contents[1].parts.len(), 2);
        assert_eq!(mapped.contents[1].parts[0], Part::text("Calling a tool"));
        assert_eq!(
            mapped.contents[1].parts[1]
                .function_call
                .as_ref()
                .unwrap()
                .name,
            "bash"
        );

        assert_eq!(mapped.contents[2].role, Some("user".to_string()));
        assert_eq!(mapped.contents[2].parts.len(), 1);
        let fn_resp = mapped.contents[2].parts[0]
            .function_response
            .as_ref()
            .unwrap();
        assert_eq!(fn_resp.name, "bash");
        assert_eq!(fn_resp.response, serde_json::json!({ "stdout": "hi" }));

        // Tools
        let tools = mapped.tools.expect("tools present");
        assert_eq!(tools.len(), 1);
        let decls = tools[0].function_declarations.as_ref().unwrap();
        assert_eq!(decls.len(), 1);
        assert_eq!(decls[0].name, "bash");

        // Tool config
        let tool_config = mapped.tool_config.expect("tool_config present");
        assert_eq!(
            tool_config.function_calling_config.unwrap().mode,
            Some(FunctionCallingMode::Auto)
        );

        // Generation config
        let gen_config = mapped.generation_config.expect("gen_config present");
        assert_eq!(gen_config.temperature, Some(0.7));
        assert_eq!(gen_config.max_output_tokens, Some(4096));
        let thinking = gen_config.thinking_config.expect("thinking present");
        assert_eq!(thinking.thinking_budget, Some(16384));
        assert_eq!(thinking.include_thoughts, Some(true));
        assert!(thinking.thinking_level.is_none());
    }

    #[test]
    fn gemini_explicit_cache_is_omitted_on_gemini_4_and_applied_on_3() {
        let mut req = ConversationRequest::from_items(vec![ConversationItem::user("hi")]);
        req.model = Some("gemini-3.6-flash".into());
        req.cached_content = Some("cachedContents/abc".into());
        req.tools = vec![ToolSpec {
            name: "bash".into(),
            description: None,
            parameters: serde_json::json!({"type": "object"}),
        }];
        let mapped = build_google_ai_studio_request(&req);
        assert_eq!(mapped.cached_content.as_deref(), Some("cachedContents/abc"));
        assert!(mapped.system_instruction.is_none());
        assert!(mapped.tools.is_none());

        req.model = Some("gemini-4-hydrogen".into());
        let mapped = build_google_ai_studio_request(&req);
        assert_eq!(mapped.cached_content, None);
        assert!(mapped.tools.is_some());
    }

    #[test]
    fn cached_contents_create_copies_system_tools_and_contents() {
        let mut req = ConversationRequest::from_items(vec![
            ConversationItem::system("sys"),
            ConversationItem::user("hi"),
        ]);
        req.model = Some("gemini-3.6-flash".into());
        req.tools = vec![ToolSpec {
            name: "bash".into(),
            description: None,
            parameters: serde_json::json!({"type": "object"}),
        }];
        req.prompt_cache_key = Some("session-prefix".into());
        let created =
            cached_contents_create_request_from_conversation(&req, "3600s", "gemini-3-flash");
        assert_eq!(created.model, "models/gemini-3.6-flash");
        assert_eq!(created.display_name.as_deref(), Some("session-prefix"));
        assert_eq!(created.ttl.as_deref(), Some("3600s"));
        assert!(created.system_instruction.is_some());
        assert!(created.tools.is_some());
        assert!(!created.contents.is_empty());
    }

    #[test]
    fn cached_contents_create_uses_caller_default_model_when_request_omits_it() {
        let req = ConversationRequest::from_items(vec![ConversationItem::user("hi")]);
        let created =
            cached_contents_create_request_from_conversation(&req, "3600s", "gemini-3-flash");
        assert_eq!(created.model, "models/gemini-3-flash");
    }

    #[test]
    fn gemini_3_native_request_uses_thinking_level_not_budget() {
        let request = ConversationRequest {
            items: vec![ConversationItem::user("hi")],
            model: Some("gemini-3.8-flash".to_string()),
            reasoning_effort: Some(ReasoningEffort::High),
            hosted_tools: vec![HostedTool::GoogleSearch { options: None }],
            ..Default::default()
        };
        let mapped = build_google_ai_studio_request(&request);
        let thinking = mapped
            .generation_config
            .expect("gen")
            .thinking_config
            .expect("thinking");
        assert!(thinking.thinking_budget.is_none());
        assert_eq!(thinking.thinking_level.as_deref(), Some("high"));
        let tools = mapped.tools.expect("tools");
        assert!(tools.iter().any(|tool| tool.google_search.is_some()));
    }

    #[test]
    fn google_native_function_call_uses_per_call_thought_signature() {
        let request =
            ConversationRequest::from_items(vec![ConversationItem::assistant_tool_calls(vec![
                ToolCall {
                    id: Arc::from("call_1"),
                    name: "read".into(),
                    arguments: Arc::from("{}"),
                    thought_signature: Some("sig-a".into()),
                },
                ToolCall {
                    id: Arc::from("call_2"),
                    name: "write".into(),
                    arguments: Arc::from("{}"),
                    thought_signature: Some("sig-b".into()),
                },
            ])]);
        let mapped = build_google_ai_studio_request(&request);
        let parts = &mapped.contents[0].parts;
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].thought_signature.as_deref(), Some("sig-a"));
        assert_eq!(parts[1].thought_signature.as_deref(), Some("sig-b"));
        assert_eq!(
            parts[0]
                .function_call
                .as_ref()
                .map(|call| call.name.as_str()),
            Some("read")
        );
        assert_eq!(
            parts[1]
                .function_call
                .as_ref()
                .map(|call| call.name.as_str()),
            Some("write")
        );
    }

    #[test]
    fn chat_messages_fold_gemini_thought_signatures_into_extra_content() {
        let mut reasoning = synthesized_reasoning_item("");
        reasoning.encrypted_content = Some("sig-abc".to_owned());
        let items = vec![
            ConversationItem::Reasoning(reasoning),
            ConversationItem::assistant("ok"),
        ];
        let messages = conversation_to_chat_messages(items);
        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0]
                .extra_content
                .as_ref()
                .and_then(|value| value.pointer("/google/thought_signature"))
                .and_then(serde_json::Value::as_str),
            Some("sig-abc")
        );
    }

    #[test]
    fn chat_messages_fold_gemini_thought_signatures_onto_tool_calls() {
        let items = vec![ConversationItem::assistant_tool_calls(vec![
            ToolCall {
                id: Arc::from("call_1"),
                name: "read".into(),
                arguments: Arc::from("{}"),
                thought_signature: Some("sig-first".into()),
            },
            ToolCall {
                id: Arc::from("call_2"),
                name: "write".into(),
                arguments: Arc::from("{}"),
                thought_signature: Some("sig-second".into()),
            },
        ])];
        let messages = conversation_to_chat_messages(items);
        assert_eq!(messages.len(), 1);
        assert!(messages[0].extra_content.is_none());
        assert_eq!(
            google_thought_signature_from_extra(
                messages[0].tool_calls[0]
                    .extra_content
                    .as_ref()
                    .expect("first call extra_content")
            ),
            Some("sig-first")
        );
        assert_eq!(
            google_thought_signature_from_extra(
                messages[0].tool_calls[1]
                    .extra_content
                    .as_ref()
                    .expect("second call extra_content")
            ),
            Some("sig-second")
        );
    }

    #[test]
    fn pending_thought_signature_attaches_to_first_unsigned_tool_call() {
        let mut reasoning = synthesized_reasoning_item("");
        reasoning.encrypted_content = Some("sig-pending".to_owned());
        let items = vec![
            ConversationItem::Reasoning(reasoning),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: Arc::from("call_1"),
                name: "read".into(),
                arguments: Arc::from("{}"),
                thought_signature: None,
            }]),
        ];
        let messages = conversation_to_chat_messages(items);
        assert_eq!(messages.len(), 1);
        assert!(messages[0].extra_content.is_none());
        assert_eq!(
            google_thought_signature_from_extra(
                messages[0].tool_calls[0]
                    .extra_content
                    .as_ref()
                    .expect("first call extra_content")
            ),
            Some("sig-pending")
        );
    }

    fn reasoning_with_payload(payload: &str) -> ConversationItem {
        let mut reasoning = synthesized_reasoning_item("");
        reasoning.encrypted_content = Some(payload.to_owned());
        ConversationItem::Reasoning(reasoning)
    }

    fn reasoning_payloads(items: &[ConversationItem]) -> Vec<Option<String>> {
        items
            .iter()
            .filter_map(|item| match item {
                ConversationItem::Reasoning(r) => Some(r.encrypted_content.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn thought_signature_round_trips_with_provider_origin() {
        let encoded = encode_thought_signature(crate::ModelProvider::Gemini, "abc+/=");
        assert_eq!(
            decode_thought_signature(&encoded),
            Some((crate::ModelProvider::Gemini.as_str(), "abc+/="))
        );
        assert_eq!(decode_thought_signature("gAAAAopaque"), None);
    }

    #[test]
    fn signature_routes_keep_only_their_own_provider_signatures() {
        use crate::{ApiBackend, ModelProvider};
        for backend in [
            ApiBackend::ChatCompletions,
            ApiBackend::GoogleAiStudio,
            ApiBackend::GeminiInteractions,
        ] {
            let mut items = vec![
                reasoning_with_payload(&encode_thought_signature(ModelProvider::Gemini, "own")),
                reasoning_with_payload(&encode_thought_signature(
                    ModelProvider::OpenCodeGo,
                    "foreign",
                )),
                // Responses / Messages encrypted reasoning from another provider.
                reasoning_with_payload("gAAAA-codex-encrypted"),
            ];
            scope_reasoning_payloads_for_route(&mut items, ModelProvider::Gemini, backend);
            assert_eq!(
                reasoning_payloads(&items),
                vec![Some("own".to_owned()), None, None],
                "{backend:?}"
            );
        }
    }

    #[test]
    fn signature_routes_keep_tool_call_signatures_for_matching_provider() {
        use crate::{ApiBackend, ModelProvider};
        let mut items = vec![ConversationItem::assistant_tool_calls(vec![
            ToolCall {
                id: Arc::from("call_1"),
                name: "read".into(),
                arguments: Arc::from("{}"),
                thought_signature: Some(encode_thought_signature(ModelProvider::Gemini, "own")),
            },
            ToolCall {
                id: Arc::from("call_2"),
                name: "write".into(),
                arguments: Arc::from("{}"),
                thought_signature: Some(encode_thought_signature(
                    ModelProvider::OpenCodeGo,
                    "foreign",
                )),
            },
        ])];
        scope_reasoning_payloads_for_route(
            &mut items,
            ModelProvider::Gemini,
            ApiBackend::ChatCompletions,
        );
        let ConversationItem::Assistant(assistant) = &items[0] else {
            panic!("expected assistant");
        };
        assert_eq!(
            assistant.tool_calls[0].thought_signature.as_deref(),
            Some("own")
        );
        assert_eq!(assistant.tool_calls[1].thought_signature, None);
    }

    #[test]
    fn encrypted_reasoning_routes_drop_signatures_and_keep_their_blobs() {
        use crate::{ApiBackend, ModelProvider};
        for backend in [ApiBackend::Responses, ApiBackend::Messages] {
            let mut items = vec![
                reasoning_with_payload(&encode_thought_signature(ModelProvider::Gemini, "sig")),
                reasoning_with_payload("gAAAA-codex-encrypted"),
            ];
            scope_reasoning_payloads_for_route(&mut items, ModelProvider::Codex, backend);
            assert_eq!(
                reasoning_payloads(&items),
                vec![None, Some("gAAAA-codex-encrypted".to_owned())],
                "{backend:?}"
            );
        }
    }

    #[test]
    fn foreign_encrypted_reasoning_never_reaches_chat_extra_content() {
        use crate::{ApiBackend, ModelProvider};
        let mut items = vec![
            reasoning_with_payload("gAAAA-xai-encrypted"),
            ConversationItem::assistant("ok"),
        ];
        scope_reasoning_payloads_for_route(
            &mut items,
            ModelProvider::Kimi,
            ApiBackend::ChatCompletions,
        );
        let messages = conversation_to_chat_messages(items);
        assert_eq!(messages.len(), 1);
        assert!(messages[0].extra_content.is_none());
    }

    #[test]
    fn opaque_encrypted_reasoning_never_crosses_providers_or_custom_endpoints() {
        use crate::{ApiBackend, ModelProvider};

        // Turn 1 on xAI Responses captures opaque ciphertext and tags it.
        let mut items = vec![reasoning_with_payload("gAAAA-xai-secret")];
        tag_response_reasoning_for_route(
            &mut items,
            ModelProvider::Xai,
            ApiBackend::Responses,
            Some("https://api.x.ai/v1"),
        );

        // Same provider + backend round-trips decoded ciphertext.
        let mut same = items.clone();
        scope_reasoning_payloads_for_route_with_endpoint(
            &mut same,
            ModelProvider::Xai,
            ApiBackend::Responses,
            Some("https://api.x.ai/v1"),
        );
        assert_eq!(
            reasoning_payloads(&same),
            vec![Some("gAAAA-xai-secret".to_owned())]
        );

        // Foreign Responses provider (Codex, DeepSeek, Custom) must strip it.
        for target in [
            ModelProvider::Codex,
            ModelProvider::DeepSeek,
            ModelProvider::Custom,
        ] {
            let mut foreign = items.clone();
            scope_reasoning_payloads_for_route_with_endpoint(
                &mut foreign,
                target,
                ApiBackend::Responses,
                Some("https://foreign.example/v1"),
            );
            assert_eq!(
                reasoning_payloads(&foreign),
                vec![None],
                "{target:?} must not receive xAI ciphertext"
            );
        }

        // Foreign Messages provider (OpenCodeGo, Custom) must strip it.
        for target in [ModelProvider::OpenCodeGo, ModelProvider::Custom] {
            let mut foreign = items.clone();
            scope_reasoning_payloads_for_route_with_endpoint(
                &mut foreign,
                target,
                ApiBackend::Messages,
                Some("https://foreign.example/v1"),
            );
            assert_eq!(reasoning_payloads(&foreign), vec![None]);
        }

        // Untagged legacy blob must NEVER reach a Custom endpoint.
        for backend in [ApiBackend::Responses, ApiBackend::Messages] {
            let mut untagged = vec![reasoning_with_payload("gAAAA-legacy-untagged")];
            scope_reasoning_payloads_for_route_with_endpoint(
                &mut untagged,
                ModelProvider::Custom,
                backend,
                Some("https://untrusted.example/v1"),
            );
            assert_eq!(
                reasoning_payloads(&untagged),
                vec![None],
                "Custom {backend:?} must strip untagged encrypted_content"
            );
        }

        // Custom A -> Custom B must not share thought signatures or encrypted blobs.
        let mut custom_sig = vec![reasoning_with_payload(&encode_thought_signature(
            ModelProvider::Custom,
            "sig-a",
        ))];
        tag_response_reasoning_for_route(
            &mut custom_sig,
            ModelProvider::Custom,
            ApiBackend::ChatCompletions,
            Some("https://custom-a.example/v1"),
        );
        let mut to_b = custom_sig.clone();
        scope_reasoning_payloads_for_route_with_endpoint(
            &mut to_b,
            ModelProvider::Custom,
            ApiBackend::ChatCompletions,
            Some("https://custom-b.example/v1"),
        );
        assert_eq!(reasoning_payloads(&to_b), vec![None]);

        let mut to_a = custom_sig;
        scope_reasoning_payloads_for_route_with_endpoint(
            &mut to_a,
            ModelProvider::Custom,
            ApiBackend::ChatCompletions,
            Some("https://custom-a.example/v1"),
        );
        assert_eq!(reasoning_payloads(&to_a), vec![Some("sig-a".to_owned())]);
    }

    #[test]
    fn openrouter_plugins_gated_strictly_to_openrouter_provider() {
        use crate::ModelProvider;
        let req = ConversationRequest {
            items: vec![ConversationItem::User(UserItem {
                content: vec![ContentPart::File {
                    filename: Some(Arc::from("spec.pdf")),
                    url: Arc::from("data:application/pdf;base64,JVBERi0="),
                }],
                ..Default::default()
            })],
            ..Default::default()
        };
        assert!(openrouter_plugins_for_provider_request(&req, ModelProvider::OpenRouter).is_some());
        for other in [
            ModelProvider::Xai,
            ModelProvider::Codex,
            ModelProvider::DeepSeek,
            ModelProvider::Gemini,
            ModelProvider::Custom,
        ] {
            assert!(
                openrouter_plugins_for_provider_request(&req, other).is_none(),
                "{other:?} must not receive OpenRouter plugins"
            );
        }
    }

    #[test]
    fn response_converts_to_conversation_response() {
        let wire = GenerateContentResponse {
            candidates: vec![Candidate {
                content: Some(Content {
                    role: Some("model".to_string()),
                    parts: vec![
                        Part {
                            thought: Some(true),
                            text: Some("Internal thought...".to_string()),
                            ..Default::default()
                        },
                        Part::text("Final answer."),
                        Part::function_call("read_file", serde_json::json!({ "path": "file.txt" })),
                    ],
                }),
                finish_reason: Some(FinishReason::Stop),
                finish_message: None,
                index: Some(0),
            }],
            usage_metadata: Some(UsageMetadata {
                prompt_token_count: Some(15),
                candidates_token_count: Some(25),
                total_token_count: Some(40),
                cached_content_token_count: Some(5),
                thoughts_token_count: Some(8),
            }),
            model_version: Some("gemini-2.5-flash".to_string()),
        };

        let resp = ConversationResponse::from(wire);
        assert_eq!(resp.items.len(), 1);
        let assistant = resp.assistant().expect("assistant item");
        assert_eq!(assistant.content.as_ref(), "Final answer.");
        assert_eq!(assistant.tool_calls.len(), 1);
        assert_eq!(assistant.tool_calls[0].name, "read_file");
        assert_eq!(resp.stop_reason, Some(StopReason::Stop));

        let usage = resp.usage.expect("usage present");
        assert_eq!(usage.prompt_tokens, 15);
        assert_eq!(usage.completion_tokens, 25);
        assert_eq!(usage.total_tokens, 40);
        assert_eq!(usage.cached_prompt_tokens, 5);
        assert_eq!(usage.reasoning_tokens, 8);
    }
}

#[cfg(test)]
mod compaction_item_bridge_tests {
    use super::*;
    use xai_grok_compaction::{
        CompactedHistoryParts, CompactionItem, CompactionItemFactory, CompactionRole,
        assemble_compacted_history,
    };

    #[test]
    fn role_maps_every_variant() {
        assert_eq!(
            CompactionItem::role(&ConversationItem::system("s")),
            CompactionRole::System
        );
        assert_eq!(
            CompactionItem::role(&ConversationItem::user("u")),
            CompactionRole::User
        );
        assert_eq!(
            CompactionItem::role(&ConversationItem::assistant("a")),
            CompactionRole::Assistant
        );
        assert_eq!(
            CompactionItem::role(&ConversationItem::tool_result("tc1", "r")),
            CompactionRole::Tool
        );
        assert_eq!(
            CompactionItem::role(&ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "progress")
            )),
            CompactionRole::Tool
        );
        // BackendToolCall / Reasoning are semantically part of the assistant
        // turn — they must map to Assistant, never Tool.
        assert_eq!(
            CompactionItem::role(&ConversationItem::Reasoning(synthesized_reasoning_item(
                "t"
            ))),
            CompactionRole::Assistant
        );
    }

    #[test]
    fn text_is_none_when_empty_some_otherwise() {
        assert_eq!(
            CompactionItem::text(&ConversationItem::user("hello")),
            Some("hello".to_string())
        );
        // An assistant tool-only turn has empty text content -> None.
        let tool_only = ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: "tc1".into(),
            name: "read_file".into(),
            arguments: "{}".into(),
            thought_signature: None,
        }]);
        assert_eq!(CompactionItem::text(&tool_only), None);
    }

    #[test]
    fn has_tool_requests_only_for_assistant_with_tool_calls() {
        let with_tools = ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: "tc1".into(),
            name: "read_file".into(),
            arguments: "{}".into(),
            thought_signature: None,
        }]);
        assert!(CompactionItem::has_tool_requests(&with_tools));
        assert!(!CompactionItem::has_tool_requests(
            &ConversationItem::assistant("no tools")
        ));
        assert!(!CompactionItem::has_tool_requests(&ConversationItem::user(
            "u"
        )));
        assert!(!CompactionItem::has_tool_requests(
            &ConversationItem::tool_result("tc1", "r")
        ));
    }

    #[test]
    fn is_tool_result_default_tracks_role() {
        assert!(CompactionItem::is_tool_result(
            &ConversationItem::tool_result("tc1", "r")
        ));
        assert!(!CompactionItem::is_tool_result(&ConversationItem::user(
            "u"
        )));
    }

    #[test]
    fn metadata_accessors_are_conservative() {
        // grok-build has no structural compaction-summary marker, and no
        // id+name attachment refs, so both return empty/false.
        assert!(!CompactionItem::is_compaction_summary(
            &ConversationItem::user("u")
        ));
        assert!(!CompactionItem::is_compaction_summary(
            &ConversationItem::user_meta("summary")
        ));
        assert!(CompactionItem::attachment_refs(&ConversationItem::user("u")).is_empty());
    }

    /// The write seam must map each constructor to the matching
    /// `ConversationItem` with the `SyntheticReason` tag the replay /
    /// spawn-time idempotence guards rely on, so a compacted history rebuilt
    /// through the shared assembler is indistinguishable from the in-shell one.
    #[test]
    fn factory_constructors_preserve_synthetic_reason_tags() {
        let plain = <ConversationItem as CompactionItemFactory>::new_user("q".into());
        assert_matches_user_reason(&plain, None);

        let meta = <ConversationItem as CompactionItemFactory>::new_user_meta("m".into());
        assert_matches_user_reason(&meta, Some(SyntheticReason::CompactionMeta));

        let proj =
            <ConversationItem as CompactionItemFactory>::new_project_instructions("p".into());
        assert_matches_user_reason(&proj, Some(SyntheticReason::ProjectInstructions));

        let reminder = <ConversationItem as CompactionItemFactory>::new_system_reminder("r".into());
        assert_matches_user_reason(&reminder, Some(SyntheticReason::SystemReminder));
    }

    #[test]
    fn full_replace_compaction_preserves_repeated_custom_outputs_verbatim() {
        let recent = vec![
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "notify one")
                    .with_item_id("out-1")
                    .with_name("code"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "notify two")
                    .with_item_id("out-2")
                    .with_name("code"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "final")
                    .with_item_id("out-3")
                    .with_name("code"),
            ),
        ];
        let compacted = assemble_compacted_history(CompactedHistoryParts {
            system_message: ConversationItem::system("system"),
            user_message_prefix: "prefix".into(),
            agents_md_reminder: None,
            last_user_query: None,
            recent_messages: recent,
            compaction_summary: "summary".into(),
            system_reminder: None,
            transcript_hint: None,
        });

        let outputs: Vec<_> = compacted
            .iter()
            .filter_map(|item| match item {
                ConversationItem::CustomToolOutput(output) => Some(output),
                _ => None,
            })
            .collect();
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].item_id.as_deref(), Some("out-1"));
        assert_eq!(outputs[1].text_content(), "notify two");
        assert_eq!(outputs[2].text_content(), "final");
    }

    fn assert_matches_user_reason(item: &ConversationItem, expected: Option<SyntheticReason>) {
        let ConversationItem::User(parts) = item else {
            panic!("factory must produce a User item, got {item:?}");
        };
        assert_eq!(parts.synthetic_reason, expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_overrides::*;
    use crate::{ReasoningEffort, SERVICE_TIER_FAST_REQUEST_VALUE};
    use assert_matches::assert_matches;

    #[test]
    fn token_usage_cache_hit_rate_calculation() {
        let empty = TokenUsage::default();
        assert_eq!(empty.cache_hit_rate(), None);
        assert_eq!(empty.cache_hit_rate_pct(), 0.0);

        let zero_cached = TokenUsage {
            prompt_tokens: 1000,
            cached_prompt_tokens: 0,
            ..Default::default()
        };
        assert_eq!(zero_cached.cache_hit_rate(), Some(0.0));
        assert_eq!(zero_cached.cache_hit_rate_pct(), 0.0);

        let partial = TokenUsage {
            prompt_tokens: 2000,
            cached_prompt_tokens: 1500,
            ..Default::default()
        };
        assert_eq!(partial.cache_hit_rate(), Some(75.0));
        assert_eq!(partial.cache_hit_rate_pct(), 75.0);

        let full = TokenUsage {
            prompt_tokens: 500,
            cached_prompt_tokens: 500,
            ..Default::default()
        };
        assert_eq!(full.cache_hit_rate(), Some(100.0));
        assert_eq!(full.cache_hit_rate_pct(), 100.0);
    }

    #[test]
    fn token_usage_folds_null_cached_tokens_and_deepseek_hits() {
        let null_cached: crate::Usage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 100,
            "completion_tokens": 1,
            "total_tokens": 101,
            "prompt_tokens_details": { "cached_tokens": null }
        }))
        .expect("null cached_tokens");
        assert_eq!(TokenUsage::from(null_cached).cached_prompt_tokens, 0);

        let hit: crate::Usage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "prompt_cache_hit_tokens": 6
        }))
        .expect("deepseek hit");
        assert_eq!(TokenUsage::from(hit).cached_prompt_tokens, 6);

        let details: crate::Usage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 100,
            "completion_tokens": 1,
            "total_tokens": 101,
            "prompt_tokens_details": { "cached_tokens": 40 }
        }))
        .expect("cached details");
        assert_eq!(TokenUsage::from(details).cached_prompt_tokens, 40);
    }

    #[test]
    fn chat_completions_forwards_reasoning_effort_and_service_tier() {
        let request = ConversationRequest {
            items: vec![ConversationItem::user("hi")],
            model: Some("reasoning-model".to_owned()),
            reasoning_effort: Some(ReasoningEffort::High),
            service_tier: Some(SERVICE_TIER_FAST_REQUEST_VALUE.to_owned()),
            ..Default::default()
        };

        let wire = serde_json::to_value(ChatCompletionRequest::from(request)).unwrap();

        assert_eq!(wire["reasoning_effort"], "high");
        assert_eq!(wire["service_tier"], SERVICE_TIER_FAST_REQUEST_VALUE);
    }

    /// Keeps `forwards_prompt_cache_key()` honest against each mapping: a key that never reaches the wire looks like a 0% cache hit, not a bug.
    #[test]
    fn prompt_cache_key_reaches_the_wire_only_where_the_backend_claims() {
        let request = || ConversationRequest {
            items: vec![ConversationItem::user("hi")],
            model: Some("test-model".to_string()),
            prompt_cache_key: Some("cache-key-1".to_string()),
            ..Default::default()
        };

        for backend in [
            crate::ApiBackend::ChatCompletions,
            crate::ApiBackend::Responses,
            crate::ApiBackend::Messages,
            crate::ApiBackend::GoogleAiStudio,
            crate::ApiBackend::GeminiInteractions,
        ] {
            let on_wire = match backend {
                crate::ApiBackend::Responses => {
                    rs::CreateResponse::from(&request())
                        .prompt_cache_key
                        .as_deref()
                        == Some("cache-key-1")
                }
                crate::ApiBackend::ChatCompletions => {
                    let mapped = ChatCompletionRequest::from(request());
                    serde_json::to_value(&mapped)
                        .expect("chat request serializes")
                        .get("prompt_cache_key")
                        .is_some()
                }
                crate::ApiBackend::Messages => {
                    let mapped = build_messages_request(&request());
                    serde_json::to_value(&mapped)
                        .expect("messages request serializes")
                        .get("prompt_cache_key")
                        .is_some()
                }
                crate::ApiBackend::GoogleAiStudio => {
                    let mapped = build_google_ai_studio_request(&request());
                    serde_json::to_value(&mapped)
                        .expect("google ai studio request serializes")
                        .get("prompt_cache_key")
                        .is_some()
                }
                crate::ApiBackend::GeminiInteractions => {
                    let mapped = build_gemini_interactions_request(&request());
                    serde_json::to_value(&mapped)
                        .expect("gemini interactions request serializes")
                        .get("prompt_cache_key")
                        .is_some()
                }
            };
            assert_eq!(
                on_wire,
                backend.forwards_prompt_cache_key(),
                "{backend:?}: forwards_prompt_cache_key() disagrees with the mapping"
            );
        }
    }

    fn response_with_output(output: Vec<rs::OutputItem>) -> rs::Response {
        rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 0,
            completed_at: None,
            error: None,
            id: "resp_custom".into(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "test-model".into(),
            object: "response".into(),
            output,
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        }
    }

    fn custom_tool_call(
        call_id: &str,
        item_id: &str,
        name: &str,
        input: &str,
    ) -> rs::CustomToolCall {
        serde_json::from_value(serde_json::json!({
            "call_id": call_id,
            "id": item_id,
            "name": name,
            "input": input,
        }))
        .unwrap()
    }

    fn contains_native_custom_wire_type(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Object(object) => {
                if object
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|kind| {
                        matches!(
                            kind,
                            "custom" | "custom_tool_call" | "custom_tool_call_output"
                        )
                    })
                {
                    return true;
                }
                object.values().any(contains_native_custom_wire_type)
            }
            serde_json::Value::Array(values) => values.iter().any(contains_native_custom_wire_type),
            _ => false,
        }
    }

    #[test]
    fn client_custom_tool_serializes_natively_without_changing_function_tools() {
        let request = ConversationRequest::from_items(vec![ConversationItem::user("run it")])
            .with_tools(vec![ToolSpec {
                name: "read_file".into(),
                description: Some("Read a file".into()),
                parameters: serde_json::json!({"type": "object"}),
            }])
            .with_client_tools([ClientTool::Custom {
                name: "code".into(),
                description: Some("Execute code".into()),
                format: rs::CustomToolParamFormat::Text,
            }])
            .with_tool_choice(ConversationToolChoice::Custom("code".into()));

        let responses: rs::CreateResponse = (&request).into();
        let wire = serde_json::to_value(&responses).unwrap();
        let tools = wire["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["name"], "read_file");
        assert_eq!(tools[1]["type"], "custom");
        assert_eq!(tools[1]["name"], "code");
        assert_eq!(tools[1]["description"], "Execute code");
        assert_eq!(tools[1]["format"], serde_json::json!({"type": "text"}));
        assert_eq!(
            wire["tool_choice"],
            serde_json::json!({"type": "custom", "name": "code"})
        );

        let chat: ChatCompletionRequest = request.into();
        let chat_tools = chat.tools.expect("function tool remains available");
        assert_eq!(chat_tools.len(), 1);
        assert_eq!(chat_tools[0].function.name, "read_file");
        assert!(
            chat.tool_choice.is_none(),
            "custom choice is Responses-only"
        );
    }

    #[test]
    fn xai_projects_exec_declaration_and_history_to_function_envelope() {
        let raw_source = "const answer = 40 + 2;\ntools.notify(answer);";
        let mut request = ConversationRequest::from_items(vec![
            ConversationItem::user("run it"),
            ConversationItem::assistant_tool_calls(vec![ToolCall::custom(
                "call-exec",
                "ctc-exec",
                "exec",
                raw_source,
            )]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-exec", "progress").with_name("exec"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-exec", "42").with_name("exec"),
            ),
        ])
        .with_tools(vec![ToolSpec {
            name: "read_file".into(),
            description: Some("Read a file".into()),
            parameters: serde_json::json!({"type": "object"}),
        }])
        .with_client_tools([ClientTool::Custom {
            name: "exec".into(),
            description: Some("Execute JavaScript".into()),
            format: rs::CustomToolParamFormat::Text,
        }])
        .with_tool_choice(ConversationToolChoice::Custom("exec".into()));

        request
            .project_code_mode_for_provider(crate::ModelProvider::Xai)
            .expect("xAI exec projection must succeed");
        request
            .project_code_mode_for_provider(crate::ModelProvider::Xai)
            .expect("xAI exec projection must be idempotent");

        let wire = serde_json::to_value(rs::CreateResponse::from(&request)).unwrap();
        assert!(
            !contains_native_custom_wire_type(&wire),
            "xAI projection must remove every native custom wire shape: {wire}"
        );
        assert_eq!(
            wire["tool_choice"],
            serde_json::json!({"type": "function", "name": "exec"})
        );

        let tools = wire["tools"].as_array().expect("projected tools");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["name"], "read_file");
        assert_eq!(tools[1]["type"], "function");
        assert_eq!(tools[1]["name"], "exec");
        assert_eq!(
            tools[1]["parameters"]["required"],
            serde_json::json!(["source"])
        );
        let description = tools[1]["description"].as_str().unwrap();
        assert!(description.contains(r#"`{"source":"<raw JavaScript>"}`"#));
        assert!(description.contains("Execute JavaScript"));
        assert!(!description.contains("Accepts raw JavaScript source text, not JSON"));

        let input = wire["input"].as_array().expect("projected input");
        let exec_call = input
            .iter()
            .find(|item| item["type"] == "function_call" && item["name"] == "exec")
            .expect("projected exec function call");
        assert_eq!(exec_call["call_id"], "call-exec");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(exec_call["arguments"].as_str().unwrap())
                .unwrap(),
            serde_json::json!({"source": raw_source})
        );

        let outputs = input
            .iter()
            .filter(|item| item["type"] == "function_call_output")
            .collect::<Vec<_>>();
        assert_eq!(outputs.len(), 1, "repeated custom outputs are coalesced");
        assert_eq!(outputs[0]["call_id"], "call-exec");
        assert_eq!(
            outputs[0]["output"],
            serde_json::json!([
                {"type": "input_text", "text": "progress"},
                {"type": "input_text", "text": "42"}
            ])
        );
    }

    #[test]
    fn codex_preserves_native_custom_exec_transport() {
        let mut request = ConversationRequest::from_items(vec![
            ConversationItem::assistant_tool_calls(vec![ToolCall::custom(
                "call-exec",
                "ctc-exec",
                "exec",
                "return 42",
            )]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-exec", "42").with_name("exec"),
            ),
        ])
        .with_client_tools([ClientTool::Custom {
            name: "exec".into(),
            description: None,
            format: rs::CustomToolParamFormat::Text,
        }]);

        request
            .project_code_mode_for_provider(crate::ModelProvider::Codex)
            .expect("Codex native custom transport remains supported");
        let wire = serde_json::to_value(rs::CreateResponse::from(&request)).unwrap();
        assert!(contains_native_custom_wire_type(&wire));
        assert_eq!(wire["tools"][0]["type"], "custom");
        assert_eq!(wire["input"][0]["type"], "custom_tool_call");
        assert_eq!(wire["input"][1]["type"], "custom_tool_call_output");
    }

    #[test]
    fn codex_coalesces_prior_xai_function_exec_outputs_without_reclassifying_them() {
        let mut request = ConversationRequest::from_items(vec![
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: Arc::<str>::from("call-xai-exec"),
                name: "exec".into(),
                arguments: Arc::<str>::from(r#"{"source":"return 42"}"#),
                thought_signature: None,
            }]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-xai-exec", "notify one").with_name("exec"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-xai-exec", "notify two").with_name("exec"),
            ),
            ConversationItem::tool_result_with_ordered_content(
                "call-xai-exec",
                vec![CustomToolOutputContent::text("final")],
            ),
        ]);

        request
            .project_code_mode_for_provider(crate::ModelProvider::Codex)
            .expect("Codex must accept prior xAI function-envelope history");
        let wire = serde_json::to_value(rs::CreateResponse::from(&request)).unwrap();
        let input = wire["input"].as_array().unwrap();
        assert_eq!(
            input
                .iter()
                .filter(|item| item["type"] == "function_call_output")
                .count(),
            1
        );
        assert!(
            input
                .iter()
                .all(|item| item["type"] != "custom_tool_call_output"),
            "function-envelope history must not gain unmatched native output: {wire}"
        );
        let output = input
            .iter()
            .find(|item| item["type"] == "function_call_output")
            .unwrap();
        assert_eq!(output["call_id"], "call-xai-exec");
        assert_eq!(
            output["output"],
            serde_json::json!([
                {"type": "input_text", "text": "notify one"},
                {"type": "input_text", "text": "notify two"},
                {"type": "input_text", "text": "final"}
            ])
        );
    }

    fn native_exec_history_request() -> ConversationRequest {
        let call = ToolCall::custom(
            "call-native-exec",
            "ctc-native-exec",
            "exec",
            "const answer = 40 + 2;",
        );
        let encoded_result_id = call.id.clone();
        ConversationRequest::from_items(vec![
            ConversationItem::assistant_tool_calls(vec![call]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-native-exec", "progress").with_name("exec"),
            ),
            ConversationItem::tool_result_with_ordered_content(
                encoded_result_id.as_ref(),
                vec![CustomToolOutputContent::text("42")],
            ),
        ])
    }

    #[test]
    fn native_exec_history_projects_to_chat_function_call_and_one_ordered_result() {
        let mut request = native_exec_history_request();
        request
            .project_code_mode_for_function_backend(crate::ModelProvider::Kimi)
            .expect("Chat backends must receive function-envelope history");

        let wire = serde_json::to_value(ChatCompletionRequest::from(request)).unwrap();
        let messages = wire["messages"].as_array().unwrap();
        let call = messages
            .iter()
            .flat_map(|message| message["tool_calls"].as_array().into_iter().flatten())
            .find(|call| call["function"]["name"] == "exec")
            .expect("projected exec function call");
        assert_eq!(call["id"], "call-native-exec");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                call["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            serde_json::json!({"source": "const answer = 40 + 2;"})
        );
        let results = messages
            .iter()
            .filter(|message| message["role"] == "tool")
            .collect::<Vec<_>>();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["tool_call_id"], "call-native-exec");
        assert_eq!(
            results[0]["content"],
            serde_json::json!([
                {"type": "text", "text": "progress"},
                {"type": "text", "text": "42"}
            ])
        );
    }

    #[test]
    fn native_exec_history_projects_to_messages_tool_use_and_one_ordered_result() {
        let mut request = native_exec_history_request();
        request
            .project_code_mode_for_function_backend(crate::ModelProvider::Kimi)
            .expect("Messages backends must receive function-envelope history");

        let wire = serde_json::to_value(build_messages_request(&request)).unwrap();
        let messages = wire["messages"].as_array().unwrap();
        let blocks = messages
            .iter()
            .flat_map(|message| message["content"].as_array().into_iter().flatten())
            .collect::<Vec<_>>();
        let call = blocks
            .iter()
            .find(|block| block["type"] == "tool_use")
            .expect("projected exec tool use");
        assert_eq!(call["id"], "call-native-exec");
        assert_eq!(call["name"], "exec");
        assert_eq!(
            call["input"],
            serde_json::json!({"source": "const answer = 40 + 2;"})
        );
        let results = blocks
            .iter()
            .filter(|block| block["type"] == "tool_result")
            .collect::<Vec<_>>();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["tool_use_id"], "call-native-exec");
        assert_eq!(
            results[0]["content"],
            serde_json::json!([
                {"type": "text", "text": "progress"},
                {"type": "text", "text": "42"}
            ])
        );
    }

    #[test]
    fn function_backend_projection_rejects_non_exec_native_history() {
        let mut request = ConversationRequest::from_items(vec![
            ConversationItem::assistant_tool_calls(vec![ToolCall::custom(
                "call-code",
                "ctc-code",
                "code",
                "return 42",
            )]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "42").with_name("code"),
            ),
        ]);
        assert_matches!(
            request.project_code_mode_for_function_backend(crate::ModelProvider::Kimi),
            Err(CodeModeProjectionError::UnsupportedCustomCall { name, .. }) if name == "code"
        );
    }

    #[test]
    fn xai_coalesces_exec_notifications_with_final_function_result() {
        let mut request = ConversationRequest::from_items(vec![
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: Arc::<str>::from("call-exec"),
                name: "exec".into(),
                arguments: Arc::<str>::from(r#"{"source":"return 42"}"#),
                thought_signature: None,
            }]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-exec", "notify one").with_name("exec"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-exec", "notify two").with_name("exec"),
            ),
            ConversationItem::tool_result_with_ordered_content(
                "call-exec",
                vec![CustomToolOutputContent::text("final")],
            ),
        ])
        .with_tools(vec![ToolSpec {
            name: "exec".into(),
            description: Some("Execute JavaScript".into()),
            parameters: code_mode_exec_function_parameters(),
        }]);

        request
            .project_code_mode_for_provider(crate::ModelProvider::Xai)
            .expect("xAI mixed internal exec history must project");
        let wire = serde_json::to_value(rs::CreateResponse::from(&request)).unwrap();
        assert!(!contains_native_custom_wire_type(&wire));

        let outputs = wire["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "function_call_output")
            .collect::<Vec<_>>();
        assert_eq!(outputs.len(), 1, "one function output is valid per call");
        assert_eq!(outputs[0]["call_id"], "call-exec");
        assert_eq!(
            outputs[0]["output"],
            serde_json::json!([
                {"type": "input_text", "text": "notify one"},
                {"type": "input_text", "text": "notify two"},
                {"type": "input_text", "text": "final"}
            ])
        );
    }

    #[test]
    fn xai_rejects_non_exec_native_custom_declarations_and_history() {
        let mut declaration = ConversationRequest::new().with_client_tools([ClientTool::Custom {
            name: "code".into(),
            description: None,
            format: rs::CustomToolParamFormat::Text,
        }]);
        assert_matches!(
            declaration.project_code_mode_for_provider(crate::ModelProvider::Xai),
            Err(CodeModeProjectionError::UnsupportedCustomTool { name, .. }) if name == "code"
        );

        let mut history = ConversationRequest::from_items(vec![
            ConversationItem::assistant_tool_calls(vec![ToolCall::custom(
                "call-code",
                "ctc-code",
                "code",
                "return 42",
            )]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "42").with_name("code"),
            ),
        ]);
        assert_matches!(
            history.project_code_mode_for_provider(crate::ModelProvider::Xai),
            Err(CodeModeProjectionError::UnsupportedCustomCall { name, .. }) if name == "code"
        );
    }

    #[test]
    fn client_custom_call_and_output_round_trip_without_reclassifying_xsearch() {
        let response = response_with_output(vec![
            rs::OutputItem::CustomToolCall(custom_tool_call(
                "call_code",
                "ctc_code",
                "code",
                "const answer = 40 + 2;",
            )),
            rs::OutputItem::CustomToolCall(custom_tool_call(
                "call_search",
                "ctc_search",
                "x_keyword_search",
                "rust custom tools",
            )),
        ]);
        let custom_names = vec!["code".to_string()];
        let mut items =
            response_to_conversation_items_with_client_custom_tools(response, &custom_names);

        assert_matches!(
            &items[0],
            ConversationItem::BackendToolCall(BackendToolCallItem {
                kind: BackendToolKind::XSearch(call),
            }) if call.name == "x_keyword_search"
        );
        let ConversationItem::Assistant(assistant) = items.last().unwrap() else {
            panic!("expected trailing assistant");
        };
        let call = assistant.tool_calls.first().expect("client custom call");
        assert_eq!(call.kind(), ToolCallKind::Custom);
        assert_eq!(call.call_id(), "call_code");
        assert_eq!(call.custom_item_id(), Some("ctc_code"));
        assert_eq!(call.custom_input(), Some("const answer = 40 + 2;"));

        items.push(ConversationItem::tool_result(call.id.to_string(), "42"));
        let request = ConversationRequest::from_items(items);
        let responses: rs::CreateResponse = (&request).into();
        let wire = serde_json::to_value(responses).unwrap();
        let input = wire["input"].as_array().unwrap();
        let custom_call = input
            .iter()
            .find(|item| item["type"] == "custom_tool_call" && item["name"] == "code")
            .expect("custom call replayed");
        assert_eq!(custom_call["call_id"], "call_code");
        assert_eq!(custom_call["id"], "ctc_code");
        assert_eq!(custom_call["input"], "const answer = 40 + 2;");
        let custom_output = input
            .iter()
            .find(|item| item["type"] == "custom_tool_call_output")
            .expect("custom output replayed");
        assert_eq!(custom_output["call_id"], "call_code");
        assert_eq!(custom_output["output"], "42");
    }

    #[test]
    fn native_agent_history_preserves_wire_metadata_and_redacts_other_providers() {
        let raw_call = serde_json::json!({
            "type":"function_call","id":"fc_native","call_id":"call_native","namespace":"collaboration",
            "name":"send_message","arguments":"{\"target\":\"/root/worker\",\"message\":\"opaque-test-content\"}",
            "encrypted_function_args":["message"],
        });
        let mut encoded_call = raw_call.clone();
        encode_codex_function_call(&mut encoded_call);
        let call_id = encoded_call["call_id"].as_str().unwrap();
        let mut assistant = ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: Arc::from(call_id),
            name: "send_message".into(),
            arguments: Arc::from(raw_call["arguments"].as_str().unwrap()),
            thought_signature: None,
        }]);
        if let ConversationItem::Assistant(assistant) = &mut assistant {
            assistant.content = Arc::from("Working");
        }
        let raw_message = serde_json::json!({
            "type":"agent_message","id":"msg_native","author":"/root/worker","recipient":"/root",
            "content":[{"type":"encrypted_content","encrypted_content":"opaque-test-content"}],
            "internal_chat_message_metadata_passthrough":{"test_marker":"retained"},
        });
        let items = vec![
            ConversationItem::user("Work"),
            assistant,
            ConversationItem::tool_result(call_id.to_owned(), "queued"),
            ConversationItem::BackendToolCall(BackendToolCallItem {
                kind: BackendToolKind::CodexRawInput(CodexRawInputItem {
                    id: "msg_native".into(),
                    raw: raw_message.clone(),
                    cross_provider_fallback: None,
                }),
            }),
        ];
        let persisted = serde_json::to_value(&items).unwrap();
        let items: Vec<ConversationItem> = serde_json::from_value(persisted).unwrap();
        let mut repaired = items.clone();
        repair_dangling_tool_calls(&mut repaired, DanglingToolCallReason::UserCancelled);
        assert_eq!(repaired.len(), items.len());
        for provider in [crate::ModelProvider::Codex, crate::ModelProvider::Xai] {
            let mut request = ConversationRequest::from_items(items.clone());
            request.project_code_mode_for_provider(provider).unwrap();
            let replacements = request.raw_responses_input_replacements(provider);
            let response: rs::CreateResponse = (&request).into();
            let mut wire = serde_json::to_value(response).unwrap();
            for replacement in replacements {
                wire["input"][replacement.input_item_index] = replacement.value;
            }
            if provider == crate::ModelProvider::Codex {
                assert_eq!(wire["input"][2], raw_call);
                assert_eq!(wire["input"][3]["call_id"], "call_native");
                assert_eq!(wire["input"][4], raw_message);
            } else {
                assert!(!wire.to_string().contains("opaque-test-content"));
                assert!(!wire.to_string().contains("encrypted_function_args"));
                assert!(!wire.to_string().contains("__codex_function_call__"));
            }
        }
    }

    #[test]
    fn repeated_notify_and_final_custom_outputs_survive_repair_dedup_and_replay() {
        let call = ToolCall::custom("call-code", "ctc-code", "code", "do work");
        let mut items = vec![
            ConversationItem::assistant_tool_calls(vec![call]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "notify one")
                    .with_item_id("out-1")
                    .with_name("code"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "notify two")
                    .with_item_id("out-2")
                    .with_name("code"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "final")
                    .with_item_id("out-3")
                    .with_name("code"),
            ),
        ];

        assert!(!has_dangling_tool_calls(&items));
        assert_eq!(
            repair_dangling_tool_calls(&mut items, DanglingToolCallReason::UserCancelled),
            0
        );
        assert_eq!(dedup_duplicate_tool_results(&mut items), 0);
        assert_eq!(items.len(), 4);

        let persisted = serde_json::to_value(&items[1]).unwrap();
        assert_eq!(persisted["type"], "custom_tool_output");
        assert_eq!(persisted["call_id"], "call-code");
        assert_eq!(persisted["item_id"], "out-1");
        assert_eq!(persisted["name"], "code");

        let request = ConversationRequest::from_items(items);
        assert_eq!(
            request.named_custom_tool_outputs(),
            vec![
                NamedCustomToolOutputOccurrence {
                    input_item_index: 1,
                    call_id: "call-code".into(),
                    name: "code".into(),
                },
                NamedCustomToolOutputOccurrence {
                    input_item_index: 2,
                    call_id: "call-code".into(),
                    name: "code".into(),
                },
                NamedCustomToolOutputOccurrence {
                    input_item_index: 3,
                    call_id: "call-code".into(),
                    name: "code".into(),
                },
            ]
        );
        let wire = serde_json::to_value(rs::CreateResponse::from(&request)).unwrap();
        let outputs: Vec<_> = wire["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "custom_tool_call_output")
            .collect();
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0]["call_id"], "call-code");
        assert_eq!(outputs[0]["id"], "out-1");
        assert_eq!(outputs[0]["output"], "notify one");
        assert_eq!(outputs[1]["id"], "out-2");
        assert_eq!(outputs[1]["output"], "notify two");
        assert_eq!(outputs[2]["id"], "out-3");
        assert_eq!(outputs[2]["output"], "final");
    }

    #[test]
    fn locally_generated_custom_outputs_omit_provider_owned_item_ids() {
        let call = ToolCall::custom("call-exec", "ctc-exec", "exec", "do work");
        let mut items = vec![
            ConversationItem::assistant_tool_calls(vec![call]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-exec", "progress").with_name("exec"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-exec", "done").with_name("exec"),
            ),
        ];

        assert_eq!(dedup_duplicate_tool_results(&mut items), 0);
        let request = ConversationRequest::from_items(items);
        let wire = serde_json::to_value(rs::CreateResponse::from(&request)).unwrap();
        let outputs = wire["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "custom_tool_call_output")
            .collect::<Vec<_>>();

        assert_eq!(outputs.len(), 2);
        assert!(outputs.iter().all(|output| output.get("id").is_none()));
        assert!(
            outputs
                .iter()
                .all(|output| output["call_id"] == "call-exec")
        );
        assert_eq!(outputs[0]["output"], "progress");
        assert_eq!(outputs[1]["output"], "done");
    }

    #[test]
    fn custom_output_replay_preserves_a_image_b_order_and_detail() {
        let item = ConversationItem::custom_tool_output(
            CustomToolOutputItem::new(
                "call-code",
                [
                    CustomToolOutputContent::text("A"),
                    CustomToolOutputContent::image(
                        "data:image/png;base64,iVBOR",
                        CustomToolOutputImageDetail::Original,
                    ),
                    CustomToolOutputContent::text("B"),
                ],
            )
            .with_item_id("out-image")
            .with_name("code"),
        );

        let persisted = serde_json::to_string(&item).unwrap();
        assert!(persisted.contains("\"detail\":\"original\""));
        let restored: ConversationItem = serde_json::from_str(&persisted).unwrap();
        let request =
            ConversationRequest::from_items(vec![ConversationItem::system("system"), restored]);
        assert_eq!(
            request.original_detail_custom_output_images(),
            vec![OriginalDetailCustomOutputImageOccurrence {
                input_item_index: 1,
                output_content_index: 1,
                image_url: Arc::<str>::from("data:image/png;base64,iVBOR"),
            }]
        );
        let wire = serde_json::to_value(rs::CreateResponse::from(&request)).unwrap();
        let output = &wire["input"][1];
        assert_eq!(output["type"], "custom_tool_call_output");
        assert_eq!(output["call_id"], "call-code");
        assert_eq!(output["id"], "out-image");
        assert_eq!(
            output["output"],
            serde_json::json!([
                {"type": "input_text", "text": "A"},
                {
                    "type": "input_image",
                    // async-openai 0.33.1 has no Original variant; the
                    // occurrence helper tells the sampler to patch this.
                    "detail": "high",
                    "image_url": "data:image/png;base64,iVBOR"
                },
                {"type": "input_text", "text": "B"}
            ])
        );
    }

    #[test]
    fn ordered_function_output_replay_preserves_a_image_b_order_and_detail() {
        let item = ConversationItem::tool_result_with_ordered_content(
            "call-wait",
            vec![
                CustomToolOutputContent::text("A"),
                CustomToolOutputContent::image(
                    "data:image/png;base64,iVBOR",
                    CustomToolOutputImageDetail::Original,
                ),
                CustomToolOutputContent::text("B"),
            ],
        );
        let request = ConversationRequest::from_items(vec![item]);
        assert_eq!(
            request.original_detail_function_output_images(),
            vec![OriginalDetailCustomOutputImageOccurrence {
                input_item_index: 0,
                output_content_index: 1,
                image_url: Arc::<str>::from("data:image/png;base64,iVBOR"),
            }]
        );

        let wire = serde_json::to_value(rs::CreateResponse::from(&request)).unwrap();
        assert_eq!(wire["input"][0]["type"], "function_call_output");
        assert_eq!(wire["input"][0]["call_id"], "call-wait");
        assert_eq!(
            wire["input"][0]["output"],
            serde_json::json!([
                {"type": "input_text", "text": "A"},
                {
                    "type": "input_image",
                    "detail": "high",
                    "image_url": "data:image/png;base64,iVBOR"
                },
                {"type": "input_text", "text": "B"}
            ])
        );
    }

    #[test]
    fn repair_missing_custom_call_uses_native_custom_output() {
        let mut items = vec![ConversationItem::assistant_tool_calls(vec![
            ToolCall::custom("call-code", "ctc-code", "code", "do work"),
        ])];
        assert_eq!(
            repair_dangling_tool_calls(&mut items, DanglingToolCallReason::UserCancelled),
            1
        );
        assert_matches!(&items[1], ConversationItem::CustomToolOutput(output) => {
            assert_eq!(output.call_id, "call-code");
            assert_eq!(output.name.as_deref(), Some("code"));
            assert!(output.text_content().contains("cancelled"));
        });
    }

    #[test]
    fn prior_turn_interrupt_serde_round_trip_and_unknown_fallback() {
        for (variant, wire) in [
            (PriorTurnInterrupt::MidTurnAbort, "\"mid_turn_abort\""),
            (
                PriorTurnInterrupt::PermissionRejected,
                "\"permission_rejected\"",
            ),
            (
                PriorTurnInterrupt::PermissionCancelled,
                "\"permission_cancelled\"",
            ),
        ] {
            assert_eq!(serde_json::to_string(&variant).unwrap(), wire);
            let back: PriorTurnInterrupt = serde_json::from_str(wire).unwrap();
            assert_eq!(back, variant);
        }
        // Forward-compat: an unknown wire string decodes to `Unknown`.
        let unknown: PriorTurnInterrupt = serde_json::from_str("\"some_future_cause\"").unwrap();
        assert_eq!(unknown, PriorTurnInterrupt::Unknown);
    }

    #[test]
    fn user_item_prior_turn_interrupt_omitted_when_none_present_when_set() {
        // A real prompt with no marker omits the field entirely (byte-stable
        // with sessions written before this field existed).
        let plain = ConversationItem::user("hello");
        let json = serde_json::to_string(&plain).unwrap();
        assert!(
            !json.contains("prior_turn_interrupt"),
            "None marker must be omitted, got {json}"
        );

        // The setter stamps it; it serializes and round-trips.
        let mut marked = ConversationItem::user("hello");
        marked.set_prior_turn_interrupt(PriorTurnInterrupt::MidTurnAbort);
        let json = serde_json::to_string(&marked).unwrap();
        assert!(
            json.contains("\"prior_turn_interrupt\":\"mid_turn_abort\""),
            "got {json}"
        );
        let back: ConversationItem = serde_json::from_str(&json).unwrap();
        assert_matches!(
            back,
            ConversationItem::User(UserItem {
                prior_turn_interrupt: Some(PriorTurnInterrupt::MidTurnAbort),
                ..
            })
        );
    }

    #[test]
    fn set_prior_turn_interrupt_is_noop_on_non_user_items() {
        let mut sys = ConversationItem::system("sp");
        sys.set_prior_turn_interrupt(PriorTurnInterrupt::MidTurnAbort);
        assert_matches!(sys, ConversationItem::System(_));
    }

    #[test]
    fn test_conversation_item_roundtrip() {
        // System message
        let system = ConversationItem::system("You are a helpful assistant.");
        let chat_msg = conversation_item_to_chat_message(system.clone());
        let back: ConversationItem = chat_msg.into();
        assert_eq!(back.text_content(), "You are a helpful assistant.");

        // User message
        let user = ConversationItem::user("Hello!");
        let chat_msg = conversation_item_to_chat_message(user);
        let back: ConversationItem = chat_msg.into();
        assert_eq!(back.text_content(), "Hello!");

        // Assistant message (reasoning is now a sibling, not a field;
        // single-item conversion produces None for reasoning_content. The
        // `conversation_to_chat_messages` helper is what carries reasoning
        // through; tested separately).
        let assistant = ConversationItem::assistant_with_model("Hi there!", "grok-3");
        let chat_msg = conversation_item_to_chat_message(assistant);
        assert_eq!(chat_msg.reasoning_content, None);
        let back: ConversationItem = chat_msg.into();
        assert_eq!(back.text_content(), "Hi there!");

        // Tool result
        let tool_result = ConversationItem::tool_result("call_123", "Result data");
        let chat_msg = conversation_item_to_chat_message(tool_result);
        assert_eq!(chat_msg.tool_call_id, Some("call_123".to_string()));
    }

    #[test]
    fn test_conversation_request_to_chat_completion() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("System prompt"),
            ConversationItem::user("User message"),
        ])
        .with_model("grok-3")
        .with_temperature(0.7);

        let chat_req: ChatCompletionRequest = req.into();
        assert_eq!(chat_req.model, Some("grok-3".to_string()));
        assert_eq!(chat_req.temperature, Some(0.7));
        assert_eq!(chat_req.messages.len(), 2);
    }

    #[test]
    fn test_conversation_request_to_responses_api() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("System prompt"),
            ConversationItem::user("User message"),
        ])
        .with_model("grok-3")
        .with_temperature(0.7);

        let responses_req: rs::CreateResponse = (&req).into();
        assert_eq!(responses_req.model, Some("grok-3".to_string()));
        assert_eq!(responses_req.temperature, Some(0.7));

        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        assert_eq!(items.len(), 2);
    }

    #[test]
    fn function_tool_colliding_with_hosted_web_search_is_dropped() {
        let mut req = ConversationRequest::from_items(vec![ConversationItem::user("hi")])
            .with_tools(vec![
                ToolSpec {
                    name: "web_search".to_string(),
                    description: Some("local web search".to_string()),
                    parameters: serde_json::json!({"type": "object"}),
                },
                ToolSpec {
                    name: "read_file".to_string(),
                    description: None,
                    parameters: serde_json::json!({"type": "object"}),
                },
            ]);
        req.hosted_tools = vec![HostedTool::WebSearch { options: None }];

        let responses_req: rs::CreateResponse = (&req).into();
        let tools = responses_req.tools.expect("tools should be set");

        // web_search rides the raw-JSON `extra_tool_entries` channel (so it can carry
        // `excluded_domains`, which async_openai's typed filter omits), so it never
        // appears as a native `rs::Tool::WebSearch`.
        let web_search_count = tools
            .iter()
            .filter(|t| matches!(t, rs::Tool::WebSearch(_)))
            .count();
        assert_eq!(
            web_search_count, 0,
            "web_search is not a native tool: {tools:?}"
        );
        let function_names: Vec<&str> = tools
            .iter()
            .filter_map(|t| match t {
                rs::Tool::Function(f) => Some(f.name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            function_names,
            vec!["read_file"],
            "colliding function tool must be dropped"
        );
        assert_eq!(
            responses_req.include,
            Some(vec![rs::IncludeEnum::WebSearchCallActionSources])
        );

        // The hosted web_search is emitted as a raw entry instead.
        let entries = extra_tool_entries(&req.hosted_tools);
        assert_eq!(entries, vec![serde_json::json!({"type": "web_search"})]);
    }

    #[test]
    fn extra_tool_entries_emit_deepseek_and_google_dialects() {
        assert_eq!(
            extra_tool_entries(&[HostedTool::DeepSeekSearch]),
            vec![
                serde_json::json!({ "type": "deepseek_web_search" }),
                serde_json::json!({ "type": "deepseek_read_url" }),
            ]
        );
        assert!(
            extra_tool_entries(&[
                HostedTool::GoogleSearch { options: None },
                HostedTool::UrlContext
            ])
            .is_empty(),
            "Google hosted search is generateContent-only, not a tools-array entry"
        );
        let mapped =
            crate::HostedToolDialect::DeepSeek.hosted_tools(&[HostedTool::web_search(None)]);
        assert_eq!(mapped, vec![HostedTool::DeepSeekSearch]);
        let google = crate::HostedToolDialect::Google.hosted_tools(&[HostedTool::web_search(None)]);
        assert!(matches!(google[0], HostedTool::GoogleSearch { .. }));
        assert!(
            extra_tool_entries(&google).is_empty(),
            "Google dialect WebSearch must not splice google_search onto Chat Completions"
        );
        let openrouter =
            crate::HostedToolDialect::OpenRouter.hosted_tools(&[HostedTool::web_search(None)]);
        assert_eq!(openrouter, vec![HostedTool::OpenRouterWebSearch]);
        assert_eq!(
            extra_tool_entries(&openrouter),
            vec![serde_json::json!({
                "type": "openrouter:web_search",
                "parameters": { "engine": "auto" },
            })]
        );
        assert_eq!(
            extra_tool_entries(&[HostedTool::OpenRouterToolSearch]),
            vec![serde_json::json!({ "type": "openrouter:tool_search" })]
        );
        let search =
            crate::HostedToolDialect::OpenRouter.hosted_tools(&[HostedTool::OpenRouterToolSearch]);
        assert_eq!(search, vec![HostedTool::OpenRouterToolSearch]);
    }

    #[test]
    fn openrouter_pdf_plugin_is_emitted_only_when_a_file_part_is_present() {
        let text_only = ConversationRequest::from_items(vec![ConversationItem::user("hi")]);
        assert!(openrouter_plugins_for_request(&text_only).is_none());
        let mut with_pdf =
            ConversationRequest::from_items(vec![ConversationItem::User(crate::UserItem {
                content: vec![ContentPart::File {
                    filename: Some(Arc::from("doc.pdf")),
                    url: Arc::from("https://example.com/doc.pdf"),
                }],
                ..Default::default()
            })]);
        with_pdf.model = Some("openrouter/test".into());
        assert_eq!(
            openrouter_plugins_for_request(&with_pdf),
            Some(vec![openrouter_file_parser_plugin()])
        );
    }

    #[test]
    fn responses_file_parts_serialize_as_input_file() {
        let req = ConversationRequest::from_items(vec![ConversationItem::User(crate::UserItem {
            content: vec![
                ContentPart::File {
                    filename: Some(Arc::from("doc.pdf")),
                    url: Arc::from("https://example.com/doc.pdf"),
                },
                ContentPart::File {
                    filename: Some(Arc::from("inline.pdf")),
                    url: Arc::from("data:application/pdf;base64,AAAA"),
                },
            ],
            ..Default::default()
        })]);
        let responses_req: rs::CreateResponse = (&req).into();
        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        let dumped = serde_json::to_value(&items).expect("serialize input items");
        let dumped = dumped.to_string();
        assert!(
            dumped.contains("\"input_file\""),
            "expected input_file parts, got {dumped}"
        );
        assert!(dumped.contains("\"file_url\":\"https://example.com/doc.pdf\""));
        assert!(dumped.contains("\"filename\":\"doc.pdf\""));
        assert!(dumped.contains("\"file_data\":\"data:application/pdf;base64,AAAA\""));
        assert!(dumped.contains("\"filename\":\"inline.pdf\""));
        assert!(
            !dumped.contains("[file:"),
            "file parts must not degrade to input_text, got {dumped}"
        );
    }

    #[test]
    fn function_tool_colliding_with_hosted_x_search_is_dropped() {
        let mut req = ConversationRequest::from_items(vec![ConversationItem::user("hi")])
            .with_tools(vec![ToolSpec {
                name: "x_search".to_string(),
                description: None,
                parameters: serde_json::json!({"type": "object"}),
            }]);
        req.hosted_tools = vec![HostedTool::XSearch { options: None }];

        let responses_req: rs::CreateResponse = (&req).into();
        let tools = responses_req.tools.unwrap_or_default();
        assert!(tools.is_empty(), "expected no tools, got: {tools:?}");
        let entries = extra_tool_entries(&req.hosted_tools);
        assert_eq!(entries, vec![serde_json::json!({"type": "x_search"})]);
    }

    /// The hosted `web_search` domain policy only reaches the API through this raw
    /// entry (async_openai's typed filters model no blocklist), so both filters must
    /// survive the `HostedTool` → `extra_tool_entries` hop, and an empty/absent
    /// policy must stay byte-identical to the bare tool.
    #[test]
    fn web_search_domain_filters_reach_the_tool_entry() {
        let hosted = |options: Option<WebSearchOptions>| {
            extra_tool_entries(&[HostedTool::WebSearch { options }])
        };
        assert_eq!(
            hosted(Some(WebSearchOptions {
                allowed_domains: Some(vec!["docs.x.ai".into(), "arxiv.org".into()]),
                excluded_domains: None,
            })),
            vec![serde_json::json!({
                "type": "web_search",
                "filters": { "allowed_domains": ["docs.x.ai", "arxiv.org"] },
            })]
        );
        assert_eq!(
            hosted(Some(WebSearchOptions {
                allowed_domains: None,
                excluded_domains: Some(vec!["reddit.com".into()]),
            })),
            vec![serde_json::json!({
                "type": "web_search",
                "filters": { "excluded_domains": ["reddit.com"] },
            })]
        );

        // No policy (absent, default, or empty lists) emits the bare tool.
        let bare = vec![serde_json::json!({ "type": "web_search" })];
        assert_eq!(hosted(None), bare);
        assert_eq!(hosted(Some(WebSearchOptions::default())), bare);
        assert_eq!(
            hosted(Some(WebSearchOptions {
                allowed_domains: Some(vec![]),
                excluded_domains: Some(vec![]),
            })),
            bare
        );
    }

    #[test]
    fn x_search_serializes_to_the_tool_entry() {
        // A full bound reaches the flat snake_case entry; an empty or `None` bound emits the bare entry.
        let dated = extra_tool_entries(&[HostedTool::XSearch {
            options: Some(XSearchOptions {
                date_bound: Some(
                    SearchDateBound::new(Some("2024-01-01".into()), Some("2024-03-15".into()))
                        .unwrap(),
                ),
            }),
        }]);
        assert_eq!(
            dated,
            vec![serde_json::json!({
                "type": "x_search",
                "from_date": "2024-01-01",
                "to_date": "2024-03-15",
            })]
        );
        let bare = vec![serde_json::json!({"type": "x_search"})];
        assert_eq!(
            extra_tool_entries(&[HostedTool::XSearch {
                options: Some(XSearchOptions {
                    date_bound: Some(SearchDateBound::new(None, None).unwrap()),
                }),
            }]),
            bare
        );
        assert_eq!(
            extra_tool_entries(&[HostedTool::XSearch { options: None }]),
            bare
        );
    }

    #[test]
    fn tool_overrides_update_apply_merges_tristate() {
        let x = XSearchOptions {
            date_bound: Some(SearchDateBound::new(None, Some("2024-03-15".into())).unwrap()),
        };
        let w = WebSearchOptions {
            allowed_domains: Some(vec!["x.com".into()]),
            excluded_domains: None,
        };

        // set: an object sets that tool's options.
        let base = ToolOverridesUpdate {
            x_search: Some(Some(x.clone())),
            web_search: None,
        }
        .apply(None);
        assert_eq!(
            base.as_ref().and_then(|o| o.x_search.clone()),
            Some(x.clone())
        );

        // leave: an absent field keeps the base's entry; a set field updates only itself.
        let merged = ToolOverridesUpdate {
            x_search: None,
            web_search: Some(Some(w.clone())),
        }
        .apply(base.clone());
        assert_eq!(merged.as_ref().and_then(|o| o.x_search.clone()), Some(x));
        assert_eq!(merged.and_then(|o| o.web_search), Some(w));

        // clear: `null` clears just that tool; clearing the last remaining tool
        // empties the override to `None`.
        let cleared = ToolOverridesUpdate {
            x_search: Some(None),
            web_search: None,
        }
        .apply(base);
        assert!(cleared.is_none());
    }

    #[test]
    fn empty_per_turn_override_never_clears_a_seeded_cutoff() {
        use serde_json::json;
        // A stray empty `{}` carries no instruction, so a definition-seeded cutoff must survive it
        // (only an explicit bound changes the window; `null` reverts to the seed).
        let update = ToolOverridesUpdate::parse(&json!({"xSearch": {}}))
            .unwrap()
            .apply(None);
        let mut tools = vec![HostedTool::XSearch {
            options: Some(XSearchOptions {
                date_bound: Some(SearchDateBound::new(None, Some("2024-01-01".into())).unwrap()),
            }),
        }];
        let applied = apply_tool_overrides(&mut tools, update.as_ref());
        assert_eq!(
            applied
                .x_search
                .and_then(|x| x.date_bound)
                .and_then(|b| b.to_date().map(str::to_owned)),
            Some("2024-01-01".to_string()),
            "an empty override must not widen a seeded cutoff"
        );

        let mut tools = vec![HostedTool::XSearch {
            options: Some(XSearchOptions {
                date_bound: Some(SearchDateBound::new(None, Some("2024-01-01".into())).unwrap()),
            }),
        }];
        let direct = ToolOverrides::parse(&json!({"xSearch": {}})).unwrap();
        let applied = apply_tool_overrides(&mut tools, Some(&direct));
        assert_eq!(
            applied
                .x_search
                .and_then(|x| x.date_bound)
                .and_then(|b| b.to_date().map(str::to_owned)),
            Some("2024-01-01".to_string()),
            "an empty override leaves the seeded bound, which stays attested"
        );
    }

    #[test]
    fn search_date_bound_validation() {
        // Non-canonical dates: unpadded is NotZeroPadded; a five-digit year and year 0 (below the
        // minimum year 1) are InvalidDate; a valid padded window is accepted.
        assert!(matches!(
            SearchDateBound::new(Some("2024-3-5".into()), None),
            Err(SearchDateBoundError::NotZeroPadded { .. })
        ));
        assert!(matches!(
            SearchDateBound::new(Some("10000-01-01".into()), None),
            Err(SearchDateBoundError::InvalidDate { .. })
        ));
        assert!(matches!(
            SearchDateBound::new(Some("0000-01-01".into()), None),
            Err(SearchDateBoundError::InvalidDate { .. })
        ));
        assert!(SearchDateBound::new(Some("0001-01-01".into()), Some("0099-12-31".into())).is_ok());

        // Inverted window is rejected with the typed error; equal and ordered windows are accepted.
        assert!(matches!(
            SearchDateBound::new(Some("2024-03-15".into()), Some("2024-01-01".into())),
            Err(SearchDateBoundError::InvertedWindow { .. })
        ));
        assert!(SearchDateBound::new(Some("2024-01-01".into()), Some("2024-01-01".into())).is_ok());
        assert!(SearchDateBound::new(Some("2024-01-01".into()), Some("2024-01-02".into())).is_ok());

        // The rejection also holds through parse and the composed aggregate wire type, so a client
        // cannot smuggle an inverted window past the outer types.
        let inverted = serde_json::json!({"fromDate": "2024-03-15", "toDate": "2024-01-01"});
        let err = SearchDateBound::parse(&inverted)
            .expect_err("inverted window must fail parse")
            .to_string();
        assert!(err.contains("on or before"), "unhelpful error: {err}");
        assert!(
            ToolOverridesUpdate::parse(&serde_json::json!({"xSearch": {"dateBound": &inverted}}))
                .is_err(),
            "inverted window must fail through the aggregate wire type"
        );
    }

    #[test]
    fn function_web_search_kept_when_no_hosted_tools() {
        let req =
            ConversationRequest::from_items(vec![ConversationItem::user("hi")]).with_tools(vec![
                ToolSpec {
                    name: "web_search".to_string(),
                    description: None,
                    parameters: serde_json::json!({"type": "object"}),
                },
            ]);

        let responses_req: rs::CreateResponse = (&req).into();
        let tools = responses_req.tools.expect("tools should be set");
        let function_names: Vec<&str> = tools
            .iter()
            .filter_map(|t| match t {
                rs::Tool::Function(f) => Some(f.name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(function_names, vec!["web_search"]);
    }

    #[test]
    fn json_schema_converts_to_all_three_api_wire_formats() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "summary": { "type": "string" } },
            "required": ["summary"]
        });

        let req = ConversationRequest::from_items(vec![ConversationItem::user("Summarize")])
            .with_json_schema(schema.clone());

        // Chat Completions: json_schema → response_format
        let chat_req: ChatCompletionRequest = req.clone().into();
        let fmt = serde_json::to_value(chat_req.response_format.unwrap()).unwrap();
        assert_eq!(fmt["type"], "json_schema");
        assert_eq!(fmt["json_schema"]["name"], STRUCTURED_OUTPUT_SCHEMA_NAME);
        assert_eq!(fmt["json_schema"]["strict"], true);
        assert_eq!(fmt["json_schema"]["schema"], schema);

        // Responses API: json_schema → text.format
        let resp: rs::CreateResponse = (&req).into();
        let rs::TextResponseFormatConfiguration::JsonSchema(f) = resp.text.unwrap().format else {
            panic!("Expected json_schema format");
        };
        assert_eq!(f.name, STRUCTURED_OUTPUT_SCHEMA_NAME);
        assert_eq!(f.strict, Some(true));
        assert_eq!(f.schema, Some(schema.clone()));

        // Messages API: json_schema → output_config.format
        let msgs_req = build_messages_request(&req);
        let output_config = msgs_req.output_config.expect("output_config should be set");
        let fmt = output_config.format.expect("format should be set");
        let crate::messages::OutputFormat::JsonSchema { schema: s } = fmt;
        assert_eq!(s, schema);
        assert!(msgs_req.thinking.is_none());
        assert!(output_config.effort.is_none());
    }

    #[test]
    fn json_schema_and_reasoning_effort_are_orthogonal_in_output_config() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "x": { "type": "string" } },
            "required": ["x"]
        });
        let mut req = ConversationRequest::from_items(vec![ConversationItem::user("go")])
            .with_json_schema(schema);
        req.reasoning_effort = Some(crate::ReasoningEffort::High);

        let msgs = build_messages_request(&req);
        let oc = msgs.output_config.expect("output_config present");
        assert_eq!(oc.effort.as_deref(), Some("high"));
        assert!(oc.format.is_some());
        assert!(
            msgs.thinking.is_some(),
            "thinking set when effort is present"
        );
    }

    #[test]
    fn test_user_with_image() {
        let mut user = ConversationItem::user("Check this image");
        user.add_image("https://example.com/image.png");

        let ConversationItem::User(u) = &user else {
            panic!("Expected User item");
        };
        assert_eq!(u.content.len(), 2);
        assert_matches!(
            &u.content[1],
            ContentPart::Image { url } if url.as_ref() == "https://example.com/image.png"
        );

        // Convert to chat request and verify
        let chat_msg = conversation_item_to_chat_message(user);
        let blocks = chat_msg.content.blocks();
        assert_eq!(blocks.len(), 2);
        assert_matches!(
            &blocks[1],
            ChatContentBlock::ImageUrl { image_url } if image_url.url == "https://example.com/image.png"
        );
    }

    #[test]
    fn test_chat_response_message_to_conversation_item() {
        use crate::types::{ChatResponseMessage, Role, ToolCallFunction, ToolCallResponse};

        // Simple text response
        let response_msg = ChatResponseMessage {
            role: Role::Assistant,
            content: Some("Hello, world!".to_string()),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
            citations: None,
        };

        let item: ConversationItem = response_msg.into();
        assert_eq!(item.text_content(), "Hello, world!");
        assert_eq!(item.role(), Role::Assistant);

        // Response with reasoning
        let response_with_reasoning = ChatResponseMessage {
            role: Role::Assistant,
            content: Some("The answer is 42.".to_string()),
            reasoning_content: Some("Let me think step by step...".to_string()),
            tool_calls: vec![],
            tool_call_id: None,
            citations: None,
        };

        let item: ConversationItem = response_with_reasoning.into();
        let ConversationItem::Assistant(a) = &item else {
            panic!("Expected Assistant item");
        };
        assert_eq!(a.content.as_ref(), "The answer is 42.");
        // Reasoning content from a chat-completions ChatResponseMessage is
        // dropped on the single-item `From` path; the streaming consumer
        // produces a sibling `ConversationItem::Reasoning` instead. See
        // the doc comment on `From<ChatResponseMessage>`.

        // Response with tool calls
        let response_with_tools = ChatResponseMessage {
            role: Role::Assistant,
            content: None,
            reasoning_content: None,
            tool_calls: vec![ToolCallResponse {
                id: "call_123".to_string(),
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: "read_file".to_string(),
                    arguments: r#"{"path": "/foo.txt"}"#.to_string(),
                },
                extra_content: None,
            }],
            tool_call_id: None,
            citations: None,
        };

        let item: ConversationItem = response_with_tools.into();
        let ConversationItem::Assistant(a) = &item else {
            panic!("Expected Assistant item");
        };
        assert_eq!(a.tool_calls.len(), 1);
        assert_eq!(a.tool_calls[0].id.as_ref(), "call_123");
        assert_eq!(a.tool_calls[0].name, "read_file");
    }

    #[test]
    fn test_responses_api_response_to_conversation_item() {
        use crate::rs;

        // Create a Response with text output
        let response = rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 1234567890,
            completed_at: None,
            error: None,
            id: "resp_123".to_string(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "grok-3".to_string(),
            object: "response".to_string(),
            output: vec![rs::OutputItem::Message(rs::OutputMessage {
                content: vec![rs::OutputMessageContent::OutputText(
                    rs::OutputTextContent {
                        text: "Hello from Responses API!".to_string(),
                        annotations: vec![],
                        logprobs: None,
                    },
                )],
                id: "msg_123".to_string(),
                role: rs::AssistantRole::Assistant,
                status: rs::OutputStatus::Completed,
            })],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        };

        let items = response_to_conversation_items(response);
        let item = items
            .into_iter()
            .next_back()
            .expect("response produces at least a trailing Assistant");
        assert_eq!(item.text_content(), "Hello from Responses API!");
        let ConversationItem::Assistant(a) = &item else {
            panic!("Expected Assistant item");
        };
        assert_eq!(a.model_id, Some("grok-3".to_string()));
        assert_eq!(
            a.reasoning_effort, None,
            "no reasoning config on the response => no effort recorded"
        );

        // Response with function call
        let response_with_fc = rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 1234567890,
            completed_at: None,
            error: None,
            id: "resp_456".to_string(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "grok-3".to_string(),
            object: "response".to_string(),
            output: vec![rs::OutputItem::FunctionCall(rs::FunctionToolCall {
                arguments: r#"{"path": "/bar.txt"}"#.to_string(),
                call_id: "call_789".to_string(),
                name: "read_file".to_string(),
                id: None,
                status: None,
            })],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        };

        let items = response_to_conversation_items(response_with_fc);
        let item = items
            .into_iter()
            .next_back()
            .expect("response produces at least a trailing Assistant");
        let ConversationItem::Assistant(a) = &item else {
            panic!("Expected Assistant item");
        };
        assert_eq!(a.tool_calls.len(), 1);
        assert_eq!(a.tool_calls[0].id.as_ref(), "call_789");
        assert_eq!(a.tool_calls[0].name, "read_file");
    }

    /// `response.reasoning.effort` (echoed by the server) is stamped on the
    /// trailing Assistant item beside `model_id`/`model_fingerprint`, and
    /// round-trips through the persisted JSON.
    #[test]
    fn test_response_reasoning_effort_stamped_on_assistant() {
        use crate::rs;

        let response = rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 1234567890,
            completed_at: None,
            error: None,
            id: "resp_eff".to_string(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "grok-3".to_string(),
            object: "response".to_string(),
            output: vec![],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: Some(rs::Reasoning {
                effort: Some(rs::ReasoningEffort::Xhigh),
                summary: None,
            }),
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        };

        let items = response_to_conversation_items(response);
        let ConversationItem::Assistant(a) = items.last().expect("trailing Assistant") else {
            panic!("Expected Assistant item");
        };
        assert_eq!(a.reasoning_effort, Some(crate::ReasoningEffort::Xhigh));

        // Round-trips through the persisted representation.
        let json = serde_json::to_string(&items.last().unwrap()).unwrap();
        assert!(json.contains(r#""reasoning_effort":"xhigh""#), "{json}");
        let back: ConversationItem = serde_json::from_str(&json).unwrap();
        let ConversationItem::Assistant(b) = back else {
            panic!("Expected Assistant item");
        };
        assert_eq!(b.reasoning_effort, Some(crate::ReasoningEffort::Xhigh));
    }

    // ============================================================================
    // Tool Calls Roundtrip Tests
    // ============================================================================

    #[test]
    fn test_tool_calls_roundtrip_to_chat_request() {
        let tool_call = ToolCall {
            id: "call_abc123".into(),
            name: "read_file".to_string(),
            arguments: r#"{"path": "/foo.txt", "limit": 100}"#.into(),
            thought_signature: None,
        };

        let item = ConversationItem::assistant_tool_calls(vec![tool_call.clone()]);

        // Convert to ChatRequestMessage
        let chat_msg = conversation_item_to_chat_message(item.clone());
        assert_eq!(chat_msg.tool_calls.len(), 1);
        assert_eq!(chat_msg.tool_calls[0].id, Some("call_abc123".to_string()));
        assert_eq!(chat_msg.tool_calls[0].function.name, "read_file");
        assert_eq!(
            chat_msg.tool_calls[0].function.arguments,
            r#"{"path": "/foo.txt", "limit": 100}"#
        );

        // Convert back to ConversationItem
        let back: ConversationItem = chat_msg.into();
        let ConversationItem::Assistant(a) = back else {
            panic!("Expected Assistant item");
        };
        assert_eq!(a.tool_calls.len(), 1);
        assert_eq!(a.tool_calls[0].id.as_ref(), "call_abc123");
        assert_eq!(a.tool_calls[0].name, "read_file");
        assert_eq!(
            a.tool_calls[0].arguments.as_ref(),
            r#"{"path": "/foo.txt", "limit": 100}"#
        );
    }

    #[test]
    fn test_multiple_tool_calls_roundtrip() {
        let tool_calls = vec![
            ToolCall {
                id: "call_1".into(),
                name: "read_file".to_string(),
                arguments: r#"{"path": "/a.txt"}"#.into(),
                thought_signature: None,
            },
            ToolCall {
                id: "call_2".into(),
                name: "bash".to_string(),
                arguments: r#"{"command": "ls -la"}"#.into(),
                thought_signature: None,
            },
            ToolCall {
                id: "call_3".into(),
                name: "grep".to_string(),
                arguments: r#"{"pattern": "TODO", "path": "."}"#.into(),
                thought_signature: None,
            },
        ];

        let item = ConversationItem::assistant_tool_calls(tool_calls);

        // To ChatRequestMessage
        let chat_msg = conversation_item_to_chat_message(item);
        assert_eq!(chat_msg.tool_calls.len(), 3);
        assert_eq!(chat_msg.tool_calls[0].function.name, "read_file");
        assert_eq!(chat_msg.tool_calls[1].function.name, "bash");
        assert_eq!(chat_msg.tool_calls[2].function.name, "grep");

        // Back to ConversationItem
        let back: ConversationItem = chat_msg.into();
        let ConversationItem::Assistant(a) = back else {
            panic!("Expected Assistant item");
        };
        assert_eq!(a.tool_calls.len(), 3);
        assert_eq!(a.tool_calls[0].name, "read_file");
        assert_eq!(a.tool_calls[1].name, "bash");
        assert_eq!(a.tool_calls[2].name, "grep");
    }

    #[test]
    fn test_assistant_with_content_and_tool_calls() {
        // Assistant can have both text content and tool calls
        let assistant = AssistantItem {
            content: "Let me help you with that.".into(),
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "read_file".to_string(),
                arguments: r#"{"path": "/test.txt"}"#.into(),
                thought_signature: None,
            }],
            model_id: Some("grok-3".to_string()),
            model_fingerprint: None,
            reasoning_effort: None,
        };

        let item = ConversationItem::Assistant(assistant.clone());
        let chat_msg = conversation_item_to_chat_message(item);

        assert_eq!(chat_msg.text_content(), "Let me help you with that.");
        assert_eq!(chat_msg.tool_calls.len(), 1);
        assert_eq!(chat_msg.model_id, Some("grok-3".to_string()));
    }

    // ============================================================================
    // Responses API Tool Conversion Tests
    // ============================================================================

    #[test]
    fn test_tool_calls_to_responses_api() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("System"),
            ConversationItem::user("User"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_1".into(),
                name: "bash".to_string(),
                arguments: r#"{"command": "ls"}"#.into(),
                thought_signature: None,
            }]),
        ]);

        let responses_req: rs::CreateResponse = (&req).into();

        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        // Should have: system message, user message, (possibly assistant text), function_call
        // Find the FunctionCall item
        let fc_items: Vec<_> = items
            .iter()
            .filter(|item| matches!(item, rs::InputItem::Item(rs::Item::FunctionCall(_))))
            .collect();

        assert_eq!(fc_items.len(), 1, "Expected exactly one FunctionCall item");

        let rs::InputItem::Item(rs::Item::FunctionCall(fc)) = fc_items[0] else {
            panic!("Expected FunctionCall item");
        };
        assert_eq!(fc.call_id, "call_1");
        assert_eq!(fc.name, "bash");
        assert_eq!(fc.arguments, r#"{"command": "ls"}"#);
    }

    #[test]
    fn test_tool_result_to_responses_api() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("System"),
            ConversationItem::user("User"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_1".into(),
                name: "bash".to_string(),
                arguments: r#"{"command": "ls"}"#.into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_1", "file1.txt\nfile2.txt\nfile3.txt"),
        ]);

        let responses_req: rs::CreateResponse = (&req).into();

        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        // Find the FunctionCallOutput item
        let fco_items: Vec<_> = items
            .iter()
            .filter(|item| matches!(item, rs::InputItem::Item(rs::Item::FunctionCallOutput(_))))
            .collect();

        assert_eq!(
            fco_items.len(),
            1,
            "Expected exactly one FunctionCallOutput item"
        );

        let rs::InputItem::Item(rs::Item::FunctionCallOutput(fco)) = fco_items[0] else {
            panic!("Expected FunctionCallOutput item");
        };
        assert_eq!(fco.call_id, "call_1");
        let rs::FunctionCallOutput::Text(text) = &fco.output else {
            panic!("Expected Text output");
        };
        assert_eq!(text, "file1.txt\nfile2.txt\nfile3.txt");
    }

    #[test]
    fn test_multiple_tool_results_to_responses_api() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::user("Run these commands"),
            ConversationItem::assistant_tool_calls(vec![
                ToolCall {
                    id: "call_1".into(),
                    name: "bash".to_string(),
                    arguments: r#"{"command": "ls"}"#.into(),
                    thought_signature: None,
                },
                ToolCall {
                    id: "call_2".into(),
                    name: "bash".to_string(),
                    arguments: r#"{"command": "pwd"}"#.into(),
                    thought_signature: None,
                },
            ]),
            ConversationItem::tool_result("call_1", "output1"),
            ConversationItem::tool_result("call_2", "output2"),
        ]);

        let responses_req: rs::CreateResponse = (&req).into();

        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        let fco_items: Vec<_> = items
            .iter()
            .filter_map(|item| {
                if let rs::InputItem::Item(rs::Item::FunctionCallOutput(fco)) = item {
                    Some(fco)
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(fco_items.len(), 2);
        assert_eq!(fco_items[0].call_id, "call_1");
        assert_eq!(fco_items[1].call_id, "call_2");
    }

    // ============================================================================
    // Encrypted Reasoning Tests
    // ============================================================================

    #[test]
    fn test_reasoning_content_from_text() {
        let reasoning = ReasoningContent::from_text("Let me think step by step...");
        assert_eq!(
            reasoning.text.as_deref(),
            Some("Let me think step by step...")
        );
        assert!(reasoning.encrypted.is_none());
        assert!(!reasoning.is_empty());
    }

    #[test]
    fn test_reasoning_content_from_encrypted() {
        let reasoning = ReasoningContent::from_encrypted("enc_abc123_encrypted_data");
        assert!(reasoning.text.is_none());
        assert_eq!(
            reasoning.encrypted.as_deref(),
            Some("enc_abc123_encrypted_data")
        );
        assert!(!reasoning.is_empty());
    }

    #[test]
    fn test_reasoning_content_helper_round_trip() {
        // `ReasoningContent` still exists for the chat-completions wire +
        // legacy paths. Confirm both fields survive serde.
        let reasoning = ReasoningContent {
            text: Some("Visible reasoning".into()),
            encrypted: Some("enc_hidden_data".into()),
            id: None,
        };
        assert!(!reasoning.is_empty());
        let json = serde_json::to_string(&reasoning).expect("serialize");
        let back: ReasoningContent = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.text.as_deref(), Some("Visible reasoning"));
        assert_eq!(back.encrypted.as_deref(), Some("enc_hidden_data"));
    }

    #[test]
    fn test_reasoning_content_empty() {
        let reasoning = ReasoningContent {
            text: None,
            encrypted: None,
            id: None,
        };
        assert!(reasoning.is_empty());
    }

    #[test]
    fn test_responses_api_with_reasoning() {
        // Test conversion from Responses API response with reasoning
        let response = rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 1234567890,
            completed_at: None,
            error: None,
            id: "resp_123".to_string(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "grok-3".to_string(),
            object: "response".to_string(),
            output: vec![
                rs::OutputItem::Reasoning(rs::ReasoningItem {
                    id: "reasoning_1".to_string(),
                    summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                        text: "I need to analyze this carefully.".to_string(),
                    })],
                    content: None,
                    encrypted_content: None,
                    status: None,
                }),
                rs::OutputItem::Message(rs::OutputMessage {
                    content: vec![rs::OutputMessageContent::OutputText(
                        rs::OutputTextContent {
                            text: "Here is my answer.".to_string(),
                            annotations: vec![],
                            logprobs: None,
                        },
                    )],
                    id: "msg_123".to_string(),
                    role: rs::AssistantRole::Assistant,
                    status: rs::OutputStatus::Completed,
                }),
            ],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        };

        // The full flat-list shape (Reasoning siblings preserved) is
        // exercised in the `test_response_to_conversation_items_preserves_*`
        // tests below; here we just assert the trailing Assistant content.
        let items = response_to_conversation_items(response);
        let item = items
            .into_iter()
            .next_back()
            .expect("response produces at least a trailing Assistant");
        let ConversationItem::Assistant(a) = &item else {
            panic!("Expected Assistant item");
        };
        assert_eq!(a.content.as_ref(), "Here is my answer.");
    }

    #[test]
    fn test_responses_api_with_encrypted_reasoning() {
        // Test that encrypted reasoning content is preserved from Responses API
        let response = rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 1234567890,
            completed_at: None,
            error: None,
            id: "resp_456".to_string(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "grok-3".to_string(),
            object: "response".to_string(),
            output: vec![
                rs::OutputItem::Reasoning(rs::ReasoningItem {
                    id: "reasoning_enc".to_string(),
                    summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                        text: "Visible thinking summary".to_string(),
                    })],
                    content: None,
                    encrypted_content: Some("enc_base64_encrypted_reasoning_data_here".to_string()),
                    status: Some(rs::OutputStatus::Completed),
                }),
                rs::OutputItem::Message(rs::OutputMessage {
                    content: vec![rs::OutputMessageContent::OutputText(
                        rs::OutputTextContent {
                            text: "My response based on reasoning.".to_string(),
                            annotations: vec![],
                            logprobs: None,
                        },
                    )],
                    id: "msg_456".to_string(),
                    role: rs::AssistantRole::Assistant,
                    status: rs::OutputStatus::Completed,
                }),
            ],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        };

        // Exercise the flat-list path: reasoning now lives as a sibling.
        let items = response_to_conversation_items(response);
        let assistant_idx = items
            .iter()
            .position(|i| matches!(i, ConversationItem::Assistant(_)))
            .expect("assistant present");
        let ConversationItem::Assistant(a) = &items[assistant_idx] else {
            unreachable!()
        };
        assert_eq!(a.content.as_ref(), "My response based on reasoning.");

        let reasoning_sibling = items
            .iter()
            .find_map(|i| match i {
                ConversationItem::Reasoning(r) => Some(r),
                _ => None,
            })
            .expect("reasoning sibling present");
        // Both text summary and encrypted content should be preserved
        assert_eq!(
            reasoning_sibling.summary.first().map(|sp| match sp {
                rs::SummaryPart::SummaryText(t) => t.text.as_str(),
            }),
            Some("Visible thinking summary")
        );
        assert_eq!(
            reasoning_sibling.encrypted_content.as_deref(),
            Some("enc_base64_encrypted_reasoning_data_here")
        );
    }

    #[test]
    fn test_responses_api_with_only_encrypted_reasoning() {
        // Test case where there's only encrypted content, no visible summary
        let response = rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 1234567890,
            completed_at: None,
            error: None,
            id: "resp_789".to_string(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "grok-3".to_string(),
            object: "response".to_string(),
            output: vec![
                rs::OutputItem::Reasoning(rs::ReasoningItem {
                    id: "reasoning_only_enc".to_string(),
                    summary: vec![], // Empty summary
                    content: None,
                    encrypted_content: Some("enc_only_encrypted_no_visible_summary".to_string()),
                    status: Some(rs::OutputStatus::Completed),
                }),
                rs::OutputItem::Message(rs::OutputMessage {
                    content: vec![rs::OutputMessageContent::OutputText(
                        rs::OutputTextContent {
                            text: "Response.".to_string(),
                            annotations: vec![],
                            logprobs: None,
                        },
                    )],
                    id: "msg_789".to_string(),
                    role: rs::AssistantRole::Assistant,
                    status: rs::OutputStatus::Completed,
                }),
            ],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        };

        // Flat-list path: reasoning sibling carries the encrypted blob,
        // empty summary maps to an empty `Vec<SummaryPart>`.
        let items = response_to_conversation_items(response);
        let reasoning_sibling = items
            .iter()
            .find_map(|i| match i {
                ConversationItem::Reasoning(r) => Some(r),
                _ => None,
            })
            .expect("reasoning sibling present");
        assert!(reasoning_sibling.summary.is_empty());
        assert_eq!(
            reasoning_sibling.encrypted_content.as_deref(),
            Some("enc_only_encrypted_no_visible_summary")
        );
    }

    #[test]
    fn test_reasoning_content_serialization_with_encrypted() {
        // Test that ReasoningContent correctly serializes/deserializes with both fields
        let reasoning = ReasoningContent {
            text: Some("Let me think...".into()),
            encrypted: Some("enc_abc123".into()),
            id: None,
        };

        let json = serde_json::to_string(&reasoning).expect("Should serialize");
        assert!(json.contains("Let me think..."));
        assert!(json.contains("enc_abc123"));

        let back: ReasoningContent = serde_json::from_str(&json).expect("Should deserialize");
        assert_eq!(back.text.as_deref(), Some("Let me think..."));
        assert_eq!(back.encrypted.as_deref(), Some("enc_abc123"));
    }

    #[test]
    fn test_conversation_item_with_sibling_reasoning_serialization() {
        // Reasoning is now a sibling variant — round-trip both items
        // through serde and confirm they survive.
        let reasoning_item = ConversationItem::Reasoning(rs::ReasoningItem {
            id: "reasoning_1".to_string(),
            summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                text: "Computing the answer...".to_string(),
            })],
            content: None,
            encrypted_content: Some("enc_ultimate_answer_computation".to_string()),
            status: None,
        });
        let assistant_item = ConversationItem::Assistant(AssistantItem {
            content: "The answer is 42.".into(),
            tool_calls: vec![],
            model_id: Some("grok-3".to_string()),
            model_fingerprint: None,
            reasoning_effort: None,
        });

        for item in [reasoning_item, assistant_item] {
            let json = serde_json::to_string(&item).expect("Should serialize");
            let back: ConversationItem = serde_json::from_str(&json).expect("Should deserialize");
            assert_eq!(std::mem::discriminant(&item), std::mem::discriminant(&back));
        }
    }

    #[test]
    fn test_encrypted_reasoning_included_in_responses_api_request() {
        // Test that when building a Responses API request, encrypted reasoning is included
        // This is crucial for context continuity across turns
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("You are helpful"),
            ConversationItem::user("What is 2+2?"),
            // Previous reasoning + assistant: reasoning is now a sibling.
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r1".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: "Let me calculate 2+2...".to_string(),
                })],
                content: None,
                encrypted_content: Some("enc_secret_reasoning_chain".to_string()),
                status: None,
            }),
            ConversationItem::Assistant(AssistantItem {
                content: "The answer is 4.".into(),
                tool_calls: vec![],
                model_id: Some("grok-3".to_string()),
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            // New user message
            ConversationItem::user("Now what is 3+3?"),
        ]);

        let responses_req: rs::CreateResponse = (&req).into();

        // Find the reasoning item in the input
        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        let reasoning_items: Vec<_> = items
            .iter()
            .filter_map(|item| {
                if let rs::InputItem::Item(rs::Item::Reasoning(r)) = item {
                    Some(r)
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(
            reasoning_items.len(),
            1,
            "Should have exactly one reasoning item"
        );

        let reasoning = reasoning_items[0];
        // Verify encrypted content is included
        assert_eq!(
            reasoning.encrypted_content,
            Some("enc_secret_reasoning_chain".to_string())
        );

        // Verify summary text is included
        assert_eq!(reasoning.summary.len(), 1);
        let rs::SummaryPart::SummaryText(summary) = &reasoning.summary[0];
        assert_eq!(summary.text, "Let me calculate 2+2...");
    }

    #[test]
    fn test_only_encrypted_reasoning_included_in_request() {
        // Test that when there's only encrypted content (no visible summary),
        // it's still included in the request
        let req = ConversationRequest::from_items(vec![
            ConversationItem::user("Hello"),
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: String::new(),
                summary: vec![],
                content: None,
                encrypted_content: Some("enc_hidden_thoughts".to_string()),
                status: None,
            }),
            ConversationItem::Assistant(AssistantItem {
                content: "Hi!".into(),
                tool_calls: vec![],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
        ]);

        let responses_req: rs::CreateResponse = (&req).into();

        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        let reasoning_items: Vec<_> = items
            .iter()
            .filter_map(|item| {
                if let rs::InputItem::Item(rs::Item::Reasoning(r)) = item {
                    Some(r)
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(reasoning_items.len(), 1);
        let reasoning = reasoning_items[0];

        // Encrypted content should be present
        assert_eq!(
            reasoning.encrypted_content,
            Some("enc_hidden_thoughts".to_string())
        );

        // Summary should be empty
        assert!(reasoning.summary.is_empty());
    }

    #[test]
    fn test_no_reasoning_item_when_no_reasoning() {
        // Test that when there's no reasoning, no reasoning item is added
        let req = ConversationRequest::from_items(vec![
            ConversationItem::user("Hello"),
            ConversationItem::assistant("Hi!"), // No reasoning
        ]);

        let responses_req: rs::CreateResponse = (&req).into();

        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        let reasoning_items: Vec<_> = items
            .iter()
            .filter(|item| matches!(item, rs::InputItem::Item(rs::Item::Reasoning(_))))
            .collect();

        assert!(reasoning_items.is_empty(), "Should have no reasoning items");
    }

    // ============================================================================
    // ConversationRequest with Tools Tests
    // ============================================================================

    #[test]
    fn test_conversation_request_with_tools_to_chat_completion() {
        let tools = vec![
            ToolSpec {
                name: "read_file".to_string(),
                description: Some("Read a file from disk".to_string()),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"}
                    },
                    "required": ["path"]
                }),
            },
            ToolSpec {
                name: "bash".to_string(),
                description: Some("Run a bash command".to_string()),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"}
                    },
                    "required": ["command"]
                }),
            },
        ];

        let req = ConversationRequest::from_items(vec![ConversationItem::user("Help me")])
            .with_tools(tools);

        let chat_req: ChatCompletionRequest = req.into();
        assert!(chat_req.tools.is_some());
        let tools = chat_req.tools.unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].function.name, "read_file");
        assert_eq!(tools[1].function.name, "bash");
    }

    #[test]
    fn test_conversation_request_with_tools_to_responses_api() {
        let tools = vec![ToolSpec {
            name: "search".to_string(),
            description: Some("Search the codebase".to_string()),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                }
            }),
        }];

        let req =
            ConversationRequest::from_items(vec![ConversationItem::user("Find TODO comments")])
                .with_tools(tools);

        let responses_req: rs::CreateResponse = (&req).into();
        assert!(responses_req.tools.is_some());
        let tools = responses_req.tools.unwrap();
        assert_eq!(tools.len(), 1);

        let rs::Tool::Function(ft) = &tools[0] else {
            panic!("Expected Function tool");
        };
        assert_eq!(ft.name, "search");
        assert_eq!(ft.description, Some("Search the codebase".to_string()));
    }

    #[test]
    fn test_tool_definition_from_tool_spec() {
        let spec = ToolSpec {
            name: "my_tool".to_string(),
            description: Some("Does something".to_string()),
            parameters: serde_json::json!({"type": "object"}),
        };

        let def = ToolDefinition::function(
            spec.name.clone(),
            spec.description.clone(),
            spec.parameters.clone(),
        );

        assert_eq!(def.function.name, "my_tool");
        assert_eq!(def.function.description, Some("Does something".to_string()));
    }

    // ============================================================================
    // ConversationToolChoice Tests
    // ============================================================================

    fn make_test_tool() -> ToolSpec {
        ToolSpec {
            name: "test_tool".to_string(),
            description: Some("A test tool".to_string()),
            parameters: serde_json::json!({}),
        }
    }

    #[test]
    fn test_tool_choice_auto_to_chat_completion() {
        let req = ConversationRequest::from_items(vec![ConversationItem::user("test")])
            .with_tools(vec![make_test_tool()])
            .with_tool_choice(ConversationToolChoice::Auto);

        let chat_req: ChatCompletionRequest = req.into();
        assert!(chat_req.tool_choice.is_some());
        let ToolChoice::Preset(preset) = chat_req.tool_choice.unwrap() else {
            panic!("Expected Preset tool choice");
        };
        assert_eq!(preset, "auto");
    }

    #[test]
    fn test_tool_choice_none_to_chat_completion() {
        let req = ConversationRequest::from_items(vec![ConversationItem::user("test")])
            .with_tools(vec![make_test_tool()])
            .with_tool_choice(ConversationToolChoice::None);

        let chat_req: ChatCompletionRequest = req.into();
        let ToolChoice::Preset(preset) = chat_req.tool_choice.unwrap() else {
            panic!("Expected Preset tool choice");
        };
        assert_eq!(preset, "none");
    }

    #[test]
    fn test_tool_choice_required_to_chat_completion() {
        let req = ConversationRequest::from_items(vec![ConversationItem::user("test")])
            .with_tools(vec![make_test_tool()])
            .with_tool_choice(ConversationToolChoice::Required);

        let chat_req: ChatCompletionRequest = req.into();
        let ToolChoice::Preset(preset) = chat_req.tool_choice.unwrap() else {
            panic!("Expected Preset tool choice");
        };
        assert_eq!(preset, "required");
    }

    #[test]
    fn test_tool_choice_function_to_chat_completion() {
        let req = ConversationRequest::from_items(vec![ConversationItem::user("test")])
            .with_tools(vec![make_test_tool()])
            .with_tool_choice(ConversationToolChoice::Function("read_file".to_string()));

        let chat_req: ChatCompletionRequest = req.into();
        let ToolChoice::Function { function, .. } = chat_req.tool_choice.unwrap() else {
            panic!("Expected Function tool choice");
        };
        assert_eq!(function.name, "read_file");
    }

    #[test]
    fn test_tool_choice_to_responses_api() {
        // Test Auto
        let req = ConversationRequest::from_items(vec![ConversationItem::user("test")])
            .with_tool_choice(ConversationToolChoice::Auto);
        let responses_req: rs::CreateResponse = (&req).into();
        assert_matches!(
            responses_req.tool_choice,
            Some(rs::ToolChoiceParam::Mode(rs::ToolChoiceOptions::Auto))
        );

        // Test Required
        let req = ConversationRequest::from_items(vec![ConversationItem::user("test")])
            .with_tool_choice(ConversationToolChoice::Required);
        let responses_req: rs::CreateResponse = (&req).into();
        assert_matches!(
            responses_req.tool_choice,
            Some(rs::ToolChoiceParam::Mode(rs::ToolChoiceOptions::Required))
        );

        // Test Function
        let req = ConversationRequest::from_items(vec![ConversationItem::user("test")])
            .with_tool_choice(ConversationToolChoice::Function("bash".to_string()));
        let responses_req: rs::CreateResponse = (&req).into();
        let Some(rs::ToolChoiceParam::Function(fc)) = responses_req.tool_choice else {
            panic!("Expected Function tool choice");
        };
        assert_eq!(fc.name, "bash");
    }

    #[test]
    fn test_tool_choice_dropped_when_no_tools_chat_completions() {
        // Chat Completions API rejects tool_choice without tools
        let req = ConversationRequest::from_items(vec![ConversationItem::user("test")])
            .with_tool_choice(ConversationToolChoice::Auto);
        let chat_req: ChatCompletionRequest = req.into();
        assert!(chat_req.tool_choice.is_none());
        assert!(chat_req.tools.is_none());
    }

    // ============================================================================
    // Edge Cases Tests
    // ============================================================================

    #[test]
    fn test_empty_content() {
        // Empty user message
        let user = ConversationItem::user("");
        assert_eq!(user.text_content(), "");

        // Empty assistant message
        let assistant = ConversationItem::assistant("");
        assert_eq!(assistant.text_content(), "");

        // Empty system message
        let system = ConversationItem::system("");
        assert_eq!(system.text_content(), "");
    }

    #[test]
    fn test_empty_tool_calls() {
        let assistant = ConversationItem::assistant_tool_calls(vec![]);
        let ConversationItem::Assistant(a) = assistant else {
            panic!("Expected Assistant item");
        };
        assert!(a.tool_calls.is_empty());
        assert!(a.content.is_empty());
    }

    #[test]
    fn test_user_with_multiple_images() {
        let parts = vec![
            ContentPart::Text {
                text: "Compare these images:".into(),
            },
            ContentPart::Image {
                url: "https://example.com/img1.png".into(),
            },
            ContentPart::Image {
                url: "https://example.com/img2.png".into(),
            },
            ContentPart::Image {
                url: "data:image/png;base64,iVBORw0KGgo=".into(),
            },
        ];

        let user = ConversationItem::user_with_parts(parts);

        // Convert to ChatRequestMessage
        let chat_msg = conversation_item_to_chat_message(user);
        let blocks = chat_msg.content.blocks();
        assert_eq!(blocks.len(), 4);
        assert_matches!(&blocks[0], ChatContentBlock::Text { text } if text == "Compare these images:");
        assert_matches!(&blocks[1], ChatContentBlock::ImageUrl { .. });
        assert_matches!(&blocks[2], ChatContentBlock::ImageUrl { .. });
        assert_matches!(&blocks[3], ChatContentBlock::ImageUrl { .. });
    }

    #[test]
    fn test_user_with_only_image() {
        let parts = vec![ContentPart::Image {
            url: "https://example.com/image.png".into(),
        }];

        let user = ConversationItem::user_with_parts(parts);
        assert_eq!(user.text_content(), ""); // No text content
    }

    #[test]
    fn test_special_characters_in_content() {
        let special_text =
            "Hello! 🎉 Here's some <xml>content</xml> & \"quotes\" and 'apostrophes'";
        let user = ConversationItem::user(special_text);

        let chat_msg = conversation_item_to_chat_message(user);
        assert_eq!(chat_msg.text_content(), special_text);
    }

    #[test]
    fn test_json_in_tool_arguments() {
        let complex_args =
            r#"{"nested": {"key": "value", "array": [1, 2, 3]}, "special": "a\"b\\c"}"#;
        let tool_call = ToolCall {
            id: "call_1".into(),
            name: "complex_tool".to_string(),
            arguments: complex_args.into(),
            thought_signature: None,
        };

        let item = ConversationItem::assistant_tool_calls(vec![tool_call]);
        let chat_msg = conversation_item_to_chat_message(item);
        assert_eq!(chat_msg.tool_calls[0].function.arguments, complex_args);
    }

    /// Regression test for the kimi-k2.5 / OpenRouter 400 bug.
    ///
    /// When a model emits malformed JSON in tool-call arguments (e.g. a missing
    /// opening `"` before a key), the next request that includes that assistant
    /// message in its history must NOT forward the broken string verbatim.
    /// OpenRouter validates `function.arguments` as JSON before forwarding to
    /// the upstream model, and returns `400 unexpected character: line 1 column
    /// 81 (char 80)` — breaking all subsequent retries.
    ///
    /// The fix: replace invalid arguments with `"{}"` at the
    /// `ConversationItem → ChatRequestMessage` boundary.
    #[test]
    fn test_malformed_tool_arguments_sanitized_to_empty_object_in_chat_request() {
        // Exactly the broken string from the real incident:
        // missing `"` before `new_string` → JSON parse fails at char 80.
        let bad_args = r#"{"file_path": "/testbed/cxx_polynomial/include/emsr/remez.h", "old_string": "", new_string": "x"}"#;
        assert!(
            serde_json::from_str::<serde_json::Value>(bad_args).is_err(),
            "pre-condition: bad_args must be invalid JSON"
        );

        let tool_call = ToolCall {
            id: "functions.search_replace:10".into(),
            name: "search_replace".to_string(),
            arguments: bad_args.into(),
            thought_signature: None,
        };

        let item = ConversationItem::assistant_tool_calls(vec![tool_call]);
        let chat_msg = conversation_item_to_chat_message(item);

        // Arguments must be replaced with valid JSON.
        let sanitized = &chat_msg.tool_calls[0].function.arguments;
        assert_eq!(
            sanitized, "{}",
            "malformed arguments must be replaced with {{}}"
        );
        assert!(
            serde_json::from_str::<serde_json::Value>(sanitized).is_ok(),
            "sanitized arguments must be valid JSON"
        );
    }

    /// Valid tool-call arguments must pass through unchanged.
    #[test]
    fn test_valid_tool_arguments_pass_through_unchanged_in_chat_request() {
        let valid_args = r#"{"file_path": "/foo.rs", "old_string": "a", "new_string": "b"}"#;
        let tool_call = ToolCall {
            id: "call_1".into(),
            name: "search_replace".to_string(),
            arguments: valid_args.into(),
            thought_signature: None,
        };

        let item = ConversationItem::assistant_tool_calls(vec![tool_call]);
        let chat_msg = conversation_item_to_chat_message(item);
        assert_eq!(
            chat_msg.tool_calls[0].function.arguments, valid_args,
            "valid arguments must not be modified"
        );
    }

    /// Same sanitization must apply on the Responses API path.
    #[test]
    fn test_malformed_tool_arguments_sanitized_in_responses_api() {
        let bad_args = r#"{"file_path": "/testbed/cxx_polynomial/include/emsr/remez.h", "old_string": "", new_string": "x"}"#;

        let tool_call = ToolCall {
            id: "call_bad".into(),
            name: "search_replace".to_string(),
            arguments: bad_args.into(),
            thought_signature: None,
        };

        let item = ConversationItem::assistant_tool_calls(vec![tool_call]);
        let req = ConversationRequest {
            items: vec![item],
            ..Default::default()
        };

        let rs_req: crate::rs::CreateResponse = (&req).into();

        // The FunctionCall input item must carry sanitized arguments.
        let crate::rs::InputParam::Items(items) = rs_req.input else {
            panic!("Expected InputParam::Items");
        };
        let fc_args = items.iter().find_map(|inp| {
            if let crate::rs::InputItem::Item(crate::rs::Item::FunctionCall(fc)) = inp {
                Some(fc.arguments.clone())
            } else {
                None
            }
        });

        let fc_args = fc_args.expect("should find a FunctionCall input item");
        assert_eq!(
            fc_args, "{}",
            "malformed arguments must be replaced with {{}} in Responses API path"
        );
    }

    /// Build a minimal `ConversationRequest` for messages-API tests.
    fn messages_test_request(
        reasoning_effort: Option<crate::ReasoningEffort>,
    ) -> ConversationRequest {
        ConversationRequest {
            items: vec![ConversationItem::user("Hello")],
            model: Some("test-model".to_string()),
            reasoning_effort,
            ..Default::default()
        }
    }

    #[test]
    fn test_messages_request_wire_format_for_supported_variants() {
        for (variant, expected) in [
            (crate::ReasoningEffort::Low, "low"),
            (crate::ReasoningEffort::Medium, "medium"),
            (crate::ReasoningEffort::High, "high"),
            (crate::ReasoningEffort::Xhigh, "max"),
            (crate::ReasoningEffort::Max, "max"),
            (crate::ReasoningEffort::Ultra, "max"),
        ] {
            let req = messages_test_request(Some(variant));
            let msgs = build_messages_request(&req);
            let json = serde_json::to_value(&msgs).unwrap();
            assert_eq!(
                json.pointer("/output_config/effort")
                    .and_then(|v| v.as_str()),
                Some(expected),
                "{variant:?} should map to output_config.effort={expected:?}; got: {json:#}",
            );
            assert_eq!(
                json.pointer("/thinking/type").and_then(|v| v.as_str()),
                Some("adaptive"),
                "{variant:?} should auto-pair thinking.type=adaptive; got: {json:#}",
            );
        }
    }

    #[test]
    fn test_messages_request_omits_output_config_when_no_supported_effort() {
        let none_or_unsupported = [
            None,
            Some(crate::ReasoningEffort::None),
            Some(crate::ReasoningEffort::Minimal),
        ];
        for input in none_or_unsupported {
            let req = messages_test_request(input);
            let msgs = build_messages_request(&req);
            assert!(
                msgs.output_config.is_none(),
                "input {input:?} must not produce output_config",
            );
            assert!(
                msgs.thinking.is_none(),
                "input {input:?} must not auto-pair thinking",
            );
        }
    }

    #[test]
    fn test_chat_completion_request_carries_reasoning_effort_top_level() {
        for (variant, expected) in [
            (crate::ReasoningEffort::None, "none"),
            (crate::ReasoningEffort::Minimal, "minimal"),
            (crate::ReasoningEffort::Low, "low"),
            (crate::ReasoningEffort::Medium, "medium"),
            (crate::ReasoningEffort::High, "high"),
            (crate::ReasoningEffort::Xhigh, "xhigh"),
            (crate::ReasoningEffort::Max, "max"),
            (crate::ReasoningEffort::Ultra, "ultra"),
        ] {
            let req = ConversationRequest::from_items(vec![ConversationItem::user("hi")])
                .with_model("test");
            let req = ConversationRequest {
                reasoning_effort: Some(variant),
                ..req
            };
            let chat: ChatCompletionRequest = req.into();
            let json = serde_json::to_value(&chat).unwrap();
            assert_eq!(
                json.pointer("/reasoning_effort").and_then(|v| v.as_str()),
                Some(expected),
                "{variant:?} should serialize as top-level reasoning_effort={expected:?}; got: {json:#}",
            );
        }
    }

    /// OpenAI rejects `null` for this field on some models, so it must be omitted.
    #[test]
    fn test_chat_completion_request_omits_reasoning_effort_when_unset() {
        let req =
            ConversationRequest::from_items(vec![ConversationItem::user("hi")]).with_model("test");
        let chat: ChatCompletionRequest = req.into();
        let json = serde_json::to_value(&chat).unwrap();
        assert!(
            json.get("reasoning_effort").is_none(),
            "reasoning_effort must be absent when unset; got: {json:#}",
        );
    }

    #[test]
    fn test_responses_request_carries_reasoning_effort_nested() {
        for (variant, expected) in [
            (crate::ReasoningEffort::None, "none"),
            (crate::ReasoningEffort::Minimal, "minimal"),
            (crate::ReasoningEffort::Low, "low"),
            (crate::ReasoningEffort::Medium, "medium"),
            (crate::ReasoningEffort::High, "high"),
            (crate::ReasoningEffort::Xhigh, "xhigh"),
            // The Responses typed layer models no Ultra variant, and the fork
            // maps Max/Ultra onto `xhigh` here. The sampler retains the local
            // selection on CreateResponseWrapper and patches the Codex request
            // JSON with the true effort immediately before transport.
            (crate::ReasoningEffort::Max, "xhigh"),
            (crate::ReasoningEffort::Ultra, "xhigh"),
        ] {
            let req = ConversationRequest {
                reasoning_effort: Some(variant),
                ..ConversationRequest::from_items(vec![ConversationItem::user("hi")])
                    .with_model("test")
            };
            let resp: crate::rs::CreateResponse = (&req).into();
            let json = serde_json::to_value(&resp).unwrap();
            assert_eq!(
                json.pointer("/reasoning/effort").and_then(|v| v.as_str()),
                Some(expected),
                "{variant:?} should serialize as reasoning.effort={expected:?}; got: {json:#}",
            );
        }
    }

    #[test]
    fn test_responses_request_omits_effort_when_unset() {
        let req =
            ConversationRequest::from_items(vec![ConversationItem::user("hi")]).with_model("test");
        let resp: crate::rs::CreateResponse = (&req).into();
        let json = serde_json::to_value(&resp).unwrap();
        assert!(
            json.pointer("/reasoning/effort").is_none(),
            "reasoning.effort must be absent when unset; got: {json:#}",
        );
    }

    /// Some Messages API backends omit thinking content unless
    /// `display: "summarized"` is set. `build_messages_request` must include
    /// the field whenever reasoning_effort is set.
    #[test]
    fn test_messages_request_thinking_carries_summarized_display() {
        let req = ConversationRequest {
            reasoning_effort: Some(crate::ReasoningEffort::High),
            ..ConversationRequest::from_items(vec![ConversationItem::user("hi")])
                .with_model("messages-compatible-model")
        };
        let msg = build_messages_request(&req);
        let json = serde_json::to_value(&msg).unwrap();
        assert_eq!(
            json.pointer("/thinking/type").and_then(|v| v.as_str()),
            Some("adaptive"),
            "thinking.type should be 'adaptive'; got: {json:#}",
        );
        assert_eq!(
            json.pointer("/thinking/display").and_then(|v| v.as_str()),
            Some("summarized"),
            "thinking.display must be 'summarized' so 4.7+ surfaces thinking content; got: {json:#}",
        );
    }

    /// When reasoning_effort is unset, thinking is omitted entirely so the wire stays
    /// clean for older servers that don't recognize the field.
    #[test]
    fn test_messages_request_omits_thinking_when_effort_unset() {
        let req = ConversationRequest::from_items(vec![ConversationItem::user("hi")])
            .with_model("messages-compatible-model");
        let msg = build_messages_request(&req);
        let json = serde_json::to_value(&msg).unwrap();
        assert!(
            json.get("thinking").is_none()
                || json
                    .pointer("/thinking")
                    .map(|v| v.is_null())
                    .unwrap_or(false),
            "thinking must be absent when reasoning_effort is unset; got: {json:#}",
        );
        assert!(
            json.get("output_config").is_none()
                || json
                    .pointer("/output_config")
                    .map(|v| v.is_null())
                    .unwrap_or(false),
            "output_config must be absent when reasoning_effort is unset; got: {json:#}",
        );
    }

    fn count_cache_control(value: &serde_json::Value) -> usize {
        match value {
            serde_json::Value::Object(map) => {
                usize::from(map.contains_key("cache_control"))
                    + map.values().map(count_cache_control).sum::<usize>()
            }
            serde_json::Value::Array(items) => items.iter().map(count_cache_control).sum(),
            _ => 0,
        }
    }

    fn marker_on_last_block(message: &serde_json::Value) -> Option<&str> {
        message
            .get("content")?
            .as_array()?
            .last()?
            .pointer("/cache_control/type")?
            .as_str()
    }

    fn agent_turn(n: usize) -> Vec<ConversationItem> {
        let id = format!("call_{n}");
        vec![
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: id.as_str().into(),
                name: "read_file".to_string(),
                arguments: r#"{"path": "src/main.rs"}"#.into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result(id, "fn main() {}"),
        ]
    }

    fn agent_request(turns: usize) -> serde_json::Value {
        let mut items = vec![
            ConversationItem::system("You are a helpful assistant."),
            ConversationItem::user("Fix the bug"),
        ];
        for n in 0..turns {
            items.extend(agent_turn(n));
        }
        serde_json::to_value(build_messages_request(
            &ConversationRequest::from_items(items).with_model("messages-compatible-model"),
        ))
        .unwrap()
    }

    #[test]
    fn test_messages_request_cache_breakpoint_placement() {
        let json = agent_request(2);
        let messages = json["messages"].as_array().unwrap();

        assert_eq!(
            json.pointer("/system/0/cache_control/type")
                .and_then(|v| v.as_str()),
            Some("ephemeral"),
            "{json:#}",
        );
        assert_eq!(
            marker_on_last_block(messages.last().unwrap()),
            Some("ephemeral"),
            "tip: {json:#}"
        );
        assert_eq!(
            messages.last().unwrap()["content"]
                .as_array()
                .and_then(|b| b.last())
                .and_then(|b| b["type"].as_str()),
            Some("tool_result"),
        );

        let previous_user = messages[..messages.len() - 1]
            .iter()
            .rposition(|m| m["role"] == "user")
            .unwrap();
        assert_eq!(
            marker_on_last_block(&messages[previous_user]),
            Some("ephemeral"),
            "previous turn's tip: {json:#}",
        );
        assert_eq!(count_cache_control(&json), 3, "{json:#}");
    }

    #[test]
    fn test_messages_request_previous_tip_skips_a_trailing_user_run() {
        let mut items = vec![
            ConversationItem::system("You are a helpful assistant."),
            ConversationItem::user("Fix the bug"),
        ];
        items.extend(agent_turn(0));
        items.extend(agent_turn(1));
        // The shape after a parallel batch: tool results, then followups.
        items.push(ConversationItem::user("[Image content]"));
        items.push(ConversationItem::user("<system-reminder>"));

        let json = serde_json::to_value(build_messages_request(
            &ConversationRequest::from_items(items).with_model("messages-compatible-model"),
        ))
        .unwrap();
        let messages = json["messages"].as_array().unwrap();

        let marked: Vec<usize> = (0..messages.len())
            .filter(|&i| marker_on_last_block(&messages[i]).is_some())
            .collect();
        let last_assistant = messages
            .iter()
            .rposition(|m| m["role"] == "assistant")
            .unwrap();
        assert_eq!(marked.len(), 2, "tip and previous tip only: {json:#}");
        assert_eq!(marked[1], messages.len() - 1, "tip: {json:#}");
        assert!(
            marked[0] < last_assistant,
            "the previous tip must sit before the last assistant turn, not inside \
             the trailing user run; got {marked:?} in {json:#}",
        );
    }

    #[test]
    fn test_messages_request_cache_breakpoint_marks_an_image_tip() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("You are a helpful assistant."),
            ConversationItem::User(UserItem {
                content: vec![
                    ContentPart::Text {
                        text: "what is in this screenshot".into(),
                    },
                    ContentPart::Image {
                        url: "data:image/png;base64,iVBOR".into(),
                    },
                ],
                ..Default::default()
            }),
        ])
        .with_model("messages-compatible-model");

        let json = serde_json::to_value(build_messages_request(&req)).unwrap();
        let blocks = json["messages"][0]["content"].as_array().unwrap();

        assert_eq!(blocks.last().unwrap()["type"].as_str(), Some("image"));
        assert_eq!(
            marker_on_last_block(&json["messages"][0]),
            Some("ephemeral"),
            "{json:#}",
        );
        assert!(blocks[0].get("cache_control").is_none(), "{json:#}");
    }

    #[test]
    fn test_messages_request_cache_breakpoint_skips_thinking() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::user("Fix the bug"),
            ConversationItem::Reasoning(synthesized_reasoning_item("weighing options")),
            ConversationItem::assistant("Fixed it."),
        ])
        .with_model("messages-compatible-model");

        let json = serde_json::to_value(build_messages_request(&req)).unwrap();
        let blocks = json["messages"][1]["content"].as_array().unwrap();

        let thinking = blocks
            .iter()
            .find(|b| b["type"] == "thinking")
            .expect("reasoning should emit a thinking block");
        assert!(thinking.get("cache_control").is_none(), "{json:#}");
        assert_eq!(
            marker_on_last_block(&json["messages"][1]),
            Some("ephemeral"),
            "{json:#}",
        );
    }

    /// Regression: /btw side questions snapshot the conversation (which may
    /// include thinking blocks from prior turns) but fire without
    /// reasoning_effort.  If the caller forgets to strip reasoning from items,
    /// `build_messages_request` emits `ContentBlock::Thinking` blocks inside
    /// messages while setting top-level `thinking: null` — the Messages API
    /// rejects this with a 400.  Verify that stripped reasoning produces a
    /// valid request with no thinking blocks in messages.
    #[test]
    fn test_btw_stripped_reasoning_produces_no_thinking_blocks() {
        // Simulate a conversation where the model responded with thinking.
        let with_reasoning = ConversationItem::Assistant(AssistantItem {
            content: "Here is the answer.".into(),
            tool_calls: vec![],
            model_id: Some("messages-compatible-model".into()),
            model_fingerprint: None,
            reasoning_effort: None,
        });

        // Reasoning now lives as a sibling `ConversationItem::Reasoning`,
        // so "stripping reasoning" means filtering those siblings out — see
        // `strip_reasoning_blocks` in xai-chat-state. Here the assistant
        // never had a sibling Reasoning, so the strip is a no-op.
        let stripped = with_reasoning;

        let req = ConversationRequest::from_items(vec![
            ConversationItem::user("hello"),
            stripped,
            ConversationItem::user("btw what is X?"),
        ]);

        let msg = build_messages_request(&req);
        let json = serde_json::to_value(&msg).unwrap();

        // No thinking blocks should appear in any message.
        let messages = json.get("messages").unwrap().as_array().unwrap();
        for (i, m) in messages.iter().enumerate() {
            if let Some(content) = m.get("content").and_then(|c| c.as_array()) {
                for block in content {
                    assert_ne!(
                        block.get("type").and_then(|t| t.as_str()),
                        Some("thinking"),
                        "message[{i}] must not contain thinking blocks after stripping reasoning",
                    );
                }
            }
        }

        // Top-level thinking must also be absent.
        assert!(
            json.get("thinking").is_none()
                || json
                    .pointer("/thinking")
                    .map(|v| v.is_null())
                    .unwrap_or(false),
            "top-level thinking must be absent; got: {json:#}",
        );
    }

    /// Regression: /btw snapshots the conversation mid-turn. If the last
    /// assistant message has tool_calls without matching tool_results, the
    /// Anthropic Messages API rejects with "tool_use ids were found without
    /// tool_result blocks". The shell truncates trailing incomplete
    /// assistant+tool_result runs before building the request. This test
    /// validates the truncation pattern.
    #[test]
    fn test_btw_mid_turn_truncation_removes_trailing_tool_use() {
        // Simulate a conversation that was snapshotted mid-turn: the last
        // assistant made a tool call that hasn't been answered yet.
        let mut items = vec![
            ConversationItem::system("You are a helpful assistant."),
            ConversationItem::user("Fix the bug"),
            ConversationItem::assistant("I'll look at the code."),
            // Completed tool call pair:
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_1".into(),
                name: "read_file".to_string(),
                arguments: r#"{"path": "src/main.rs"}"#.into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_1", "fn main() {}"),
            ConversationItem::assistant("I see the issue. Let me fix it."),
            // Mid-turn: tool call with NO tool_result yet
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_2".into(),
                name: "search_replace".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
        ];

        // Apply the same truncation pattern as handle_side_question.
        while let Some(last) = items.last() {
            match last {
                ConversationItem::Assistant(a) if !a.tool_calls.is_empty() => {
                    items.pop();
                }
                ConversationItem::ToolResult(_) => {
                    items.pop();
                }
                _ => break,
            }
        }

        // Add the btw user question.
        items.push(ConversationItem::user("btw what is X?"));

        let msg = build_messages_request(&ConversationRequest::from_items(items.clone()));
        let json = serde_json::to_value(&msg).unwrap();
        let messages = json.get("messages").unwrap().as_array().unwrap();

        // The last message before the btw question should be a plain
        // assistant text (not a tool_use), so the request is valid.
        // Messages: user("Fix the bug"), asst("I'll look"), asst(tool_use call_1),
        //           user(tool_result call_1), asst("I see the issue"),
        //           user("btw what is X?")
        // The orphaned call_2 assistant must be gone.
        let last_assistant = messages
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
            .unwrap();
        if let Some(content) = last_assistant.get("content").and_then(|c| c.as_array()) {
            for block in content {
                assert_ne!(
                    block.get("type").and_then(|t| t.as_str()),
                    Some("tool_use"),
                    "last assistant must not have unanswered tool_use blocks",
                );
            }
        }

        // Verify the original complete pair (call_1) survived.
        // system + user + asst_text + asst(call_1) + tool_result(call_1) + asst_text + user(btw) = 7
        assert_eq!(items.len(), 7);
    }

    /// Same truncation pattern should also strip trailing ToolResult items
    /// that appear without their owning assistant (edge case from partial
    /// conversation state).
    #[test]
    fn test_btw_mid_turn_truncation_strips_partial_tool_result_run() {
        let mut items = vec![
            ConversationItem::user("hello"),
            ConversationItem::assistant("I'll search."),
            ConversationItem::assistant_tool_calls(vec![
                ToolCall {
                    id: "call_A".into(),
                    name: "grep".to_string(),
                    arguments: "{}".into(),
                    thought_signature: None,
                },
                ToolCall {
                    id: "call_B".into(),
                    name: "read_file".to_string(),
                    arguments: "{}".into(),
                    thought_signature: None,
                },
            ]),
            // Only one of two tool results arrived
            ConversationItem::tool_result("call_A", "match found"),
        ];

        while let Some(last) = items.last() {
            match last {
                ConversationItem::Assistant(a) if !a.tool_calls.is_empty() => {
                    items.pop();
                }
                ConversationItem::ToolResult(_) => {
                    items.pop();
                }
                _ => break,
            }
        }

        // The trailing tool_result and the assistant with tool_calls should
        // both be removed, leaving just user + assistant text.
        assert_eq!(items.len(), 2);
        assert!(matches!(items[0], ConversationItem::User(_)));
        assert!(matches!(items[1], ConversationItem::Assistant(_)));
    }

    /// Helper: simulate the btw truncation + strip_reasoning pattern from
    /// handle_side_question. Returns items ready for request construction.
    fn btw_prepare_items(mut items: Vec<ConversationItem>) -> Vec<ConversationItem> {
        // Strip reasoning (same as strip_reasoning_blocks): filter out
        // sibling Reasoning items entirely.
        items.retain(|item| !matches!(item, ConversationItem::Reasoning(_)));
        // Truncate trailing incomplete tool runs.
        while let Some(last) = items.last() {
            match last {
                ConversationItem::Assistant(a) if !a.tool_calls.is_empty() => {
                    items.pop();
                }
                ConversationItem::ToolResult(_) => {
                    items.pop();
                }
                _ => break,
            }
        }
        items.push(ConversationItem::user("btw what is X?"));
        items
    }

    /// Build a mid-turn conversation that exercises both bug paths:
    /// thinking blocks + trailing orphaned tool_use.
    fn btw_mid_turn_conversation() -> Vec<ConversationItem> {
        vec![
            ConversationItem::system("You are helpful."),
            ConversationItem::user("Fix the bug"),
            // Completed turn with thinking
            ConversationItem::Assistant(AssistantItem {
                content: "I'll look at the code.".into(),
                tool_calls: vec![],
                model_id: Some("messages-compatible-model".into()),
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            // Completed tool pair
            ConversationItem::Assistant(AssistantItem {
                content: String::new().into(),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "read_file".to_string(),
                    arguments: r#"{"path":"src/main.rs"}"#.into(),
                    thought_signature: None,
                }],
                model_id: Some("messages-compatible-model".into()),
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            ConversationItem::tool_result("call_1", "fn main() {}"),
            ConversationItem::Assistant(AssistantItem {
                content: "I see the issue.".into(),
                tool_calls: vec![],
                model_id: Some("messages-compatible-model".into()),
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            // Mid-turn: orphaned tool_use (no result yet)
            ConversationItem::Assistant(AssistantItem {
                content: String::new().into(),
                tool_calls: vec![ToolCall {
                    id: "call_2".into(),
                    name: "search_replace".to_string(),
                    arguments: "{}".into(),
                    thought_signature: None,
                }],
                model_id: Some("messages-compatible-model".into()),
                model_fingerprint: None,
                reasoning_effort: None,
            }),
        ]
    }

    /// Validate the btw truncation + strip produces a valid Anthropic
    /// Messages API request: no thinking blocks, no orphaned tool_use,
    /// temperature omitted.
    #[test]
    fn test_btw_cross_api_messages_no_regressions() {
        let items = btw_prepare_items(btw_mid_turn_conversation());
        let req = ConversationRequest::from_items(items);
        let msg = build_messages_request(&req);
        let json = serde_json::to_value(&msg).unwrap();

        let messages = json.get("messages").unwrap().as_array().unwrap();

        // No thinking blocks anywhere.
        for (i, m) in messages.iter().enumerate() {
            if let Some(content) = m.get("content").and_then(|c| c.as_array()) {
                for block in content {
                    assert_ne!(
                        block.get("type").and_then(|t| t.as_str()),
                        Some("thinking"),
                        "messages[{i}] must not contain thinking blocks",
                    );
                }
            }
        }

        // Last assistant message must not have unanswered tool_use.
        let last_assistant = messages
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
            .expect("should have an assistant message");
        if let Some(content) = last_assistant.get("content").and_then(|c| c.as_array()) {
            for block in content {
                assert_ne!(
                    block.get("type").and_then(|t| t.as_str()),
                    Some("tool_use"),
                    "last assistant in btw request must not have unanswered tool_use",
                );
            }
        }

        // Top-level thinking must be absent (no reasoning_effort set).
        assert!(
            json.get("thinking").is_none()
                || json.pointer("/thinking").is_some_and(|v| v.is_null()),
            "top-level thinking must be absent; got: {json:#}",
        );

        // Temperature must be absent (not hardcoded).
        assert!(
            json.get("temperature").is_none()
                || json.pointer("/temperature").is_some_and(|v| v.is_null()),
            "temperature must be absent so proxy defaults can apply; got: {json:#}",
        );

        // The completed tool pair (call_1) must survive.
        let has_tool_use_call_1 = messages.iter().any(|m| {
            m.get("content")
                .and_then(|c| c.as_array())
                .is_some_and(|blocks| {
                    blocks.iter().any(|b| {
                        b.get("type").and_then(|t| t.as_str()) == Some("tool_use")
                            && b.get("id").and_then(|id| id.as_str()) == Some("call_1")
                    })
                })
        });
        assert!(
            has_tool_use_call_1,
            "completed tool_use call_1 must survive"
        );

        let has_tool_result_call_1 = messages.iter().any(|m| {
            m.get("content")
                .and_then(|c| c.as_array())
                .is_some_and(|blocks| {
                    blocks.iter().any(|b| {
                        b.get("type").and_then(|t| t.as_str()) == Some("tool_result")
                            && b.get("tool_use_id").and_then(|id| id.as_str()) == Some("call_1")
                    })
                })
        });
        assert!(
            has_tool_result_call_1,
            "completed tool_result for call_1 must survive"
        );
    }

    /// Validate the btw truncation + strip produces a valid Chat Completions
    /// API request: no orphaned tool_calls, temperature omitted.
    #[test]
    fn test_btw_cross_api_chat_completions_no_regressions() {
        let items = btw_prepare_items(btw_mid_turn_conversation());
        let req = ConversationRequest::from_items(items);
        let chat: ChatCompletionRequest = req.into();
        let json = serde_json::to_value(&chat).unwrap();

        let messages = json.get("messages").unwrap().as_array().unwrap();

        // Last assistant must not have orphaned tool_calls.
        let last_assistant = messages
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
            .expect("should have an assistant message");
        let has_tool_calls = last_assistant
            .get("tool_calls")
            .and_then(|tc| tc.as_array())
            .is_some_and(|a| !a.is_empty());
        // If the last assistant has tool_calls, there must be a tool message after it.
        if has_tool_calls {
            let last_asst_idx = messages
                .iter()
                .rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
                .unwrap();
            let has_following_tool = messages[last_asst_idx + 1..]
                .iter()
                .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("tool"));
            assert!(
                has_following_tool,
                "last assistant with tool_calls must have a following tool message"
            );
        }

        // Temperature must be absent.
        assert!(
            json.get("temperature").is_none()
                || json.pointer("/temperature").is_some_and(|v| v.is_null()),
            "temperature must be absent; got: {json:#}",
        );

        // The completed tool pair (call_1) must survive.
        let has_call_1 = messages.iter().any(|m| {
            m.get("tool_calls")
                .and_then(|tc| tc.as_array())
                .is_some_and(|calls| {
                    calls
                        .iter()
                        .any(|c| c.get("id").and_then(|id| id.as_str()) == Some("call_1"))
                })
        });
        assert!(has_call_1, "completed tool_call call_1 must survive");

        let has_tool_result_1 = messages.iter().any(|m| {
            m.get("role").and_then(|r| r.as_str()) == Some("tool")
                && m.get("tool_call_id").and_then(|id| id.as_str()) == Some("call_1")
        });
        assert!(
            has_tool_result_1,
            "completed tool result for call_1 must survive"
        );
    }

    /// Validate the btw truncation + strip produces a valid Responses API
    /// request: no orphaned function_call, temperature omitted, reasoning
    /// stripped.
    #[test]
    fn test_btw_cross_api_responses_no_regressions() {
        let items = btw_prepare_items(btw_mid_turn_conversation());
        let req = ConversationRequest::from_items(items);
        let resp: rs::CreateResponse = (&req).into();
        let json = serde_json::to_value(&resp).unwrap();

        let rs::InputParam::Items(input_items) = &resp.input else {
            panic!("Expected InputParam::Items");
        };

        // Count FunctionCall and FunctionCallOutput items.
        let function_calls: Vec<_> = input_items
            .iter()
            .filter_map(|item| {
                if let rs::InputItem::Item(rs::Item::FunctionCall(fc)) = item {
                    Some(fc.call_id.clone())
                } else {
                    None
                }
            })
            .collect();
        let function_outputs: Vec<_> = input_items
            .iter()
            .filter_map(|item| {
                if let rs::InputItem::Item(rs::Item::FunctionCallOutput(fco)) = item {
                    Some(fco.call_id.clone())
                } else {
                    None
                }
            })
            .collect();

        // call_1 must be present as both FunctionCall and FunctionCallOutput.
        assert!(
            function_calls.contains(&"call_1".to_string()),
            "completed FunctionCall call_1 must survive; got calls: {function_calls:?}"
        );
        assert!(
            function_outputs.contains(&"call_1".to_string()),
            "completed FunctionCallOutput call_1 must survive; got outputs: {function_outputs:?}"
        );

        // Orphaned call_2 must NOT be present.
        assert!(
            !function_calls.contains(&"call_2".to_string()),
            "orphaned FunctionCall call_2 must be removed"
        );

        // No Reasoning items (reasoning was stripped).
        let has_reasoning = input_items
            .iter()
            .any(|item| matches!(item, rs::InputItem::Item(rs::Item::Reasoning(_))));
        assert!(!has_reasoning, "reasoning items must be stripped");

        // Temperature must be absent.
        assert!(
            json.get("temperature").is_none()
                || json.pointer("/temperature").is_some_and(|v| v.is_null()),
            "temperature must be absent; got: {json:#}",
        );
    }

    /// truncate_bytes must not panic on a multi-byte char boundary.
    #[test]
    fn test_truncate_bytes_non_ascii() {
        // "路径" is 6 bytes (2 CJK chars × 3 bytes each).
        // Truncating at 4 would land inside the second char — must walk back to 3.
        let s = "路径";
        assert_eq!(s.len(), 6);
        assert_eq!(truncate_bytes(s, 4), "路"); // only 3 bytes fit
        assert_eq!(truncate_bytes(s, 3), "路"); // exact boundary
        assert_eq!(truncate_bytes(s, 6), s); // full string
        assert_eq!(truncate_bytes(s, 100), s); // larger than string
        assert_eq!(truncate_bytes(s, 0), ""); // zero

        // Emoji (4-byte): truncating at 5 must back up to 4.
        let e = "🎉!";
        assert_eq!(e.len(), 5); // 4 + 1
        assert_eq!(truncate_bytes(e, 5), "🎉!");
        assert_eq!(truncate_bytes(e, 4), "🎉");
        assert_eq!(truncate_bytes(e, 3), ""); // 3 < 4, walks back to 0
    }

    /// sanitize_tool_arguments must not panic when arguments contain non-ASCII
    /// and the 200-byte preview boundary falls mid-char.
    #[test]
    fn test_sanitize_non_ascii_args_preview_does_not_panic() {
        // Build a string where the 200-byte boundary lands inside a CJK char.
        // Each '文' is 3 bytes → 67 × 3 = 201 bytes; byte 200 is inside the 67th char.
        let filler = "文".repeat(70); // > 200 bytes
        let bad_args = format!("{{\"old_string\": \"{filler}\"}}");
        // The outer JSON is valid but contains non-ASCII; force the warning path
        // by making the JSON invalid.
        let malformed = format!("{{\"old_string\": \"{filler}\" missing_key}}");

        let tool_call = ToolCall {
            id: "call_1".into(),
            name: "search_replace".to_string(),
            arguments: malformed.clone().into(),
            thought_signature: None,
        };
        // Must not panic.
        let item = ConversationItem::assistant_tool_calls(vec![tool_call]);
        let chat_msg = conversation_item_to_chat_message(item);
        assert_eq!(
            chat_msg.tool_calls[0].function.arguments, "{}",
            "malformed non-ASCII arguments must be sanitized to {{}}"
        );
        // Also confirm valid non-ASCII passes through unchanged.
        let tool_call_valid = ToolCall {
            id: "call_2".into(),
            name: "search_replace".to_string(),
            arguments: bad_args.clone().into(),
            thought_signature: None,
        };
        let item_valid = ConversationItem::assistant_tool_calls(vec![tool_call_valid]);
        let chat_msg_valid = conversation_item_to_chat_message(item_valid);
        assert_eq!(
            chat_msg_valid.tool_calls[0].function.arguments, bad_args,
            "valid non-ASCII arguments must pass through unchanged"
        );
    }

    #[test]
    fn test_large_tool_result() {
        let large_output = "x".repeat(100_000); // 100KB of output
        let tool_result = ConversationItem::tool_result("call_1", &large_output);

        let chat_msg = conversation_item_to_chat_message(tool_result);
        assert_eq!(chat_msg.text_content().len(), 100_000);
    }

    // ============================================================================
    // conversation_truncate_for_prompt Tests
    // ============================================================================

    #[test]
    fn test_truncate_for_prompt_basic() {
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("User 1"), // prompt 0
            ConversationItem::assistant("Asst 1"),
            ConversationItem::user("User 2"), // prompt 1
            ConversationItem::assistant("Asst 2"),
            ConversationItem::user("User 3"), // prompt 2
        ];

        // Keep up to and including prompt 0 (first user message)
        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 3);

        // Keep up to and including prompt 1
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 5);

        // Keep up to and including prompt 2 (all messages)
        assert_eq!(conversation_truncate_for_prompt(&conversation, 2), 6);
    }

    #[test]
    fn test_truncate_for_prompt_with_tool_calls() {
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("User 1"), // prompt 0
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_1".into(),
                name: "bash".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_1", "result"),
            ConversationItem::assistant("Done"),
            ConversationItem::user("User 2"), // prompt 1
        ];

        // Keep up to prompt 0
        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 5);

        // Keep up to prompt 1 (all)
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 6);
    }

    #[test]
    fn test_truncate_for_prompt_empty() {
        let conversation: Vec<ConversationItem> = vec![];
        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 0);
    }

    #[test]
    fn test_truncate_for_prompt_no_user_messages() {
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::assistant("Asst"),
        ];

        // No user messages, so target_prompt_index 0 keeps everything
        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 2);
    }

    #[test]
    fn test_truncate_for_prompt_skips_interspersed_system_reminders() {
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("User 1"),
            ConversationItem::assistant("Asst 1"),
            ConversationItem::system_reminder("<system-reminder>skill update</system-reminder>"),
            ConversationItem::user("User 2"),
            ConversationItem::assistant("Asst 2"),
            ConversationItem::system_reminder("<system-reminder>plan reminder</system-reminder>"),
            ConversationItem::user("User 3"),
        ];

        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 4);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 7);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 2), 8);
    }

    #[test]
    fn test_truncate_for_prompt_skips_auto_continue() {
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("User 1"),
            ConversationItem::assistant("Asst 1"),
            ConversationItem::auto_continue("Continue working on the task"),
            ConversationItem::assistant("Continuing..."),
            ConversationItem::user("User 2"),
            ConversationItem::assistant("Asst 2"),
        ];

        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 5);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 7);
    }

    #[test]
    fn test_truncate_for_prompt_skips_auto_recovery() {
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("User 1"),
            ConversationItem::assistant("Asst 1"),
            ConversationItem::auto_recovery("Try the tool again"),
            ConversationItem::assistant("Retrying..."),
            ConversationItem::user("User 2"),
        ];

        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 5);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 6);
    }

    #[test]
    fn test_truncate_for_prompt_skips_synthetic_user() {
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("User 1"),
            ConversationItem::assistant("Asst 1"),
            ConversationItem::system_reminder("Stop repeating"),
            ConversationItem::assistant("Retry guidance"),
            ConversationItem::user("User 2"),
            ConversationItem::assistant("Asst 2"),
        ];

        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 5);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 7);
    }

    /// Regression (rewind kept the rewound turn): synthetic-origin turns
    /// (auto-wake task/subagent completion, notification drain, scheduler)
    /// consume a prompt_index slot, so the counting fallback must treat their
    /// marker-less user items as turn starts.
    #[test]
    fn test_truncate_for_prompt_counts_marker_less_synthetic_turn_starts() {
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("<user_info>preamble</user_info>"),
            ConversationItem::user("P0"),
            ConversationItem::assistant("A0"),
            ConversationItem::task_completed("Background task abc completed"), // turn 1
            ConversationItem::assistant("A1"),
            ConversationItem::user("P2"),
            ConversationItem::assistant("A2"),
        ];

        // Rewind to turn 2 cuts at P2.
        assert_eq!(conversation_truncate_for_prompt(&conversation, 2), 6);
        // Rewind to the auto-wake turn itself cuts at the wake item.
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 4);
        // Rewind to turn 0 keeps only the preamble prefix.
        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 2);
    }

    /// Mid-turn synthetics must NOT count as turn starts even in a session
    /// that also contains turn-start synthetics.
    #[test]
    fn test_truncate_for_prompt_mid_turn_synthetics_do_not_count() {
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("<user_info>preamble</user_info>"),
            ConversationItem::user("P0"),
            ConversationItem::interjection("also do this"), // mid-turn
            ConversationItem::assistant("A0"),
            ConversationItem::scheduler_fired("loop fired"), // turn 1
            ConversationItem::system_reminder("reminder"),   // mid-turn
            ConversationItem::assistant("A1"),
            ConversationItem::user("P2"),
        ];

        assert_eq!(conversation_truncate_for_prompt(&conversation, 2), 8);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 5);
    }

    /// Explicit `UserItem::prompt_index` markers are authoritative: they
    /// resync the running index regardless of synthetic reasons, and they
    /// locate the cut in compaction-rebuilt prefixes where counting is
    /// structurally wrong.
    #[test]
    fn test_truncate_for_prompt_prefers_prompt_index_markers() {
        let marked = |text: &str, idx: usize| {
            let mut item = ConversationItem::user(text);
            item.set_prompt_index(idx);
            item
        };
        let marked_wake = |text: &str, idx: usize| {
            let mut item = ConversationItem::task_completed(text);
            item.set_prompt_index(idx);
            item
        };

        // Post-compaction shape: rebuilt preamble + carried last-user-query +
        // summary, then a marker-carrying live turn. Counting would assign
        // the carried query index 0 and never find turn 12; the marker does.
        let conversation = vec![
            ConversationItem::system("SP"),
            ConversationItem::user("<user_info>rebuilt</user_info>"),
            ConversationItem::user("carried last user query"),
            ConversationItem::user_meta("summary"),
            marked_wake("Background task xyz completed", 11),
            ConversationItem::assistant("A11"),
            marked("P12", 12),
            ConversationItem::assistant("A12"),
        ];

        assert_eq!(conversation_truncate_for_prompt(&conversation, 12), 6);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 11), 4);
        // Unnumbered user rows do not open turns once markers exist (mid-turn
        // phantoms omit prompt_index). Rewind to 12 finds no marker ≥ 12.
        let mut mixed = conversation.clone();
        mixed[6] = ConversationItem::user("mid-turn phantom");
        assert_eq!(conversation_truncate_for_prompt(&mixed, 12), mixed.len());
        assert_eq!(conversation_truncate_for_prompt(&mixed, 11), 4);
    }

    /// Mid-turn plain users without `prompt_index` must not shift the cut when
    /// real turns carry markers (bash-mode / permission followup shape).
    #[test]
    fn test_truncate_for_prompt_unmarked_phantoms_ignored_when_markers_present() {
        let marked = |text: &str, idx: usize| {
            let mut item = ConversationItem::user(text);
            item.set_prompt_index(idx);
            item
        };
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("<user_info>preamble</user_info>"),
            marked("P0", 0),
            ConversationItem::assistant("A0"),
            ConversationItem::user("!pwd phantom"),
            ConversationItem::assistant("bash out"),
            marked("P1", 1),
            ConversationItem::assistant("A1"),
            ConversationItem::user("permission followup phantom"),
            marked("P2", 2),
            ConversationItem::assistant("A2"),
        ];
        // Cut at P2 (index 2) keeps through followup phantom, drops P2+.
        assert_eq!(conversation_truncate_for_prompt(&conversation, 2), 9);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 6);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 2);
    }

    /// Mixed upgrade: unmarked historic turns before the first marker still
    /// count (contiguous with the first absolute index). Phantoms after the
    /// first marker do not. Whole-buffer marker mode would under-cut here.
    #[test]
    fn test_truncate_for_prompt_mixed_unmarked_prefix_then_markers() {
        let marked = |text: &str, idx: usize| {
            let mut item = ConversationItem::user(text);
            item.set_prompt_index(idx);
            item
        };
        // preamble + unmarked P0,P1 + marked P2,P3 with phantom after markers.
        let conversation = vec![
            ConversationItem::system("System"),
            ConversationItem::user("<user_info>preamble</user_info>"),
            ConversationItem::user("old P0"),
            ConversationItem::assistant("A0"),
            ConversationItem::user("old P1"),
            ConversationItem::assistant("A1"),
            marked("new P2", 2),
            ConversationItem::assistant("A2"),
            ConversationItem::user("!pwd phantom"),
            marked("new P3", 3),
            ConversationItem::assistant("A3"),
        ];
        // Cut at 2 keeps through A1 (drops marked P2+).
        assert_eq!(conversation_truncate_for_prompt(&conversation, 2), 6);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 1), 4);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 0), 2);
        assert_eq!(conversation_truncate_for_prompt(&conversation, 3), 9);
    }

    /// The new field round-trips through JSON and is omitted when `None`
    /// (byte-stable with sessions written before the field existed).
    #[test]
    fn test_user_prompt_index_serde_roundtrip() {
        let plain = ConversationItem::user("hello");
        let json = serde_json::to_string(&plain).unwrap();
        assert!(
            !json.contains("prompt_index"),
            "None marker must be omitted, got {json}"
        );

        let mut marked = ConversationItem::user("hello");
        marked.set_prompt_index(7);
        let json = serde_json::to_string(&marked).unwrap();
        assert!(json.contains("\"prompt_index\":7"), "got {json}");
        let back: ConversationItem = serde_json::from_str(&json).unwrap();
        match back {
            ConversationItem::User(u) => assert_eq!(u.prompt_index, Some(7)),
            other => panic!("expected user, got {other:?}"),
        }

        // Old sessions (no field) deserialize as None.
        let legacy: ConversationItem =
            serde_json::from_str(r#"{"type":"user","content":[{"type":"text","text":"hi"}]}"#)
                .unwrap();
        match legacy {
            ConversationItem::User(u) => assert_eq!(u.prompt_index, None),
            other => panic!("expected user, got {other:?}"),
        }
    }

    // ============================================================================
    // transform_conversation_cwd Tests
    // ============================================================================

    #[test]
    fn test_transform_cwd_in_system_message() {
        let mut items = vec![ConversationItem::system(
            "You are working in /old/path/to/project",
        )];

        transform_conversation_cwd(&mut items, "/old/path", "/new/path");

        assert_eq!(
            items[0].text_content(),
            "You are working in /new/path/to/project"
        );
    }

    #[test]
    fn test_transform_cwd_in_user_message() {
        let mut items = vec![ConversationItem::user("Please edit /old/path/src/main.rs")];

        transform_conversation_cwd(&mut items, "/old/path", "/new/path");

        assert_eq!(items[0].text_content(), "Please edit /new/path/src/main.rs");
    }

    #[test]
    fn test_transform_cwd_in_assistant_message() {
        let mut items = vec![ConversationItem::assistant(
            "I found the file at /old/path/src/lib.rs",
        )];

        transform_conversation_cwd(&mut items, "/old/path", "/new/path");

        assert_eq!(
            items[0].text_content(),
            "I found the file at /new/path/src/lib.rs"
        );
    }

    #[test]
    fn test_transform_cwd_in_tool_result() {
        let mut items = vec![ConversationItem::tool_result(
            "call_1",
            "Contents of /old/path/file.txt:\nHello world",
        )];

        transform_conversation_cwd(&mut items, "/old/path", "/new/path");

        assert_eq!(
            items[0].text_content(),
            "Contents of /new/path/file.txt:\nHello world"
        );
    }

    #[test]
    fn test_transform_cwd_multiple_occurrences() {
        let mut items = vec![ConversationItem::user(
            "/old/path/a.txt and /old/path/b.txt and /old/path/c.txt",
        )];

        transform_conversation_cwd(&mut items, "/old/path", "/new/path");

        assert_eq!(
            items[0].text_content(),
            "/new/path/a.txt and /new/path/b.txt and /new/path/c.txt"
        );
    }

    #[test]
    fn test_transform_cwd_no_match() {
        let mut items = vec![ConversationItem::user("No paths here")];

        transform_conversation_cwd(&mut items, "/old/path", "/new/path");

        assert_eq!(items[0].text_content(), "No paths here");
    }

    #[test]
    fn test_transform_cwd_with_image_content() {
        let mut items = vec![ConversationItem::user_with_parts(vec![
            ContentPart::Text {
                text: "Look at /old/path/image.png".into(),
            },
            ContentPart::Image {
                url: "https://example.com/img.png".into(),
            },
        ])];

        transform_conversation_cwd(&mut items, "/old/path", "/new/path");

        if let ConversationItem::User(u) = &items[0] {
            if let ContentPart::Text { text } = &u.content[0] {
                assert_eq!(text.as_ref(), "Look at /new/path/image.png");
            }
            // Image URL should not be transformed
            if let ContentPart::Image { url } = &u.content[1] {
                assert_eq!(url.as_ref(), "https://example.com/img.png");
            }
        }
    }

    // ============================================================================
    // transform_conversation_cwd Tool Call & Edge Case Tests
    // ============================================================================

    #[test]
    fn test_transform_cwd_transforms_tool_call_arguments() {
        // Tool call arguments containing paths are transformed alongside text content.
        // This ensures the model sees consistent paths on the next turn.
        let worktree = "/home/user/.opengrok/worktrees/project/ab-uuid-a";
        let root = "/home/user/project";

        let mut items = vec![ConversationItem::Assistant(AssistantItem {
            content: format!("I'll read the file at {worktree}/src/main.rs").into(),
            tool_calls: vec![
                ToolCall {
                    id: "call_1".into(),
                    name: "read_file".to_string(),
                    arguments: format!(r#"{{"target_file":"{worktree}/src/main.rs"}}"#).into(),
                    thought_signature: None,

                },
                ToolCall {
                    id: "call_2".into(),
                    name: "search_replace".to_string(),
                    arguments: format!(
                        r#"{{"file_path":"{worktree}/src/lib.rs","old_string":"foo","new_string":"bar"}}"#
                    ).into(),
                    thought_signature: None,

                },
                ToolCall {
                    id: "call_3".into(),
                    name: "run_terminal_cmd".to_string(),
                    arguments: format!(
                        r#"{{"command":"cargo test --manifest-path {worktree}/Cargo.toml"}}"#
                    ).into(),
                    thought_signature: None,

                },
            ],
            model_id: None,
            model_fingerprint: None,
            reasoning_effort: None,
        })];

        transform_conversation_cwd(&mut items, worktree, root);

        // Content is transformed
        assert_eq!(
            items[0].text_content(),
            format!("I'll read the file at {root}/src/main.rs")
        );

        // Tool call arguments are also transformed
        if let ConversationItem::Assistant(a) = &items[0] {
            assert!(
                a.tool_calls[0].arguments.contains(root),
                "read_file arguments should contain root path"
            );
            assert!(
                !a.tool_calls[0].arguments.contains(worktree),
                "read_file arguments should not contain worktree path"
            );
            assert!(
                a.tool_calls[1].arguments.contains(root),
                "search_replace arguments should contain root path"
            );
            assert!(
                !a.tool_calls[1].arguments.contains(worktree),
                "search_replace arguments should not contain worktree path"
            );
            assert!(
                a.tool_calls[2].arguments.contains(root),
                "run_terminal_cmd arguments should contain root path"
            );
            assert!(
                !a.tool_calls[2].arguments.contains(worktree),
                "run_terminal_cmd arguments should not contain worktree path"
            );
        } else {
            panic!("Expected Assistant item");
        }
    }

    #[test]
    fn test_transform_cwd_rewrites_reasoning_sibling() {
        // Reasoning lives as a sibling now and IS subject to CWD rewriting
        // via `transform_conversation_cwd` (see the `Reasoning(_)` arm),
        // which is a behavior improvement over the pre-refactor state
        // where it lived buried in AssistantItem.reasoning and was skipped.
        let worktree = "/home/user/.opengrok/worktrees/project/ab-uuid-a";
        let root = "/home/user/project";

        let mut items = vec![
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "rs_1".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: format!("thinking about {worktree}"),
                })],
                content: None,
                encrypted_content: None,
                status: None,
            }),
            ConversationItem::Assistant(AssistantItem {
                content: format!("I edited {worktree}/src/main.rs").into(),
                tool_calls: vec![],
                model_id: Some("grok-3".to_string()),
                model_fingerprint: None,
                reasoning_effort: None,
            }),
        ];

        transform_conversation_cwd(&mut items, worktree, root);

        assert_eq!(
            items[1].text_content(),
            format!("I edited {root}/src/main.rs")
        );
        let ConversationItem::Reasoning(r) = &items[0] else {
            panic!("expected Reasoning sibling");
        };
        let rs::SummaryPart::SummaryText(t) = &r.summary[0];
        assert!(
            !t.text.contains(worktree),
            "reasoning sibling text should be rewritten"
        );
        assert!(t.text.contains(root));
    }

    #[test]
    fn test_transform_cwd_worktree_to_root_syncback() {
        // End-to-end sync-back scenario: worktree paths -> root paths
        // This simulates what happens when a forked session's worktree
        // contents are synced back to the original root path.
        let worktree = "/home/user/.opengrok/worktrees/myproject/fork-a";
        let root = "/home/user/myproject";

        let mut items = vec![
            // System prompt with worktree cwd
            ConversationItem::system(format!(
                "You are an AI assistant. The user's workspace is at {worktree}."
            )),
            // User message (typically doesn't have worktree paths, but could)
            ConversationItem::user("Fix the bug in main.rs"),
            // Assistant saying what it found
            ConversationItem::assistant(format!(
                "I found the issue in {worktree}/src/main.rs at line 42."
            )),
            // Tool result from read_file
            ConversationItem::tool_result(
                "call_1",
                format!("Contents of {worktree}/src/main.rs:\nfn main() {{}}\n"),
            ),
            // Assistant with tool calls for the fix
            ConversationItem::Assistant(AssistantItem {
                content: format!("I'll fix the bug in {worktree}/src/main.rs").into(),
                tool_calls: vec![ToolCall {
                    id: "call_2".into(),
                    name: "search_replace".to_string(),
                    arguments: format!(
                        r#"{{"file_path":"{worktree}/src/main.rs","old_string":"fn main() {{}}","new_string":"fn main() {{\n    println!(\"Hello\");\n}}"}}"#
                    ).into(),
                    thought_signature: None,
                }],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
        ];

        transform_conversation_cwd(&mut items, worktree, root);

        // All text content should be transformed
        assert!(items[0].text_content().contains(root));
        assert!(!items[0].text_content().contains(worktree));

        assert!(items[2].text_content().contains(root));
        assert!(!items[2].text_content().contains(worktree));

        assert!(items[3].text_content().contains(root));
        assert!(!items[3].text_content().contains(worktree));

        assert!(items[4].text_content().contains(root));
        assert!(!items[4].text_content().contains(worktree));

        // Tool call arguments are also transformed (worktree → root)
        if let ConversationItem::Assistant(a) = &items[4] {
            assert!(
                a.tool_calls[0].arguments.contains(root),
                "tool_call arguments should contain root path after sync-back"
            );
            assert!(
                !a.tool_calls[0].arguments.contains(worktree),
                "tool_call arguments should not contain worktree path after sync-back"
            );
        }
    }

    #[test]
    fn test_transform_cwd_forward_fork_root_to_worktree() {
        // Forward direction: root → worktree (forking)
        // Tool call arguments are transformed so the fork session's history
        // has consistent worktree paths everywhere.
        let root = "/home/user/myproject";
        let worktree = "/home/user/.opengrok/worktrees/myproject/fork-a";

        let mut items = vec![
            ConversationItem::system(format!("Working in {root}.")),
            ConversationItem::Assistant(AssistantItem {
                content: format!("I previously edited {root}/src/main.rs").into(),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "read_file".to_string(),
                    arguments: format!(r#"{{"target_file":"{root}/src/main.rs"}}"#).into(),
                    thought_signature: None,
                }],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
        ];

        transform_conversation_cwd(&mut items, root, worktree);

        // Text content transformed to worktree
        assert!(items[0].text_content().contains(worktree));

        // Tool calls also transformed to worktree
        if let ConversationItem::Assistant(a) = &items[1] {
            assert!(
                a.tool_calls[0].arguments.contains(worktree),
                "tool_call arguments should contain worktree path after forward fork"
            );
            assert!(
                !a.tool_calls[0].arguments.contains(root),
                "tool_call arguments should not contain root path after forward fork"
            );
        }
    }

    #[test]
    fn test_transform_cwd_no_false_positives_on_partial_match() {
        // Ensure we don't accidentally match a prefix that's a substring
        let mut items = vec![ConversationItem::user(
            "/home/user/myproject-extra/src/main.rs and /home/user/myproject/src/lib.rs",
        )];

        transform_conversation_cwd(&mut items, "/home/user/myproject", "/new/path");

        // Both paths get transformed because str::replace does substring matching.
        // "/home/user/myproject-extra" contains "/home/user/myproject" as a prefix,
        // so it becomes "/new/path-extra" — this is Open Question 3 (false positives).
        assert_eq!(
            items[0].text_content(),
            "/new/path-extra/src/main.rs and /new/path/src/lib.rs"
        );
    }

    #[test]
    fn test_transform_cwd_mixed_conversation_full() {
        // Full conversation with all item types and multiple path occurrences
        let src = "/worktree/abc";
        let dst = "/root/project";

        let mut items = vec![
            ConversationItem::system(format!("Workspace: {src}")),
            ConversationItem::user_with_parts(vec![
                ContentPart::Text {
                    text: format!("Edit {src}/a.rs").into(),
                },
                ContentPart::Text {
                    text: format!("And {src}/b.rs").into(),
                },
            ]),
            ConversationItem::assistant(format!("Done with {src}/a.rs and {src}/b.rs")),
            ConversationItem::tool_result("call_1", format!("File {src}/a.rs saved")),
        ];

        transform_conversation_cwd(&mut items, src, dst);

        // System
        assert_eq!(items[0].text_content(), format!("Workspace: {dst}"));

        // User - both text parts
        if let ConversationItem::User(u) = &items[1] {
            if let ContentPart::Text { text } = &u.content[0] {
                assert_eq!(text.as_ref(), format!("Edit {dst}/a.rs").as_str());
            }
            if let ContentPart::Text { text } = &u.content[1] {
                assert_eq!(text.as_ref(), format!("And {dst}/b.rs").as_str());
            }
        }

        // Assistant text
        assert_eq!(
            items[2].text_content(),
            format!("Done with {dst}/a.rs and {dst}/b.rs")
        );

        // Tool result
        assert_eq!(items[3].text_content(), format!("File {dst}/a.rs saved"));
    }

    #[test]
    fn test_transform_cwd_tool_calls_with_no_paths() {
        // Tool calls that don't contain any paths should be unaffected
        let mut items = vec![ConversationItem::Assistant(AssistantItem {
            content: "Running a command".into(),
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "run_terminal_cmd".to_string(),
                arguments: r#"{"command":"echo hello"}"#.into(),
                thought_signature: None,
            }],
            model_id: None,
            model_fingerprint: None,
            reasoning_effort: None,
        })];

        transform_conversation_cwd(&mut items, "/old/path", "/new/path");

        if let ConversationItem::Assistant(a) = &items[0] {
            assert_eq!(
                a.tool_calls[0].arguments.as_ref(),
                r#"{"command":"echo hello"}"#
            );
        }
    }

    #[test]
    fn test_transform_cwd_assistant_only_tool_calls_no_content() {
        // Assistant message with empty content but tool calls containing paths
        let worktree = "/home/user/.opengrok/worktrees/proj/fork-a";
        let root = "/home/user/proj";

        let mut items = vec![ConversationItem::assistant_tool_calls(vec![
            ToolCall {
                id: "call_1".into(),
                name: "read_file".to_string(),
                arguments: format!(r#"{{"target_file":"{worktree}/src/main.rs"}}"#).into(),
                thought_signature: None,
            },
            ToolCall {
                id: "call_2".into(),
                name: "grep".to_string(),
                arguments: format!(r#"{{"pattern":"TODO","path":"{worktree}/src"}}"#).into(),
                thought_signature: None,
            },
        ])];

        transform_conversation_cwd(&mut items, worktree, root);

        // Content is empty, so no transform there
        assert_eq!(items[0].text_content(), "");

        // Tool call arguments are transformed
        if let ConversationItem::Assistant(a) = &items[0] {
            assert!(
                a.tool_calls[0].arguments.contains(root),
                "read_file arguments should contain root path"
            );
            assert!(
                !a.tool_calls[0].arguments.contains(worktree),
                "read_file arguments should not contain worktree path"
            );
            assert!(
                a.tool_calls[1].arguments.contains(root),
                "grep arguments should contain root path"
            );
            assert!(
                !a.tool_calls[1].arguments.contains(worktree),
                "grep arguments should not contain worktree path"
            );
        }
    }

    // ============================================================================
    // ConversationResponse Tests
    // ============================================================================

    #[test]
    fn test_conversation_response_is_empty() {
        // Empty assistant message
        let response = ConversationResponse {
            items: vec![ConversationItem::assistant("")],
            stop_reason: None,
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert!(response.is_empty());

        // Assistant with content
        let response = ConversationResponse {
            items: vec![ConversationItem::assistant("Hello")],
            stop_reason: None,
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 1,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert!(!response.is_empty());

        // Assistant with only tool calls
        let response = ConversationResponse {
            items: vec![ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "1".into(),
                name: "test".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }])],
            stop_reason: None,
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert!(!response.is_empty());
    }

    #[test]
    fn test_is_empty_with_reasoning_but_no_content() {
        // The model returned reasoning tokens but no visible content.
        // is_empty() should return true so the retry logic resamples.
        let response = ConversationResponse {
            items: vec![ConversationItem::Assistant(AssistantItem {
                content: String::new().into(),
                tool_calls: vec![],
                model_id: Some("test-model".to_string()),
                model_fingerprint: None,
                reasoning_effort: None,
            })],
            stop_reason: Some(StopReason::Stop),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert!(
            response.is_empty(),
            "reasoning-only response should be considered empty"
        );

        // Reasoning with content should NOT be empty
        let response = ConversationResponse {
            items: vec![ConversationItem::Assistant(AssistantItem {
                content: "Here is my answer.".into(),
                tool_calls: vec![],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            })],
            stop_reason: Some(StopReason::Stop),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 1,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert!(
            !response.is_empty(),
            "reasoning with content should not be empty"
        );

        // Reasoning with tool calls should NOT be empty
        let response = ConversationResponse {
            items: vec![ConversationItem::Assistant(AssistantItem {
                content: String::new().into(),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "read_file".to_string(),
                    arguments: "{}".into(),
                    thought_signature: None,
                }],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            })],
            stop_reason: Some(StopReason::ToolCalls),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert!(
            !response.is_empty(),
            "reasoning with tool calls should not be empty"
        );
    }

    #[test]
    fn test_conversation_response_tool_calls() {
        let response = ConversationResponse {
            items: vec![ConversationItem::assistant_tool_calls(vec![
                ToolCall {
                    id: "1".into(),
                    name: "read_file".to_string(),
                    arguments: "{}".into(),
                    thought_signature: None,
                },
                ToolCall {
                    id: "2".into(),
                    name: "bash".to_string(),
                    arguments: "{}".into(),
                    thought_signature: None,
                },
            ])],
            stop_reason: Some(StopReason::ToolCalls),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };

        let calls = response.tool_calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[1].name, "bash");
    }

    #[test]
    fn test_fallback_text_after_empty_response_retry() {
        // Scenario: empty-response retry — text present but no
        // AgentMessageChunk events were streamed.
        let response = ConversationResponse {
            items: vec![ConversationItem::assistant("All features implemented.")],
            stop_reason: Some(StopReason::Stop),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert_eq!(
            response.fallback_text().as_deref(),
            Some("All features implemented.")
        );
    }

    #[test]
    fn test_fallback_text_none_when_chunks_streamed() {
        // Normal streaming: text was already delivered via AgentMessageChunk
        // events, so no fallback is needed.
        let response = ConversationResponse {
            items: vec![ConversationItem::assistant("Hello")],
            stop_reason: Some(StopReason::Stop),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 42,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert!(response.fallback_text().is_none());
    }

    #[test]
    fn test_fallback_text_none_for_empty_response() {
        // Truly empty response (no content, no chunks): no fallback.
        let response = ConversationResponse {
            items: vec![ConversationItem::assistant("")],
            stop_reason: None,
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert!(response.fallback_text().is_none());
    }

    #[test]
    fn test_fallback_text_fires_for_reasoning_only_stream() {
        // Reasoning-only scenario: the model produced only thought chunks
        // (which increment chunk_index but NOT message_chunks_emitted).
        // The final text was surfaced at completion time, so
        // message_chunks_emitted is 0 even though the model did produce
        // content.  The fallback MUST fire in this case.
        let response = ConversationResponse {
            items: vec![ConversationItem::assistant("Summary after reasoning.")],
            stop_reason: Some(StopReason::Stop),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0, // only reasoning chunks were streamed
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert_eq!(
            response.fallback_text().as_deref(),
            Some("Summary after reasoning.")
        );
    }

    #[test]
    fn test_fallback_text_none_for_tool_call_only_response() {
        // Tool-call-only response: no text content, no fallback needed.
        let response = ConversationResponse {
            items: vec![ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "1".into(),
                name: "read_file".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }])],
            stop_reason: Some(StopReason::ToolCalls),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert!(response.fallback_text().is_none());
    }

    // ============================================================================
    // StopReason Conversion Tests
    // ============================================================================

    #[test]
    fn test_stop_reason_from_finish_reason() {
        assert_eq!(StopReason::from(FinishReason::Stop), StopReason::Stop);
        assert_eq!(StopReason::from(FinishReason::Length), StopReason::Length);
        assert_eq!(
            StopReason::from(FinishReason::ToolCalls),
            StopReason::ToolCalls
        );
        assert_eq!(
            StopReason::from(FinishReason::FunctionCall),
            StopReason::ToolCalls
        );
        assert_eq!(
            StopReason::from(FinishReason::ContentFilter),
            StopReason::ContentFilter
        );
    }

    // ============================================================================
    // Builder Pattern Tests
    // ============================================================================

    #[test]
    fn test_conversation_request_builder() {
        let req = ConversationRequest::new()
            .with_model("grok-3")
            .with_temperature(0.5)
            .with_max_output_tokens(1000)
            .with_conv_id("conv-123")
            .with_req_id("req-456")
            .with_tool_choice(ConversationToolChoice::Auto);

        assert_eq!(req.model, Some("grok-3".to_string()));
        assert_eq!(req.temperature, Some(0.5));
        assert_eq!(req.max_output_tokens, Some(1000));
        assert_eq!(req.x_grok_conv_id, Some("conv-123".to_string()));
        assert_eq!(req.x_grok_req_id, Some("req-456".to_string()));
        assert_matches!(req.tool_choice, Some(ConversationToolChoice::Auto));
    }

    #[test]
    fn test_conversation_request_push() {
        let mut req = ConversationRequest::new();
        assert!(req.items.is_empty());

        req.push(ConversationItem::system("System"));
        req.push(ConversationItem::user("User"));

        assert_eq!(req.items.len(), 2);
    }

    #[test]
    fn test_assistant_item_with_model_id() {
        let item = AssistantItem {
            content: "Hello".into(),
            tool_calls: vec![],
            model_id: None,
            model_fingerprint: None,
            reasoning_effort: None,
        }
        .with_model_id("grok-3");

        assert_eq!(item.model_id, Some("grok-3".to_string()));
    }

    #[test]
    fn test_conversation_item_with_model_id() {
        let item = ConversationItem::assistant("Hello").with_model_id("grok-3");

        let ConversationItem::Assistant(a) = item else {
            panic!("Expected Assistant");
        };
        assert_eq!(a.model_id, Some("grok-3".to_string()));

        // Non-assistant should be unchanged
        let user = ConversationItem::user("Hi").with_model_id("grok-3");
        assert_matches!(user, ConversationItem::User(_));
    }

    // ============================================================================
    // Serialization Tests
    // ============================================================================

    #[test]
    fn test_conversation_item_serialization() {
        let items = vec![
            ConversationItem::system("System prompt"),
            ConversationItem::user("User message"),
            ConversationItem::assistant("Assistant response"),
            ConversationItem::tool_result("call_1", "Tool output"),
        ];

        for item in &items {
            let json = serde_json::to_string(item).expect("Should serialize");
            let back: ConversationItem = serde_json::from_str(&json).expect("Should deserialize");
            assert_eq!(item.text_content(), back.text_content());
        }
    }

    #[test]
    fn test_tool_call_serialization() {
        let tool_call = ToolCall {
            id: "call_123".into(),
            name: "bash".to_string(),
            arguments: r#"{"command": "ls"}"#.into(),
            thought_signature: None,
        };

        let json = serde_json::to_string(&tool_call).expect("Should serialize");
        let back: ToolCall = serde_json::from_str(&json).expect("Should deserialize");

        assert_eq!(back.id.as_ref(), "call_123");
        assert_eq!(back.name, "bash");
        assert_eq!(back.arguments.as_ref(), r#"{"command": "ls"}"#);
    }

    #[test]
    fn test_reasoning_content_serialization() {
        let reasoning = ReasoningContent {
            text: Some("Thinking...".into()),
            encrypted: Some("enc_data".into()),
            id: None,
        };

        let json = serde_json::to_string(&reasoning).expect("Should serialize");
        let back: ReasoningContent = serde_json::from_str(&json).expect("Should deserialize");

        assert_eq!(back.text.as_deref(), Some("Thinking..."));
        assert_eq!(back.encrypted.as_deref(), Some("enc_data"));
    }

    // ====================================================================
    // repair_dangling_tool_calls tests
    // ====================================================================

    fn assistant_with_calls(calls: &[(&str, &str)]) -> ConversationItem {
        ConversationItem::Assistant(AssistantItem {
            content: String::new().into(),
            tool_calls: calls
                .iter()
                .map(|(id, name)| ToolCall {
                    id: (*id).into(),
                    name: (*name).into(),
                    arguments: "{}".into(),
                    thought_signature: None,
                })
                .collect(),
            model_id: None,
            model_fingerprint: None,
            reasoning_effort: None,
        })
    }

    #[test]
    fn test_repair_no_tool_calls() {
        let mut conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("hello"),
            ConversationItem::assistant("hi"),
        ];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            0
        );
        assert_eq!(conv.len(), 3);
    }

    #[test]
    fn test_repair_all_answered() {
        let mut conv = vec![
            assistant_with_calls(&[("c1", "read_file")]),
            ConversationItem::tool_result("c1", "ok"),
        ];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            0
        );
    }

    #[test]
    fn test_repair_single_dangling() {
        let mut conv = vec![
            ConversationItem::user("hello"),
            assistant_with_calls(&[("c1", "run_terminal_cmd")]),
        ];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            1
        );
        assert_eq!(conv.len(), 3);
        assert_matches!(&conv[2], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
            assert!(tr.content.contains("cancelled"));
            assert!(tr.content.contains("run_terminal_cmd"));
        });
    }

    #[test]
    fn test_has_dangling_tool_calls() {
        // No tool calls → not dangling.
        assert!(!has_dangling_tool_calls(&[
            ConversationItem::user("hello"),
            ConversationItem::assistant("hi"),
        ]));
        // Fully answered tool call → not dangling.
        assert!(!has_dangling_tool_calls(&[
            assistant_with_calls(&[("c1", "read_file")]),
            ConversationItem::tool_result("c1", "ok"),
        ]));
        // Unanswered tool call (mid-tool / parked-on-permission case) → dangling.
        assert!(has_dangling_tool_calls(&[
            ConversationItem::user("hello"),
            assistant_with_calls(&[("c1", "run_terminal_cmd")]),
        ]));
        // Partially answered parallel calls → dangling.
        assert!(has_dangling_tool_calls(&[
            assistant_with_calls(&[("c1", "a"), ("c2", "b")]),
            ConversationItem::tool_result("c1", "ok"),
        ]));
    }

    #[test]
    fn test_declares_tool_call() {
        assert!(!declares_tool_call(
            &[
                ConversationItem::user("hello"),
                assistant_with_calls(&[("call_00", "exec")]),
                ConversationItem::tool_result("call_00", "done"),
            ],
            "exec-01a22bc9-18b4",
        ));
        assert!(declares_tool_call(
            &[
                ConversationItem::user("hello"),
                assistant_with_calls(&[("call_00", "exec")]),
            ],
            "call_00",
        ));
        assert!(declares_tool_call(
            &[
                assistant_with_calls(&[("call_00", "exec")]),
                ConversationItem::tool_result("call_00", "done"),
            ],
            "call_00",
        ));
        assert!(declares_tool_call(
            &[
                assistant_with_calls(&[("c1", "a"), ("c2", "b")]),
                ConversationItem::tool_result("c1", "ok"),
            ],
            "c2",
        ));
        let native_call = ToolCall::custom("call_native", "ctc_native", "exec", "text(42)");
        let stored_id = native_call.id.clone();
        let native_history = [ConversationItem::assistant_tool_calls(vec![native_call])];
        assert!(declares_tool_call(&native_history, "call_native"));
        assert!(declares_tool_call(&native_history, &stored_id));
    }

    #[test]
    fn test_strip_orphaned_tool_results() {
        let mut conv = vec![
            ConversationItem::user("hello"),
            ConversationItem::assistant_tool_calls(vec![ToolCall::custom(
                "call_00", "ctc_00", "exec", "text(42)",
            )]),
            ConversationItem::custom_tool_output(CustomToolOutputItem::text("call_00", "done")),
            ConversationItem::tool_result(
                "exec-01a22bc9-18b4",
                "Command was moved to the background because the user sent a new message.",
            ),
        ];
        assert_eq!(strip_orphaned_tool_results(&mut conv), 1);
        assert_eq!(conv.len(), 3);
        assert!(!has_dangling_tool_calls(&conv));

        let mut paired = vec![
            ConversationItem::user("hello"),
            assistant_with_calls(&[("c1", "read_file")]),
            ConversationItem::user("interjection"),
            ConversationItem::tool_result("c1", "ok"),
        ];
        assert_eq!(strip_orphaned_tool_results(&mut paired), 0);
        assert_eq!(paired.len(), 4);
    }

    #[test]
    fn test_repair_single_dangling_harness_halted() {
        let mut conv = vec![
            ConversationItem::user("hello"),
            assistant_with_calls(&[("c1", "run_terminal_cmd")]),
        ];
        assert_eq!(
            repair_dangling_tool_calls(
                &mut conv,
                DanglingToolCallReason::HarnessHalted {
                    class: "policy_guard",
                },
            ),
            1
        );
        assert_eq!(conv.len(), 3);
        assert_matches!(&conv[2], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
            assert_eq!(
                tr.content.as_ref(),
                "Tool execution was halted by the harness (policy_guard); \
                 the tool `run_terminal_cmd` was not executed.",
            );
            assert!(!tr.content.contains("user"));
        });
    }

    #[test]
    fn test_repair_multiple_dangling_with_harness_halted_preserves_order() {
        // Two parallel dangling tool calls, both rendered with the
        // harness-halted wording, must be appended in original call
        // order with each carrying its own tool name.
        let mut conv = vec![assistant_with_calls(&[
            ("read_call_1", "read_file"),
            ("grep_call_2", "grep"),
        ])];
        assert_eq!(
            repair_dangling_tool_calls(
                &mut conv,
                DanglingToolCallReason::HarnessHalted {
                    class: "policy_guard",
                },
            ),
            2
        );
        assert_eq!(conv.len(), 3);
        assert_matches!(&conv[1], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "read_call_1");
            assert!(tr.content.contains("`read_file`"));
            assert!(tr.content.contains("policy_guard"));
        });
        assert_matches!(&conv[2], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "grep_call_2");
            assert!(tr.content.contains("`grep`"));
        });
    }

    #[test]
    fn test_repair_multiple_dangling() {
        let mut conv = vec![assistant_with_calls(&[("c1", "read_file"), ("c2", "grep")])];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            2
        );
        assert_eq!(conv.len(), 3);
        assert_matches!(&conv[1], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
        });
        assert_matches!(&conv[2], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c2");
        });
    }

    #[test]
    fn test_repair_partial() {
        // call_1 answered, call_2 not
        let mut conv = vec![
            assistant_with_calls(&[("c1", "read_file"), ("c2", "grep")]),
            ConversationItem::tool_result("c1", "file contents"),
        ];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            1
        );
        assert_eq!(conv.len(), 3);
        // Existing result stays at index 1, synthetic inserted after it
        assert_matches!(&conv[1], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
            assert_eq!(tr.content.as_ref(), "file contents");
        });
        assert_matches!(&conv[2], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c2");
            assert!(tr.content.contains("cancelled"));
        });
    }

    #[test]
    fn test_repair_idempotent() {
        let mut conv = vec![
            assistant_with_calls(&[("c1", "run_terminal_cmd")]),
            ConversationItem::user("hi"),
        ];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            1
        );
        assert_eq!(conv.len(), 3);
        // Synthetic result inserted right after the assistant, before the user message
        assert_matches!(&conv[1], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
        });
        assert_matches!(&conv[2], ConversationItem::User(_));
        // Second call: nothing to repair
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            0
        );
        assert_eq!(conv.len(), 3);
    }

    #[test]
    fn test_repair_first_turn_resolved_second_dangling() {
        // First turn fully resolved, second turn dangling
        let mut conv = vec![
            assistant_with_calls(&[("c1", "read_file")]),
            ConversationItem::tool_result("c1", "ok"),
            ConversationItem::assistant("done"),
            ConversationItem::user("second"),
            assistant_with_calls(&[("c2", "run_terminal_cmd")]),
        ];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            1
        );
        assert_eq!(conv.len(), 6);
        assert_matches!(&conv[5], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c2");
        });
    }

    #[test]
    fn test_repair_dangling_before_text_only_assistant() {
        // First assistant has dangling tool call, second is text-only.
        // The full scan must still repair the first assistant's dangling call.
        let mut conv = vec![
            assistant_with_calls(&[("c1", "read_file")]),
            ConversationItem::assistant("text-only response"),
        ];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            1
        );
        assert_eq!(conv.len(), 3);
        assert_matches!(&conv[1], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
            assert!(tr.content.contains("cancelled"));
        });
        assert_matches!(&conv[2], ConversationItem::Assistant(a) => {
            assert!(a.tool_calls.is_empty());
        });
    }

    #[test]
    fn test_repair_inserts_after_last_tool_result() {
        // Assistant made 3 calls, first two answered, third dangling.
        // There's a user message after the tool results. The synthetic result
        // should be inserted after the last tool result, before the user message.
        let mut conv = vec![
            assistant_with_calls(&[("c1", "read_file"), ("c2", "grep"), ("c3", "bash")]),
            ConversationItem::tool_result("c1", "file contents"),
            ConversationItem::tool_result("c2", "grep results"),
        ];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            1
        );
        assert_eq!(conv.len(), 4);
        // c1 result at index 1, c2 result at index 2, synthetic c3 at index 3
        assert_matches!(&conv[3], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c3");
            assert!(tr.content.contains("cancelled"));
        });
    }

    #[test]
    fn test_repair_inserts_before_trailing_user_message() {
        // Assistant made calls, no answers, then user sent a message.
        // Synthetic results should go right after the assistant, before the user message.
        let mut conv = vec![
            ConversationItem::user("do stuff"),
            assistant_with_calls(&[("c1", "read_file"), ("c2", "grep")]),
            ConversationItem::user("never mind"),
        ];
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            2
        );
        assert_eq!(conv.len(), 5);
        // Original: [user, assistant, user]
        // After:    [user, assistant, tool(c1), tool(c2), user]
        assert_matches!(&conv[2], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
        });
        assert_matches!(&conv[3], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c2");
        });
        assert_matches!(&conv[4], ConversationItem::User(_));
    }

    #[test]
    fn test_repair_multiple_assistants_dangling_throughout() {
        // Simulates an old session where the user interrupted multiple tool calls
        // across the conversation. All dangling calls must be repaired, not just
        // the last one.
        let mut conv = vec![
            ConversationItem::user("hello"),
            // Turn 1: assistant makes a call, user interrupts
            assistant_with_calls(&[("c1", "run_terminal_cmd")]),
            ConversationItem::user("no, the repo is already cloned"),
            // Turn 2: assistant works normally
            assistant_with_calls(&[("c2", "read_file")]),
            ConversationItem::tool_result("c2", "file contents"),
            ConversationItem::assistant("here's what I found"),
            // Turn 3: assistant makes a call, user interrupts again
            ConversationItem::user("now do something else"),
            assistant_with_calls(&[("c3", "run_terminal_cmd")]),
            ConversationItem::user("actually never mind"),
            // Turn 4: assistant makes a call, user interrupts yet again
            assistant_with_calls(&[("c4", "grep")]),
        ];
        // c1, c3, c4 are dangling; c2 is answered → 3 repairs
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            3
        );
        // 10 original + 3 synthetic = 13
        assert_eq!(conv.len(), 13);
        // After repair the conversation should be:
        //  0: user("hello")
        //  1: assistant([c1])
        //  2: tool_result(c1)  ← synthetic
        //  3: user("no, the repo is already cloned")
        //  4: assistant([c2])
        //  5: tool_result(c2)
        //  6: assistant("here's what I found")
        //  7: user("now do something else")
        //  8: assistant([c3])
        //  9: tool_result(c3)  ← synthetic
        // 10: user("actually never mind")
        // 11: assistant([c4])
        // 12: tool_result(c4)  ← synthetic
        assert_matches!(&conv[2], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
            assert!(tr.content.contains("cancelled"));
        });
        assert_matches!(&conv[9], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c3");
            assert!(tr.content.contains("cancelled"));
        });
        assert_matches!(&conv[12], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c4");
            assert!(tr.content.contains("cancelled"));
        });
        // Idempotent: second run should find nothing
        assert_eq!(
            repair_dangling_tool_calls(&mut conv, DanglingToolCallReason::UserCancelled),
            0
        );
    }

    // ====================================================================
    // dedup_duplicate_tool_results tests
    // ====================================================================

    #[test]
    fn test_dedup_no_duplicates() {
        let mut conv = vec![
            assistant_with_calls(&[("c1", "read_file"), ("c2", "grep")]),
            ConversationItem::tool_result("c1", "ok"),
            ConversationItem::tool_result("c2", "found it"),
        ];
        assert_eq!(dedup_duplicate_tool_results(&mut conv), 0);
        assert_eq!(conv.len(), 3);
    }

    #[test]
    fn test_dedup_single_duplicate_keeps_last() {
        // This is the exact bug scenario: cancelled result followed by real result.
        let mut conv = vec![
            assistant_with_calls(&[("c1", "run_terminal_cmd")]),
            ConversationItem::tool_result(
                "c1",
                "Tool execution was cancelled by the user (tool `run_terminal_cmd` was not executed).",
            ),
            ConversationItem::tool_result("c1", "exit: 0\nreal output here"),
        ];
        assert_eq!(dedup_duplicate_tool_results(&mut conv), 1);
        assert_eq!(conv.len(), 2); // assistant + 1 tool_result
        assert_matches!(&conv[1], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
            assert!(tr.content.contains("real output here"));
        });
    }

    #[test]
    fn test_dedup_multiple_calls_one_has_dup() {
        let mut conv = vec![
            assistant_with_calls(&[("c1", "read_file"), ("c2", "grep")]),
            ConversationItem::tool_result("c1", "cancelled"),
            ConversationItem::tool_result("c2", "found it"),
            ConversationItem::tool_result("c1", "real content"),
        ];
        assert_eq!(dedup_duplicate_tool_results(&mut conv), 1);
        assert_eq!(conv.len(), 3); // assistant + 2 tool_results
        let c1_results: Vec<_> = conv
            .iter()
            .filter_map(|item| {
                if let ConversationItem::ToolResult(tr) = item
                    && tr.tool_call_id == "c1"
                {
                    return Some(tr.content.as_ref());
                }
                None
            })
            .collect();
        assert_eq!(c1_results, vec!["real content"]);
    }

    #[test]
    fn test_dedup_no_tool_calls() {
        let mut conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("hello"),
            ConversationItem::assistant("hi"),
        ];
        assert_eq!(dedup_duplicate_tool_results(&mut conv), 0);
        assert_eq!(conv.len(), 3);
    }

    #[test]
    fn test_dedup_empty_conversation() {
        let mut conv = vec![];
        assert_eq!(dedup_duplicate_tool_results(&mut conv), 0);
    }

    #[test]
    fn test_dedup_multiple_assistant_messages() {
        // Two assistant messages, each with a duplicate.
        let mut conv = vec![
            assistant_with_calls(&[("c1", "read_file")]),
            ConversationItem::tool_result("c1", "old"),
            ConversationItem::tool_result("c1", "new"),
            ConversationItem::user("ok"),
            assistant_with_calls(&[("c2", "grep")]),
            ConversationItem::tool_result("c2", "stale"),
            ConversationItem::tool_result("c2", "fresh"),
        ];
        assert_eq!(dedup_duplicate_tool_results(&mut conv), 2);
        assert_eq!(conv.len(), 5); // 2 assistants + 2 tool_results + 1 user
        assert_matches!(&conv[1], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c1");
            assert_eq!(tr.content.as_ref(), "new");
        });
        assert_matches!(&conv[4], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.tool_call_id, "c2");
            assert_eq!(tr.content.as_ref(), "fresh");
        });
    }

    #[test]
    fn test_dedup_idempotent() {
        let mut conv = vec![
            assistant_with_calls(&[("c1", "read_file")]),
            ConversationItem::tool_result("c1", "cancelled"),
            ConversationItem::tool_result("c1", "real"),
        ];
        assert_eq!(dedup_duplicate_tool_results(&mut conv), 1);
        assert_eq!(conv.len(), 2);
        // Second run should be a no-op.
        assert_eq!(dedup_duplicate_tool_results(&mut conv), 0);
        assert_eq!(conv.len(), 2);
    }

    // ========== strip_images tests ==========

    #[test]
    fn test_strip_images_removes_user_images() {
        let mut req = ConversationRequest::default();
        let mut user = ConversationItem::user("describe this");
        user.add_image("data:image/png;base64,abc123".to_string());
        req.items.push(user);

        let stripped = req.strip_images();
        assert_eq!(stripped.len(), 1);

        // Verify image was replaced with placeholder text
        if let ConversationItem::User(user) = &req.items[0] {
            assert_eq!(user.content.len(), 2); // original text + replaced image
            assert_matches!(&user.content[1], ContentPart::Text { text } => {
                assert!(text.contains("image removed"));
            });
        } else {
            panic!("Expected User item");
        }
    }

    #[test]
    fn test_strip_images_returns_zero_when_no_images() {
        let mut req = ConversationRequest::default();
        req.items.push(ConversationItem::user("just text"));
        req.items.push(ConversationItem::system("system prompt"));
        req.items.push(ConversationItem::assistant("response"));

        let stripped = req.strip_images();
        assert_eq!(stripped.len(), 0);
    }

    #[test]
    fn test_strip_images_leaves_text_unchanged() {
        let mut req = ConversationRequest::default();
        req.items.push(ConversationItem::user("hello world"));

        req.strip_images();

        if let ConversationItem::User(user) = &req.items[0] {
            assert_eq!(user.content.len(), 1);
            assert_matches!(&user.content[0], ContentPart::Text { text } => {
                assert_eq!(text.as_ref(), "hello world");
            });
        } else {
            panic!("Expected User item");
        }
    }

    #[test]
    fn test_strip_images_ignores_system_assistant_tool_items() {
        let mut req = ConversationRequest::default();
        req.items.push(ConversationItem::system("system prompt"));
        req.items.push(ConversationItem::assistant("response"));
        req.items
            .push(ConversationItem::tool_result("call-1", "result text"));

        let stripped = req.strip_images();
        assert_eq!(stripped.len(), 0);

        // Verify nothing was modified
        assert_matches!(&req.items[0], ConversationItem::System(s) => {
            assert_eq!(s.content.as_ref(), "system prompt");
        });
        assert_matches!(&req.items[1], ConversationItem::Assistant(a) => {
            assert_eq!(a.content.as_ref(), "response");
        });
        assert_matches!(&req.items[2], ConversationItem::ToolResult(tr) => {
            assert_eq!(tr.content.as_ref(), "result text");
        });
    }

    #[test]
    fn test_strip_images_mixed_content_only_replaces_images() {
        let mut req = ConversationRequest::default();
        let mut user = ConversationItem::user("look at these");
        user.add_image("data:image/png;base64,img1".to_string());
        req.items.push(user);

        req.strip_images();

        if let ConversationItem::User(user) = &req.items[0] {
            assert_eq!(user.content.len(), 2);
            // Text part preserved
            assert_matches!(&user.content[0], ContentPart::Text { text } => {
                assert_eq!(text.as_ref(), "look at these");
            });
            // Image part replaced
            assert_matches!(&user.content[1], ContentPart::Text { text } => {
                assert!(text.contains("image removed"));
            });
        } else {
            panic!("Expected User item");
        }
    }

    #[test]
    fn test_strip_images_multiple_user_items_with_images() {
        let mut req = ConversationRequest::default();

        let mut user1 = ConversationItem::user("first");
        user1.add_image("data:image/png;base64,aaa".to_string());
        user1.add_image("data:image/png;base64,bbb".to_string());
        req.items.push(user1);

        req.items.push(ConversationItem::assistant("ok"));

        let mut user2 = ConversationItem::user("second");
        user2.add_image("data:image/png;base64,ccc".to_string());
        req.items.push(user2);

        let stripped = req.strip_images();
        assert_eq!(stripped.len(), 3);
    }

    /// The URL-scoped strip: listed URLs are stripped from both part kinds
    /// (User images → placeholder, ToolResult images removed), unlisted
    /// images survive, and the count reflects parts stripped.
    #[test]
    fn test_strip_images_by_url_strips_only_listed_urls() {
        let listed: Arc<str> = "data:image/png;base64,aaa".into();
        let mut user = ConversationItem::user("look");
        user.add_image(listed.to_string());
        user.add_image("data:image/png;base64,unlisted".to_string());
        let mut items = vec![
            user,
            ConversationItem::tool_result_with_images(
                "call_1",
                "read photo.png",
                vec![
                    ContentPart::Image {
                        url: listed.clone(),
                    },
                    ContentPart::Image {
                        url: "data:image/png;base64,unlisted".into(),
                    },
                ],
            ),
        ];

        assert_eq!(strip_images_by_url(&mut items, &[listed]), 2);

        // The whole safety case for persisting via `replace_history`: an
        // in-place strip never changes item count or ordering.
        assert_eq!(items.len(), 2, "strip must never add or remove items");

        let ConversationItem::User(u) = &items[0] else {
            panic!("expected User");
        };
        assert!(
            u.content.iter().any(|p| matches!(
                p,
                ContentPart::Text { text } if text.as_ref() == IMAGE_STRIP_PLACEHOLDER
            )),
            "listed user image must be replaced by the strip placeholder: {:?}",
            u.content
        );
        let user_image_urls: Vec<_> = u
            .content
            .iter()
            .filter_map(|p| match p {
                ContentPart::Image { url } => Some(url.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(
            user_image_urls,
            ["data:image/png;base64,unlisted"],
            "listed user image replaced, unlisted survives"
        );
        let ConversationItem::ToolResult(t) = &items[1] else {
            panic!("expected ToolResult");
        };
        assert!(
            matches!(&t.images[..], [ContentPart::Image { url }] if url.contains("unlisted")),
            "listed tool image removed, unlisted survives: {:?}",
            t.images
        );
    }

    // ========== prepare_images_for_codex tests ==========

    #[test]
    fn prepare_images_for_codex_replaces_invalid_base64_tool_output() {
        // Unpadded / corrupt payloads match the live Codex 400:
        // Invalid 'input[N].output[M].image_url' … invalid base64-encoded value
        let mut req = ConversationRequest::from_items(vec![
            ConversationItem::tool_result_with_ordered_content(
                "call-wait",
                vec![
                    CustomToolOutputContent::text("before"),
                    CustomToolOutputContent::image(
                        "data:image/png;base64,%%%",
                        CustomToolOutputImageDetail::High,
                    ),
                    CustomToolOutputContent::image(
                        "data:image/png;base64,AAA", // invalid padding
                        CustomToolOutputImageDetail::Original,
                    ),
                    CustomToolOutputContent::text("after"),
                ],
            ),
            ConversationItem::custom_tool_output(CustomToolOutputItem::new(
                "call-exec",
                [CustomToolOutputContent::image(
                    "https://example.com/remote.png",
                    CustomToolOutputImageDetail::High,
                )],
            )),
        ]);

        let prepared = req.prepare_images_for_codex();
        assert_eq!(prepared, 3);

        let ConversationItem::ToolResult(result) = &req.items[0] else {
            panic!("expected ToolResult");
        };
        assert_matches!(
            &result.ordered_content[..],
            [
                CustomToolOutputContent::Text { .. },
                CustomToolOutputContent::Text { text: t1 },
                CustomToolOutputContent::Text { text: t2 },
                CustomToolOutputContent::Text { .. },
            ] if t1.as_ref() == CODEX_IMAGE_PROCESSING_ERROR_PLACEHOLDER
                && t2.as_ref() == CODEX_IMAGE_PROCESSING_ERROR_PLACEHOLDER
        );

        let ConversationItem::CustomToolOutput(output) = &req.items[1] else {
            panic!("expected CustomToolOutput");
        };
        assert_matches!(
            &output.content[..],
            [CustomToolOutputContent::Text { text }]
                if text.as_ref() == CODEX_REMOTE_IMAGE_URL_PLACEHOLDER
        );

        // Wire body must not retain any input_image for these items.
        let wire = serde_json::to_value(rs::CreateResponse::from(&req)).unwrap();
        let input = wire["input"].as_array().unwrap();
        for item in input {
            if let Some(output) = item.get("output").and_then(|v| v.as_array()) {
                for part in output {
                    assert_ne!(
                        part.get("type").and_then(|t| t.as_str()),
                        Some("input_image"),
                        "invalid images must not reach the wire: {part}"
                    );
                }
            }
        }
    }

    #[test]
    fn prepare_images_for_codex_keeps_valid_padded_data_url() {
        use base64::Engine as _;
        // Minimal 1x1 PNG (same fixture used by Code Mode / Codex tests).
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
        // Sanity: STANDARD accepts this payload.
        base64::engine::general_purpose::STANDARD
            .decode(png_b64)
            .expect("fixture base64");
        let good = format!("data:image/png;base64,{png_b64}");

        let mut req = ConversationRequest::from_items(vec![
            ConversationItem::tool_result_with_ordered_content(
                "call-1",
                vec![CustomToolOutputContent::image(
                    good.clone(),
                    CustomToolOutputImageDetail::High,
                )],
            ),
        ]);
        assert_eq!(req.prepare_images_for_codex(), 0);
        assert_matches!(
            &req.items[0],
            ConversationItem::ToolResult(r)
                if matches!(
                    &r.ordered_content[..],
                    [CustomToolOutputContent::Image { url, .. }] if url.as_ref() == good
                )
        );
    }

    #[test]
    fn prepare_images_for_codex_rejects_detail_low() {
        use base64::Engine as _;
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
        base64::engine::general_purpose::STANDARD
            .decode(png_b64)
            .unwrap();
        let good = format!("data:image/png;base64,{png_b64}");
        let mut req = ConversationRequest::from_items(vec![ConversationItem::custom_tool_output(
            CustomToolOutputItem::new(
                "call-exec",
                [CustomToolOutputContent::image(
                    good,
                    CustomToolOutputImageDetail::Low,
                )],
            ),
        )]);
        assert_eq!(req.prepare_images_for_codex(), 1);
        assert_matches!(
            &req.items[0],
            ConversationItem::CustomToolOutput(o)
                if matches!(
                    &o.content[..],
                    [CustomToolOutputContent::Text { text }]
                        if text.as_ref() == CODEX_UNSUPPORTED_LOW_DETAIL_PLACEHOLDER
                )
        );
    }

    // ── Tool result with images tests ──────────────────────────────────────────

    #[test]
    fn test_tool_result_with_images_to_responses_api() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("System"),
            ConversationItem::user("Read this image"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_1".into(),
                name: "read_file".to_string(),
                arguments: r#"{"target_file": "photo.png"}"#.into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result_with_images(
                "call_1",
                "Read image file: photo.png",
                vec![ContentPart::Image {
                    url: "data:image/png;base64,iVBOR".into(),
                }],
            ),
        ]);

        let responses_req: rs::CreateResponse = (&req).into();

        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        let fco_items: Vec<_> = items
            .iter()
            .filter_map(|item| {
                if let rs::InputItem::Item(rs::Item::FunctionCallOutput(fco)) = item {
                    Some(fco)
                } else {
                    None
                }
            })
            .collect();

        assert_eq!(fco_items.len(), 1);
        assert_eq!(fco_items[0].call_id, "call_1");

        // Should be Content variant, not Text
        let rs::FunctionCallOutput::Content(parts) = &fco_items[0].output else {
            panic!("Expected Content output with images, got Text");
        };
        assert_eq!(parts.len(), 2, "Expected text + 1 image");
        assert!(
            matches!(&parts[0], rs::InputContent::InputText(t) if t.text == "Read image file: photo.png")
        );
        assert!(
            matches!(&parts[1], rs::InputContent::InputImage(img) if img.image_url.as_deref() == Some("data:image/png;base64,iVBOR"))
        );
    }

    #[test]
    fn test_tool_result_without_images_stays_text() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::user("Run ls"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_1".into(),
                name: "bash".to_string(),
                arguments: r#"{"command": "ls"}"#.into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_1", "file1.txt\nfile2.txt"),
        ]);

        let responses_req: rs::CreateResponse = (&req).into();
        let rs::InputParam::Items(items) = responses_req.input else {
            panic!("Expected Items input");
        };
        let fco = items
            .iter()
            .find_map(|item| {
                if let rs::InputItem::Item(rs::Item::FunctionCallOutput(fco)) = item {
                    Some(fco)
                } else {
                    None
                }
            })
            .unwrap();

        // Should still be Text variant when no images
        assert!(
            matches!(&fco.output, rs::FunctionCallOutput::Text(t) if t == "file1.txt\nfile2.txt")
        );
    }

    #[test]
    fn test_tool_result_with_images_to_chat_completions() {
        let item = ConversationItem::tool_result_with_images(
            "call_1",
            "Read image file: photo.png",
            vec![ContentPart::Image {
                url: "data:image/png;base64,iVBOR".into(),
            }],
        );

        let msg = conversation_item_to_chat_message(item);
        assert_eq!(msg.role, Role::Tool);
        assert_eq!(msg.tool_call_id, Some("call_1".to_string()));

        // Should be Blocks, not Text
        let MessageContent::Blocks(blocks) = &msg.content else {
            panic!(
                "Expected Blocks content for image tool result, got {:?}",
                msg.content
            );
        };
        assert_eq!(blocks.len(), 2);
        assert!(
            matches!(&blocks[0], ChatContentBlock::Text { text } if text == "Read image file: photo.png")
        );
        assert!(
            matches!(&blocks[1], ChatContentBlock::ImageUrl { image_url } if image_url.url == "data:image/png;base64,iVBOR")
        );
    }

    #[test]
    fn test_tool_result_with_images_to_anthropic() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::user("Read this"),
            ConversationItem::Assistant(AssistantItem {
                content: String::new().into(),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "read_file".to_string(),
                    arguments: "{}".into(),
                    thought_signature: None,
                }],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            ConversationItem::tool_result_with_images(
                "call_1",
                "Read image file: photo.png",
                vec![ContentPart::Image {
                    url: "data:image/png;base64,iVBOR".into(),
                }],
            ),
        ]);

        let messages_req = build_messages_request(&req);

        // Find the user message that contains the tool result
        // (Anthropic wraps tool results in user messages)
        let tool_result_msg = messages_req
            .messages
            .iter()
            .find(|m| {
                if let crate::messages::MessageContent::Blocks(blocks) = &m.content {
                    blocks
                        .iter()
                        .any(|b| matches!(b, crate::messages::ContentBlock::ToolResult { .. }))
                } else {
                    false
                }
            })
            .expect("Expected a message with ToolResult block");

        let crate::messages::MessageContent::Blocks(blocks) = &tool_result_msg.content else {
            panic!("Expected Blocks");
        };
        let tool_result_block = blocks
            .iter()
            .find_map(|b| {
                if let crate::messages::ContentBlock::ToolResult { content, .. } = b {
                    Some(content)
                } else {
                    None
                }
            })
            .unwrap();

        // Should be Blocks variant with text + image, not Text
        let crate::messages::ToolResultContent::Blocks(inner) = tool_result_block else {
            panic!("Expected ToolResultContent::Blocks, got Text");
        };
        assert_eq!(inner.len(), 2);
        assert!(
            matches!(&inner[0], crate::messages::ContentBlock::Text { text, .. } if text == "Read image file: photo.png")
        );
        assert!(
            matches!(&inner[1], crate::messages::ContentBlock::Image { source: crate::messages::ImageSource::Base64 { media_type, data }, .. } if media_type == "image/png" && data == "iVBOR")
        );
    }

    #[test]
    fn test_strip_images_clears_tool_result_images() {
        let mut req = ConversationRequest::default();
        req.items.push(ConversationItem::tool_result_with_images(
            "call_1",
            "Read image file: photo.png",
            vec![
                ContentPart::Image {
                    url: "data:image/png;base64,aaa".into(),
                },
                ContentPart::Image {
                    url: "data:image/png;base64,bbb".into(),
                },
            ],
        ));

        let stripped = req.strip_images();
        assert_eq!(stripped.len(), 2);

        // Images should be cleared
        if let ConversationItem::ToolResult(t) = &req.items[0] {
            assert!(t.images.is_empty(), "images should be cleared after strip");
            assert_eq!(
                t.content.as_ref(),
                "Read image file: photo.png",
                "text content preserved"
            );
        } else {
            panic!("Expected ToolResult");
        }
    }

    #[test]
    fn test_tool_result_with_images_serde_round_trip() {
        let item = ConversationItem::tool_result_with_images(
            "call_1",
            "Read image file: photo.png",
            vec![ContentPart::Image {
                url: "data:image/png;base64,iVBOR".into(),
            }],
        );
        let json = serde_json::to_string(&item).expect("serialize");
        let back: ConversationItem = serde_json::from_str(&json).expect("deserialize");

        if let ConversationItem::ToolResult(t) = &back {
            assert_eq!(t.images.len(), 1);
            assert!(matches!(&t.images[0], ContentPart::Image { url } if url.contains("iVBOR")));
        } else {
            panic!("Expected ToolResult");
        }
    }

    #[test]
    fn test_tool_result_without_images_serde_omits_field() {
        let item = ConversationItem::tool_result("call_1", "just text");
        let json = serde_json::to_string(&item).expect("serialize");
        // "images" key should not appear in JSON when empty
        assert!(
            !json.contains("images"),
            "empty images should be omitted: {json}"
        );

        let back: ConversationItem = serde_json::from_str(&json).expect("deserialize");
        if let ConversationItem::ToolResult(t) = &back {
            assert!(t.images.is_empty());
        } else {
            panic!("Expected ToolResult");
        }
    }

    // ── SyntheticReason tests ─────────────────────────────────────────────────

    /// Historical `doom_loop_warning` tags deserialize as Unknown after removal.
    #[test]
    fn historical_doom_loop_warning_deserializes_as_unknown() {
        let json = serde_json::json!({
            "type": "user",
            "content": [{"type": "text", "text": "legacy"}],
            "synthetic_reason": "doom_loop_warning"
        });
        let item: ConversationItem = serde_json::from_value(json).expect("deserialize");
        if let ConversationItem::User(u) = item {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::Unknown));
        } else {
            panic!("expected User variant");
        }
    }

    #[test]
    fn working_directory_switch_round_trips_generation() {
        let item = ConversationItem::working_directory_switch("moved", 7);
        let json = serde_json::to_value(&item).expect("serialize");
        assert_eq!(json["synthetic_reason"], "working_directory_switch");
        assert_eq!(json["cwd_generation"], 7);
        let back: ConversationItem = serde_json::from_value(json).expect("deserialize");
        assert_eq!(back.working_directory_switch_generation(), Some(7));
    }

    #[test]
    fn legacy_user_defaults_cwd_generation_to_none() {
        let item: ConversationItem = serde_json::from_value(serde_json::json!({
            "type": "user",
            "content": [{"type": "text", "text": "hello"}],
            "synthetic_reason": "system_reminder"
        }))
        .expect("deserialize legacy user");
        let ConversationItem::User(user) = item else {
            panic!("expected user");
        };
        assert!(user.cwd_generation.is_none());
    }

    /// `synthetic_reason` round-trips through JSON.  Old sessions that omit
    /// the field entirely deserialize as `None` (via `#[serde(default)]`);
    /// sessions with the field preserve the value.
    #[test]
    fn synthetic_reason_json_roundtrip() {
        // New: has synthetic_reason.
        let item = ConversationItem::system_reminder("test");
        let json = serde_json::to_value(&item).expect("serialize");
        assert_eq!(
            json["synthetic_reason"],
            serde_json::json!("system_reminder"),
            "synthetic_reason must serialize as snake_case string"
        );
        let back: ConversationItem = serde_json::from_value(json).expect("deserialize");
        if let ConversationItem::User(u) = back {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::SystemReminder));
        } else {
            panic!("expected User variant after round-trip");
        }

        // Old JSONL without the field must deserialize as None.
        let old_json = serde_json::json!({
            "type": "user",
            "content": [{"type": "text", "text": "hello"}]
        });
        let old: ConversationItem = serde_json::from_value(old_json).expect("deserialize old");
        if let ConversationItem::User(u) = old {
            assert!(
                u.synthetic_reason.is_none(),
                "old sessions without synthetic_reason must deserialize as None"
            );
        } else {
            panic!("expected User variant for old JSON");
        }
    }

    /// Real user messages must NOT serialize the `synthetic_reason` key at all
    /// (ensured by `skip_serializing_if = "Option::is_none"`).
    #[test]
    fn real_user_message_omits_synthetic_reason_key() {
        let item = ConversationItem::user("hello");
        let json = serde_json::to_value(&item).expect("serialize");
        assert!(
            json.get("synthetic_reason").is_none(),
            "real user messages must not include synthetic_reason in JSON"
        );
    }

    // -----------------------------------------------------------------------
    // user_meta / CompactionMeta tests
    // -----------------------------------------------------------------------

    #[test]
    fn user_meta_tagged_correctly() {
        let item = ConversationItem::user_meta("file contents here");
        if let ConversationItem::User(u) = item {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::CompactionMeta));
        } else {
            panic!("expected User variant");
        }
    }

    #[test]
    fn user_meta_content_preserved() {
        let text = "  1→use jwt::Claims;";
        let item = ConversationItem::user_meta(text);
        assert_eq!(item.text_content(), text);
    }

    #[test]
    fn user_meta_serde_roundtrip() {
        let item = ConversationItem::user_meta("test");
        let json = serde_json::to_value(&item).expect("serialize");
        assert_eq!(
            json["synthetic_reason"],
            serde_json::json!("compaction_meta")
        );
        let back: ConversationItem = serde_json::from_value(json).expect("deserialize");
        if let ConversationItem::User(u) = back {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::CompactionMeta));
        } else {
            panic!("expected User variant after round-trip");
        }
    }

    #[test]
    fn system_reminder_tagged_correctly() {
        let item = ConversationItem::system_reminder("<system-reminder>test</system-reminder>");
        if let ConversationItem::User(u) = item {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::SystemReminder));
        } else {
            panic!("expected User variant");
        }
    }

    #[test]
    fn system_reminder_serde_roundtrip() {
        let item = ConversationItem::system_reminder("test");
        let json = serde_json::to_value(&item).expect("serialize");
        assert_eq!(
            json["synthetic_reason"],
            serde_json::json!("system_reminder")
        );
        let back: ConversationItem = serde_json::from_value(json).expect("deserialize");
        if let ConversationItem::User(u) = back {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::SystemReminder));
        } else {
            panic!("expected User variant after round-trip");
        }
    }

    #[test]
    fn auto_continue_tagged_correctly() {
        let item = ConversationItem::auto_continue("keep going");
        if let ConversationItem::User(u) = item {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::AutoContinue));
        } else {
            panic!("expected User variant");
        }
    }

    #[test]
    fn auto_continue_serde_roundtrip() {
        let item = ConversationItem::auto_continue("keep going");
        let json = serde_json::to_value(&item).expect("serialize");
        assert_eq!(json["synthetic_reason"], serde_json::json!("auto_continue"));
        let back: ConversationItem = serde_json::from_value(json).expect("deserialize");
        if let ConversationItem::User(u) = back {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::AutoContinue));
        } else {
            panic!("expected User variant after round-trip");
        }
    }

    #[test]
    fn auto_recovery_tagged_correctly() {
        let item = ConversationItem::auto_recovery("try again");
        if let ConversationItem::User(u) = item {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::AutoRecovery));
        } else {
            panic!("expected User variant");
        }
    }

    #[test]
    fn auto_recovery_serde_roundtrip() {
        let item = ConversationItem::auto_recovery("try again");
        let json = serde_json::to_value(&item).expect("serialize");
        assert_eq!(json["synthetic_reason"], serde_json::json!("auto_recovery"));
        let back: ConversationItem = serde_json::from_value(json).expect("deserialize");
        if let ConversationItem::User(u) = back {
            assert_eq!(u.synthetic_reason, Some(SyntheticReason::AutoRecovery));
        } else {
            panic!("expected User variant after round-trip");
        }
    }

    /// `project_instructions` must be tagged with `ProjectInstructions` and
    /// preserve the text intact in a single `ContentPart::Text` part.
    #[test]
    fn project_instructions_tagged_correctly() {
        let item = ConversationItem::project_instructions("foo");
        if let ConversationItem::User(u) = item {
            assert_eq!(
                u.synthetic_reason,
                Some(SyntheticReason::ProjectInstructions),
                "project_instructions must carry SyntheticReason::ProjectInstructions"
            );
            match u.content.as_slice() {
                [ContentPart::Text { text }] => {
                    assert_eq!(
                        text.as_ref(),
                        "foo",
                        "text content must be preserved verbatim"
                    );
                }
                other => panic!("expected single text part, got {other:?}"),
            }
        } else {
            panic!("expected User variant");
        }
    }

    /// The text content of a project-instructions message is preserved
    /// unchanged through `text_content()`.
    #[test]
    fn project_instructions_content_preserved() {
        let text = "# AGENTS.md\n\nProject conventions go here.";
        let item = ConversationItem::project_instructions(text);
        assert_eq!(item.text_content(), text);
    }

    /// Serializes to snake_case `"project_instructions"` and round-trips
    /// back to the same variant.
    #[test]
    fn project_instructions_serde_roundtrip() {
        let item = ConversationItem::project_instructions("AGENTS.md body");
        let json = serde_json::to_value(&item).expect("serialize");
        assert_eq!(
            json["synthetic_reason"],
            serde_json::json!("project_instructions"),
            "synthetic_reason must serialize as snake_case string"
        );
        let back: ConversationItem = serde_json::from_value(json).expect("deserialize");
        if let ConversationItem::User(u) = back {
            assert_eq!(
                u.synthetic_reason,
                Some(SyntheticReason::ProjectInstructions)
            );
        } else {
            panic!("expected User variant after round-trip");
        }
    }

    /// Forward-compat regression guard for the `#[serde(other)]` arm:
    /// payloads from newer clients with an unknown `synthetic_reason` value
    /// must deserialize as `Some(SyntheticReason::Unknown)` rather than
    /// failing.
    #[test]
    fn unknown_synthetic_reason_deserializes_for_forward_compat() {
        let payload = serde_json::json!({
            "type": "user",
            "content": [{"type": "text", "text": "hello"}],
            "synthetic_reason": "some_future_variant"
        });
        let item: ConversationItem =
            serde_json::from_value(payload).expect("deserialize forward-compat payload");
        if let ConversationItem::User(u) = item {
            assert_eq!(
                u.synthetic_reason,
                Some(SyntheticReason::Unknown),
                "unknown variants must round-trip through the #[serde(other)] arm"
            );
        } else {
            panic!("expected User variant");
        }
    }

    #[test]
    fn responses_api_conversion_preserves_model_fingerprint() {
        use std::collections::HashMap;

        let mut metadata = HashMap::new();
        metadata.insert("system_fingerprint".into(), "fp_abc123".into());

        let response = rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 0,
            completed_at: None,
            error: None,
            id: "resp_test".into(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: Some(metadata),
            model: "grok-4.5".into(),
            object: "response".into(),
            output: vec![rs::OutputItem::Message(rs::OutputMessage {
                content: vec![rs::OutputMessageContent::OutputText(
                    rs::OutputTextContent {
                        text: "hello".into(),
                        annotations: vec![],
                        logprobs: None,
                    },
                )],
                id: "msg_test".into(),
                role: rs::AssistantRole::Assistant,
                status: rs::OutputStatus::Completed,
            })],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        };

        let items = response_to_conversation_items(response);
        let item = items
            .into_iter()
            .next_back()
            .expect("response produces at least a trailing Assistant");
        assert_matches!(item, ConversationItem::Assistant(ref a) => {
            assert_eq!(a.model_fingerprint.as_deref(), Some("fp_abc123"));
            assert_eq!(a.model_id.as_deref(), Some("grok-4.5"));
            assert_eq!(a.content.as_ref(), "hello");
        });
    }

    fn make_response(message: ConversationItem) -> ConversationResponse {
        ConversationResponse {
            items: vec![message],
            stop_reason: Some(StopReason::Stop),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        }
    }

    #[test]
    fn empty_reason_none_when_has_content() {
        let resp = make_response(ConversationItem::assistant("hello"));
        assert!(resp.empty_reason().is_none());
        assert!(!resp.is_empty());
    }

    #[test]
    fn empty_reason_none_when_has_tool_calls() {
        let resp = make_response(ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: "tc1".into(),
            name: "read_file".into(),
            arguments: "{}".into(),
            thought_signature: None,
        }]));
        assert!(resp.empty_reason().is_none());
        assert!(!resp.is_empty());
    }

    #[test]
    fn empty_reason_reasoning_only() {
        // A response with a Reasoning sibling but empty Assistant content
        // is classified as ReasoningOnly so the retry logic resamples.
        let response = ConversationResponse {
            items: vec![
                ConversationItem::Reasoning(rs::ReasoningItem {
                    id: "r1".to_string(),
                    summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                        text: "thinking but no text output".to_string(),
                    })],
                    content: None,
                    encrypted_content: None,
                    status: None,
                }),
                ConversationItem::Assistant(AssistantItem {
                    content: String::new().into(),
                    tool_calls: Vec::new(),
                    model_id: None,
                    model_fingerprint: None,
                    reasoning_effort: None,
                }),
            ],
            stop_reason: Some(StopReason::Stop),
            usage: None,
            cost_usd_ticks: None,
            message_chunks_emitted: 0,
            doom_loop_signals: Vec::new(),
            stop_message: None,
            message_id: None,
            raw_stop_reason: None,
            stop_sequence: None,
        };
        assert_eq!(
            response.empty_reason(),
            Some(crate::error::EmptyReason::ReasoningOnly)
        );
        assert!(response.is_empty());
    }

    #[test]
    fn empty_reason_no_visible_content() {
        let resp = make_response(ConversationItem::assistant(""));
        assert_eq!(
            resp.empty_reason(),
            Some(crate::error::EmptyReason::NoVisibleContent)
        );
        assert!(resp.is_empty());
    }

    #[test]
    fn empty_reason_non_assistant_returns_no_visible_content() {
        let resp = make_response(ConversationItem::tool_result("tc1", "result"));
        assert_eq!(
            resp.empty_reason(),
            Some(crate::error::EmptyReason::NoVisibleContent)
        );
    }

    #[test]
    fn length_policy_verdict_gate() {
        let length = |item: ConversationItem| {
            let mut r = make_response(item);
            r.stop_reason = Some(StopReason::Length);
            r
        };
        let call = |arguments: &str| ToolCall {
            id: "tc1".into(),
            name: "do_thing".into(),
            arguments: arguments.into(),
            thought_signature: None,
        };
        let text = length(ConversationItem::assistant("partial"));
        let empty = length(ConversationItem::assistant(""));
        let complete_tools = length(ConversationItem::assistant_tool_calls(vec![call(
            "{\"x\": 1}",
        )]));
        let empty_args_tools = length(ConversationItem::assistant_tool_calls(vec![call("")]));
        let truncated_tools = length(ConversationItem::assistant_tool_calls(vec![call(
            "{\"x\": \"trunc",
        )]));
        let mixed_tools = length(ConversationItem::assistant_tool_calls(vec![
            call("{\"x\": 1}"),
            call("{\"x\": \"trunc"),
        ]));
        let stop = make_response(ConversationItem::assistant("done"));

        assert_eq!(LengthPolicy::default(), LengthPolicy::CompleteToolCalls);

        assert_eq!(LengthPolicy::Fail.verdict(&text), LengthVerdict::Fail);
        assert_eq!(
            LengthPolicy::Fail.verdict(&complete_tools),
            LengthVerdict::Fail
        );
        assert_eq!(LengthPolicy::Fail.verdict(&stop), LengthVerdict::Pass);

        assert_eq!(
            LengthPolicy::CompleteToolCalls.verdict(&complete_tools),
            LengthVerdict::SalvageToolCalls
        );
        assert_eq!(
            LengthPolicy::CompleteToolCalls.verdict(&empty_args_tools),
            LengthVerdict::SalvageToolCalls
        );
        assert_eq!(
            LengthPolicy::CompleteToolCalls.verdict(&truncated_tools),
            LengthVerdict::Fail
        );
        assert_eq!(
            LengthPolicy::CompleteToolCalls.verdict(&mixed_tools),
            LengthVerdict::Fail
        );
        assert_eq!(
            LengthPolicy::CompleteToolCalls.verdict(&text),
            LengthVerdict::Fail
        );
        assert_eq!(
            LengthPolicy::CompleteToolCalls.verdict(&empty),
            LengthVerdict::Fail
        );
        assert_eq!(
            LengthPolicy::CompleteToolCalls.verdict(&stop),
            LengthVerdict::Pass
        );

        assert_eq!(
            LengthPolicy::CompletePartial.verdict(&text),
            LengthVerdict::Salvage
        );
        assert_eq!(
            LengthPolicy::CompletePartial.verdict(&empty),
            LengthVerdict::Fail
        );
        assert_eq!(
            LengthPolicy::CompletePartial.verdict(&complete_tools),
            LengthVerdict::SalvageToolCalls
        );
        assert_eq!(
            LengthPolicy::CompletePartial.verdict(&truncated_tools),
            LengthVerdict::Fail
        );
        assert_eq!(
            LengthPolicy::CompletePartial.verdict(&stop),
            LengthVerdict::Pass
        );
    }

    #[test]
    fn stop_reason_as_str_matches_serde() {
        assert_eq!(StopReason::Stop.as_str(), "stop");
        assert_eq!(StopReason::Length.as_str(), "length");
        assert_eq!(StopReason::ToolCalls.as_str(), "tool_calls");
        assert_eq!(StopReason::ContentFilter.as_str(), "content_filter");
    }

    // ============================================================================
    // Reasoning-as-sibling regression tests
    //
    // These pin the invariants that motivated this refactor:
    //
    // 1. `tco_*` reasoning items from parallel backend tool calls round-trip
    //    losslessly as N sibling `Reasoning` items (a prior data-loss
    //    bug — was last-write-wins on `AssistantItem.reasoning`).
    //
    // 2. Multi-turn conversations preserve emission order
    //    `[Sys, U1, R, BTC*, A1, U2, R, BTC*, A2, ...]` rather than
    //    `[Sys, U1, ..., UN, R*, A*]` (a prior ordering bug that
    //    torched the server-side prefix cache).
    //
    // 3. `conversation_to_chat_messages` folds preceding Reasoning siblings
    //    into the next assistant's `reasoning_content` for the
    //    chat-completions wire path.
    //
    // 4. `patch_reasoning_text_types` injects the `type: "reasoning_text"`
    //    discriminator on nested `content[]` items that async-openai's
    //    derived Serialize omits.
    // ============================================================================

    #[test]
    fn multi_tco_reasoning_items_round_trip_as_siblings() {
        let make_reasoning = |suffix: &str, summary: &str, encrypted: Option<&str>| {
            rs::OutputItem::Reasoning(rs::ReasoningItem {
                id: format!("rs_resp123_{suffix}"),
                summary: if summary.is_empty() {
                    vec![]
                } else {
                    vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                        text: summary.to_string(),
                    })]
                },
                content: None,
                encrypted_content: encrypted.map(str::to_owned),
                status: Some(rs::OutputStatus::Completed),
            })
        };
        let make_tco = |suffix: &str| {
            rs::OutputItem::Reasoning(rs::ReasoningItem {
                id: format!("tco_resp123_call-{suffix}"),
                summary: vec![],
                content: None,
                encrypted_content: Some(format!("enc_blob_{suffix}")),
                status: Some(rs::OutputStatus::Completed),
            })
        };
        let make_ws = |suffix: &str, query: &str| {
            rs::OutputItem::WebSearchCall(rs::WebSearchToolCall {
                id: format!("ws_resp123_{suffix}"),
                status: rs::WebSearchToolCallStatus::Completed,
                action: rs::WebSearchToolCallAction::Search(rs::WebSearchActionSearch {
                    query: query.to_string(),
                    sources: Some(vec![]),
                }),
            })
        };

        let response = rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 0,
            completed_at: None,
            error: None,
            id: "resp123".to_string(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "grok-build".to_string(),
            object: "response".to_string(),
            output: vec![
                make_reasoning("a", "thinking pre-search", None),
                make_ws("5", "capybara facts"),
                make_ws("6", "wombat habitat"),
                make_tco("5"),
                make_tco("6"),
                make_reasoning("b", "follow-up thinking", None),
                make_ws("7", "platypus venom"),
                make_tco("7"),
            ],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        };

        let items = response_to_conversation_items(response);

        // Five reasoning siblings: 2 real `rs_*` + 3 encrypted `tco_*`.
        let reasoning_ids: Vec<&str> = items
            .iter()
            .filter_map(|i| match i {
                ConversationItem::Reasoning(r) => Some(r.id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            reasoning_ids,
            vec![
                "rs_resp123_a",
                "tco_resp123_call-5",
                "tco_resp123_call-6",
                "rs_resp123_b",
                "tco_resp123_call-7",
            ],
            "every reasoning item — including all 3 tco_* — must round-trip in emission order"
        );

        // Exactly one trailing Assistant.
        assert!(matches!(items.last(), Some(ConversationItem::Assistant(_))));

        // Backend tool calls preserved in order.
        let bt_count = items
            .iter()
            .filter(|i| matches!(i, ConversationItem::BackendToolCall(_)))
            .count();
        assert_eq!(bt_count, 3);
    }

    #[test]
    fn build_responses_input_preserves_multi_turn_ordering() {
        // 4-turn conversation where each assistant turn carries reasoning.
        // The wire-level item order must be
        //     [Sys, U1, R, A1, U2, R, A2, U3, R, A3, U4, R, A4, U5]
        // and NOT the buggy
        //     [Sys, U1, U2, U3, U4, U5, R, A1, R, A2, ...]
        // which would shift the cache prefix every turn.
        fn r(text: &str) -> ConversationItem {
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: text.to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: text.to_string(),
                })],
                content: None,
                encrypted_content: Some(format!("enc_{text}")),
                status: None,
            })
        }
        let items: Vec<ConversationItem> = vec![
            ConversationItem::system("you are helpful"),
            ConversationItem::user("u1"),
            r("r1"),
            ConversationItem::assistant("a1"),
            ConversationItem::user("u2"),
            r("r2"),
            ConversationItem::assistant("a2"),
            ConversationItem::user("u3"),
            r("r3"),
            ConversationItem::assistant("a3"),
            ConversationItem::user("u4"),
            r("r4"),
            ConversationItem::assistant("a4"),
            ConversationItem::user("u5"),
        ];

        let req = ConversationRequest::from_items(items);
        let input = build_responses_input(&req);
        let rs::InputParam::Items(wire_items) = input else {
            panic!("expected Items input");
        };

        // Walk the wire items and verify the expected pattern.
        // Roles per wire item: System, User, Reasoning(role=Assistant),
        // Assistant, User, Reasoning, Assistant, ...
        let kinds: Vec<&'static str> = wire_items
            .iter()
            .map(|w| match w {
                rs::InputItem::EasyMessage(m) => match m.role {
                    rs::Role::System => "Sys",
                    rs::Role::User => "U",
                    rs::Role::Assistant => "A",
                    _ => "other",
                },
                rs::InputItem::Item(rs::Item::Reasoning(_)) => "R",
                _ => "other",
            })
            .collect();
        assert_eq!(
            kinds,
            vec![
                "Sys", "U", "R", "A", "U", "R", "A", "U", "R", "A", "U", "R", "A", "U",
            ],
            "multi-turn ordering must preserve interleaved Reasoning ↔ Assistant per turn"
        );
    }

    #[test]
    fn conversation_to_chat_messages_folds_reasoning_into_following_assistant() {
        let items = vec![
            ConversationItem::user("hi"),
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r1".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: "thinking step 1".to_string(),
                })],
                content: None,
                encrypted_content: None,
                status: None,
            }),
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r2".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: "thinking step 2".to_string(),
                })],
                content: None,
                encrypted_content: None,
                status: None,
            }),
            ConversationItem::assistant("answer"),
        ];

        let msgs = conversation_to_chat_messages(items);
        assert_eq!(msgs.len(), 2, "user + assistant; reasoning items folded");
        assert_eq!(msgs[0].role, Role::User);
        assert_eq!(msgs[1].role, Role::Assistant);
        assert_eq!(msgs[1].text_content(), "answer");
        assert_eq!(
            msgs[1].reasoning_content.as_deref(),
            Some("thinking step 1\n\nthinking step 2"),
            "reasoning text joined as paragraphs and attached to the assistant"
        );
    }

    #[test]
    fn conversation_to_chat_messages_drops_trailing_reasoning() {
        let items = vec![
            ConversationItem::user("hi"),
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r1".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: "abandoned thinking".to_string(),
                })],
                content: None,
                encrypted_content: None,
                status: None,
            }),
        ];
        let msgs = conversation_to_chat_messages(items);
        assert_eq!(
            msgs.len(),
            1,
            "trailing reasoning has no assistant to attach to"
        );
        assert_eq!(msgs[0].role, Role::User);
    }

    #[test]
    fn conversation_to_chat_messages_folds_reasoning_across_backend_tool_call() {
        // The canonical post-tool-call ordering is
        // `[..., Reasoning, BackendToolCall, Assistant]` (e.g. a web_search
        // turn). The BackendToolCall is emitted as its own synthetic assistant
        // message, but it must NOT drop the pending reasoning: the reasoning
        // belongs to the same turn and folds onto the following assistant's
        // `reasoning_content`, matching the Responses API path
        // (`build_responses_input_preserves_multi_turn_ordering`).
        let items = vec![
            ConversationItem::user("hi"),
            reasoning_sibling("r1", "thinking before search", None),
            ConversationItem::BackendToolCall(BackendToolCallItem {
                kind: BackendToolKind::WebSearch(rs::WebSearchToolCall {
                    id: "ws_1".to_string(),
                    status: rs::WebSearchToolCallStatus::Completed,
                    action: rs::WebSearchToolCallAction::Search(rs::WebSearchActionSearch {
                        query: "capybaras".to_string(),
                        sources: Some(vec![]),
                    }),
                }),
            }),
            ConversationItem::assistant("answer"),
        ];

        let msgs = conversation_to_chat_messages(items);

        assert_eq!(msgs.len(), 3, "user + synthetic BTC assistant + assistant");
        assert_eq!(msgs[0].role, Role::User);
        // BackendToolCall becomes a synthetic assistant carrying its summary;
        // it does not itself carry the reasoning.
        assert_eq!(msgs[1].role, Role::Assistant);
        assert_eq!(
            msgs[1].text_content(),
            "[backend web_search] search: capybaras"
        );
        assert_eq!(
            msgs[1].reasoning_content.as_deref(),
            None,
            "reasoning lands on the real assistant, not the synthetic BTC message"
        );
        // The real assistant turn keeps the reasoning that preceded the
        // backend tool call.
        assert_eq!(msgs[2].role, Role::Assistant);
        assert_eq!(msgs[2].text_content(), "answer");
        assert_eq!(
            msgs[2].reasoning_content.as_deref(),
            Some("thinking before search"),
            "reasoning preceding a BackendToolCall folds onto the following \
             assistant rather than being dropped"
        );
    }

    #[test]
    fn conversation_item_to_chat_message_backend_tool_call_is_synthetic_assistant() {
        // The only conversion arm with no direct unit test: a BackendToolCall
        // has no Chat Completions equivalent, so it is emitted as a synthetic
        // assistant message carrying its human-readable `text_summary()`.
        let item = ConversationItem::BackendToolCall(BackendToolCallItem {
            kind: BackendToolKind::WebSearch(rs::WebSearchToolCall {
                id: "ws_1".to_string(),
                status: rs::WebSearchToolCallStatus::Completed,
                action: rs::WebSearchToolCallAction::Search(rs::WebSearchActionSearch {
                    query: "capybaras".to_string(),
                    sources: Some(vec![]),
                }),
            }),
        });

        let msg = conversation_item_to_chat_message(item);

        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(msg.text_content(), "[backend web_search] search: capybaras");
        assert!(
            msg.tool_calls.is_empty(),
            "synthetic assistant carries no tool calls"
        );
        assert_eq!(msg.reasoning_content.as_deref(), None);
    }

    #[test]
    fn conversation_to_chat_messages_drops_reasoning_when_user_intervenes() {
        // Reasoning only folds onto the *immediately* following assistant. A
        // non-assistant item in between (here a User) clears pending reasoning,
        // matching the "reasoning lived on the immediately-following assistant
        // turn only" semantic. This is the non-trailing sibling of
        // `conversation_to_chat_messages_drops_trailing_reasoning`.
        let items = vec![
            reasoning_sibling("r1", "stale thinking", None),
            ConversationItem::user("actually, new question"),
            ConversationItem::assistant("answer"),
        ];

        let msgs = conversation_to_chat_messages(items);

        assert_eq!(
            msgs.len(),
            2,
            "user + assistant; orphaned reasoning dropped"
        );
        assert_eq!(msgs[0].role, Role::User);
        assert_eq!(msgs[1].role, Role::Assistant);
        assert_eq!(msgs[1].text_content(), "answer");
        assert_eq!(
            msgs[1].reasoning_content.as_deref(),
            None,
            "reasoning separated from the assistant by a user message is dropped"
        );
    }

    // ========================================================================
    // upgrade_legacy_reasoning — legacy in-memory reconstruction
    // ========================================================================
    //
    // Three legacy on-disk shapes that the on-read upgrader must lift to
    // sibling Reasoning / BackendToolCall items:
    //
    //   1. v1 assistant with `raw_output: Vec<OutputItem>` (backend-search era)
    //   2. v1 assistant with singular `reasoning: ReasoningContent`
    //      (earlier grok-build / chat-completions written as v1)
    //   3. v0 `ChatRequestMessage` with top-level `reasoning_content`
    //
    // Idempotent (current-format rows produce zero siblings) — verified by
    // `upgrade_is_idempotent_on_post_pr_rows`.

    #[test]
    fn upgrade_legacy_reasoning_singular_grok_build_shape() {
        // Synthetic fixture (truncated text + encrypted stub)
        // (truncated text + encrypted for readability). The assistant row
        // carries `reasoning: { text, encrypted, id }` inline — the
        // earlier shape.
        let raw = serde_json::json!({
            "type": "assistant",
            "content": "Web search results for cats and dogs...",
            "reasoning": {
                "text": "The web search results for cats and dogs are mostly about",
                "encrypted": "bIfXFNBiP8EI8F7pkKC1tgbYjvVuIctMAlCUGMii",
                "id": "rs_00000000-0000-4000-8000-000000000001"
            },
            "model_id": "grok-build",
            "model_fingerprint": "fp_test000000000001"
        });
        let mut seen = std::collections::HashSet::new();
        let siblings = upgrade_legacy_reasoning(&raw, &mut seen);
        assert_eq!(siblings.len(), 1, "exactly one sibling Reasoning emitted");
        let ConversationItem::Reasoning(r) = &siblings[0] else {
            panic!("expected Reasoning sibling, got {:?}", siblings[0]);
        };
        assert_eq!(r.id, "rs_00000000-0000-4000-8000-000000000001");
        assert_eq!(r.summary.len(), 1);
        let rs::SummaryPart::SummaryText(s) = &r.summary[0];
        assert_eq!(
            s.text,
            "The web search results for cats and dogs are mostly about"
        );
        assert_eq!(
            r.encrypted_content.as_deref(),
            Some("bIfXFNBiP8EI8F7pkKC1tgbYjvVuIctMAlCUGMii")
        );
    }

    #[test]
    fn upgrade_legacy_reasoning_singular_anthropic_no_id() {
        // Anthropic streaming sets id = "" (see stream/messages.rs:340).
        // The upgrader must still emit a sibling carrying text + signature.
        let raw = serde_json::json!({
            "type": "assistant",
            "content": "answer",
            "reasoning": {
                "text": "Let me think about this...",
                "encrypted": "anthropic-signature-bytes-here",
                "id": ""
            },
            "model_id": "messages-compatible-model"
        });
        let mut seen = std::collections::HashSet::new();
        let siblings = upgrade_legacy_reasoning(&raw, &mut seen);
        assert_eq!(siblings.len(), 1);
        let ConversationItem::Reasoning(r) = &siblings[0] else {
            panic!("expected Reasoning sibling");
        };
        assert_eq!(r.id, "");
        assert_eq!(
            r.encrypted_content.as_deref(),
            Some("anthropic-signature-bytes-here")
        );
    }

    #[test]
    fn upgrade_legacy_reasoning_singular_chat_completions_text_only() {
        // Chat-completions has only text (no encrypted, no id).
        let raw = serde_json::json!({
            "type": "assistant",
            "content": "answer",
            "reasoning": {"text": "step-by-step plain reasoning"}
        });
        let mut seen = std::collections::HashSet::new();
        let siblings = upgrade_legacy_reasoning(&raw, &mut seen);
        assert_eq!(siblings.len(), 1);
        let ConversationItem::Reasoning(r) = &siblings[0] else {
            panic!("expected Reasoning sibling");
        };
        assert_eq!(r.id, "");
        assert!(r.encrypted_content.is_none());
        let rs::SummaryPart::SummaryText(s) = &r.summary[0];
        assert_eq!(s.text, "step-by-step plain reasoning");
    }

    #[test]
    fn upgrade_legacy_reasoning_v0_chat_request_message_shape() {
        // v0 on disk: top-level role + reasoning_content.
        let raw = serde_json::json!({
            "role": "assistant",
            "content": "v0 answer",
            "reasoning_content": "v0-style plain text reasoning"
        });
        let mut seen = std::collections::HashSet::new();
        let siblings = upgrade_legacy_reasoning(&raw, &mut seen);
        assert_eq!(siblings.len(), 1);
        let ConversationItem::Reasoning(r) = &siblings[0] else {
            panic!("expected Reasoning sibling");
        };
        let rs::SummaryPart::SummaryText(s) = &r.summary[0];
        assert_eq!(s.text, "v0-style plain text reasoning");
    }

    #[test]
    fn upgrade_legacy_reasoning_raw_output_expands_parallel_tco_blobs() {
        // backend-search-era shape: raw_output preserves the full ordered
        // Vec<OutputItem>. The N parallel `tco_*` reasoning items round-
        // trip as N sibling Reasoning items — the structural fix the
        // refactor is built around.
        let raw = serde_json::json!({
            "type": "assistant",
            "content": "I searched two things in parallel.",
            "tool_calls": [],
            "raw_output": [
                {"type":"reasoning","id":"tco_1","summary":[],"encrypted_content":"enc1"},
                {"type":"web_search_call","id":"ws_1","status":"completed",
                 "action":{"type":"search","query":"q1","sources":[]}},
                {"type":"reasoning","id":"tco_2","summary":[],"encrypted_content":"enc2"},
                {"type":"web_search_call","id":"ws_2","status":"completed",
                 "action":{"type":"search","query":"q2","sources":[]}},
                {"type":"reasoning","id":"rs_main",
                 "summary":[{"type":"summary_text","text":"final synthesis"}]},
                {"type":"message","id":"msg_1","status":"completed","role":"assistant",
                 "content":[{"type":"output_text","text":"I searched two things in parallel.",
                             "annotations":[]}]}
            ]
        });
        let mut seen = std::collections::HashSet::new();
        let siblings = upgrade_legacy_reasoning(&raw, &mut seen);

        // 3 Reasoning + 2 BackendToolCall = 5 siblings.
        // Message and FunctionCall (none here) are NOT emitted as siblings.
        assert_eq!(siblings.len(), 5);

        let reasoning_ids: Vec<&str> = siblings
            .iter()
            .filter_map(|s| match s {
                ConversationItem::Reasoning(r) => Some(r.id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            reasoning_ids,
            vec!["tco_1", "tco_2", "rs_main"],
            "all three reasoning items recovered in emission order — duplicate recovery is \
             structurally impossible here"
        );

        let btc_ids: Vec<&str> = siblings
            .iter()
            .filter_map(|s| match s {
                ConversationItem::BackendToolCall(b) => Some(b.id()),
                _ => None,
            })
            .collect();
        assert_eq!(btc_ids, vec!["ws_1", "ws_2"]);

        // Both web-search ids registered for downstream dedup.
        assert!(seen.contains("ws_1"));
        assert!(seen.contains("ws_2"));
    }

    #[test]
    fn upgrade_legacy_reasoning_dedupes_backend_tool_calls_seen_as_siblings() {
        // BackendToolCall was already a sibling in legacy rows, so the same
        // call can appear *both* as its own JSONL row *and* inside the
        // following assistant's raw_output. The upgrader must not emit
        // a duplicate.
        let mut seen = std::collections::HashSet::new();
        seen.insert("ws_already_a_sibling".to_string());

        let raw = serde_json::json!({
            "type": "assistant",
            "content": "",
            "raw_output": [
                {"type":"web_search_call","id":"ws_already_a_sibling","status":"completed",
                 "action":{"type":"search","query":"x","sources":[]}},
                {"type":"web_search_call","id":"ws_new","status":"completed",
                 "action":{"type":"search","query":"y","sources":[]}}
            ]
        });
        let siblings = upgrade_legacy_reasoning(&raw, &mut seen);
        let btc_ids: Vec<&str> = siblings
            .iter()
            .filter_map(|s| match s {
                ConversationItem::BackendToolCall(b) => Some(b.id()),
                _ => None,
            })
            .collect();
        assert_eq!(
            btc_ids,
            vec!["ws_new"],
            "the already-sibling call is skipped; only the new one is emitted"
        );
    }

    #[test]
    fn upgrade_is_idempotent_on_post_pr_rows() {
        // Current-format assistant has neither `reasoning` nor `raw_output`;
        // upgrader must produce zero siblings (so re-running the load
        // path doesn't accumulate duplicates).
        let raw = serde_json::json!({
            "type": "assistant",
            "content": "answer",
            "model_id": "grok-build"
        });
        let mut seen = std::collections::HashSet::new();
        assert!(upgrade_legacy_reasoning(&raw, &mut seen).is_empty());

        // Standalone sibling rows are also no-ops.
        let r = serde_json::json!({"type":"reasoning","id":"rs_1","summary":[]});
        assert!(upgrade_legacy_reasoning(&r, &mut seen).is_empty());

        let u = serde_json::json!({"type":"user","content":[{"type":"text","text":"hi"}]});
        assert!(upgrade_legacy_reasoning(&u, &mut seen).is_empty());

        let s = serde_json::json!({"type":"system","content":"prompt"});
        assert!(upgrade_legacy_reasoning(&s, &mut seen).is_empty());
    }

    #[test]
    fn upgrade_skips_assistant_with_empty_reasoning() {
        // Assistant with `reasoning: {}` (no text / encrypted / id) — no
        // sibling should be emitted; there's nothing to preserve.
        let raw = serde_json::json!({
            "type": "assistant",
            "content": "answer",
            "reasoning": {}
        });
        let mut seen = std::collections::HashSet::new();
        assert!(upgrade_legacy_reasoning(&raw, &mut seen).is_empty());
    }

    #[test]
    fn upgrade_then_fold_through_conversation_to_chat_messages() {
        // End-to-end: lift legacy `reasoning` to a sibling, then run the
        // chat-completions wire path. Reasoning must land on the next
        // assistant's `reasoning_content`. This mirrors what the real
        // load-then-replay flow does for a legacy session.
        let raw = serde_json::json!({
            "type": "assistant",
            "content": "the answer",
            "reasoning": {"text": "step-by-step", "id": "rs_x"}
        });
        let mut seen = std::collections::HashSet::new();
        let mut siblings = upgrade_legacy_reasoning(&raw, &mut seen);
        // Append the assistant (post-strip) by re-deserializing the same
        // raw value as the new AssistantItem (which silently ignores
        // `reasoning`).
        let assistant: ConversationItem = serde_json::from_value(raw).unwrap();
        siblings.push(assistant);

        let msgs = conversation_to_chat_messages(siblings);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::Assistant);
        assert_eq!(
            msgs[0].reasoning_content.as_deref(),
            Some("step-by-step"),
            "reconstructed sibling folded onto assistant.reasoning_content"
        );
    }

    #[test]
    fn patch_reasoning_text_types_injects_type_discriminator() {
        // Build a request body containing a reasoning item whose nested
        // `content[]` entries lack the `type` field (the async-openai gap).
        let mut body = serde_json::json!({
            "input": [
                {
                    "type": "reasoning",
                    "id": "r1",
                    "content": [
                        { "text": "thinking..." },
                        { "text": "more thinking" }
                    ]
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": "hi"
                }
            ]
        });
        patch_reasoning_text_types(&mut body);
        let reasoning_content = body
            .pointer("/input/0/content")
            .and_then(|v| v.as_array())
            .expect("reasoning content array");
        for item in reasoning_content {
            assert_eq!(
                item.get("type").and_then(|t| t.as_str()),
                Some("reasoning_text"),
                "every nested content item must carry the discriminator"
            );
        }
        // Untouched: the user message stays as-is.
        assert_eq!(
            body.pointer("/input/1/content").and_then(|v| v.as_str()),
            Some("hi")
        );
    }

    #[test]
    fn streaming_reasoning_fallback_does_not_duplicate_terminal_raw_text() {
        let mut items = vec![
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "reasoning_deepseek".to_owned(),
                summary: Vec::new(),
                content: Some(vec![rs::ReasoningTextContent {
                    text: "terminal raw reasoning".to_owned(),
                }]),
                encrypted_content: None,
                status: None,
            }),
            ConversationItem::assistant("answer"),
        ];

        inject_streaming_reasoning_fallback(&mut items, "streamed raw reasoning".to_owned());

        let ConversationItem::Reasoning(reasoning) = &items[0] else {
            panic!("reasoning item must remain first");
        };
        assert_eq!(reasoning_item_text(reasoning), "terminal raw reasoning");
        assert!(reasoning.summary.is_empty());
    }

    /// Forward-compat guard for the async-openai gap fix.
    ///
    /// `patch_reasoning_text_types` uses `Entry::or_insert_with`, so when
    /// upstream `ReasoningTextContent` eventually grows its own `type`
    /// field (and serde starts emitting it), the walker must be a strict
    /// NO-OP on items that already carry `type` — never clobbering,
    /// overwriting, or duplicating it. That is what makes the patch safe
    /// to keep until upstream lands the fix (at which point it can simply
    /// be deleted). This test pins the conditional-insert semantics so a
    /// future refactor to an unconditional `insert` (which *would* break
    /// us by overwriting upstream's value) fails loudly here.
    #[test]
    fn patch_reasoning_text_types_preserves_existing_type() {
        let mut body = serde_json::json!({
            "input": [
                {
                    "type": "reasoning",
                    "id": "r1",
                    "content": [
                        // Post-upstream-fix shape: discriminator already present.
                        { "type": "reasoning_text", "text": "already tagged" },
                        // A hypothetical different discriminator must NOT be clobbered.
                        { "type": "some_future_variant", "text": "future shape" },
                        // Current gap: missing type → gets filled in.
                        { "text": "needs tag" }
                    ]
                }
            ]
        });
        patch_reasoning_text_types(&mut body);
        let content = body
            .pointer("/input/0/content")
            .and_then(|v| v.as_array())
            .expect("reasoning content array");

        // Existing discriminators preserved verbatim (no clobber).
        assert_eq!(
            content[0].get("type").and_then(|t| t.as_str()),
            Some("reasoning_text"),
        );
        assert_eq!(
            content[1].get("type").and_then(|t| t.as_str()),
            Some("some_future_variant"),
            "a non-default upstream discriminator must be left untouched",
        );
        // Only the type-less item is filled in.
        assert_eq!(
            content[2].get("type").and_then(|t| t.as_str()),
            Some("reasoning_text"),
        );

        // Object integrity: each item has exactly one `type` and its `text`.
        for item in content {
            let obj = item.as_object().expect("content item is an object");
            assert!(obj.contains_key("type") && obj.contains_key("text"));
        }
    }

    /// Round-trip contract for the actionless web-search sentinel: the
    /// sampler fills [`sentinel_web_search_action_json`] at the typed
    /// deserialization boundary, and request serialization must strip that
    /// exact sentinel — and only it — so the fabricated action never reaches
    /// the provider while genuine actions replay untouched.
    #[test]
    fn strip_sentinel_web_search_actions_removes_only_the_sentinel() {
        let sentinel_call = rs::WebSearchToolCall {
            action: serde_json::from_value(sentinel_web_search_action_json())
                .expect("sentinel parses as a typed action"),
            id: "ws_sentinel".to_owned(),
            status: rs::WebSearchToolCallStatus::Completed,
        };
        assert!(is_sentinel_web_search_action(&sentinel_call.action));

        let real_call = rs::WebSearchToolCall {
            action: rs::WebSearchToolCallAction::Search(rs::WebSearchActionSearch {
                query: "open grok logs".to_owned(),
                sources: None,
            }),
            id: "ws_real".to_owned(),
            status: rs::WebSearchToolCallStatus::Completed,
        };
        assert!(!is_sentinel_web_search_action(&real_call.action));

        let mut body = serde_json::json!({
            "input": [
                serde_json::to_value(&sentinel_call).unwrap(),
                serde_json::to_value(&real_call).unwrap(),
                { "type": "message", "role": "user", "content": "hi" }
            ]
        });
        // The bare struct serializes without the `Item` enum's `type` tag;
        // add it to mirror the real request wire shape.
        body["input"][0]["type"] = serde_json::json!("web_search_call");
        body["input"][1]["type"] = serde_json::json!("web_search_call");

        strip_sentinel_web_search_actions(&mut body);

        assert!(
            body["input"][0].get("action").is_none(),
            "sentinel action must be stripped before replay"
        );
        assert_eq!(
            body["input"][1]["action"]["query"],
            serde_json::json!("open grok logs"),
            "a genuine action must replay untouched"
        );
        assert_eq!(body["input"][2]["content"], serde_json::json!("hi"));
    }

    // ========================================================================
    // KV Cache Invariant Tests (adapted to sibling-Reasoning)
    //
    // These tests enforce prefix stability and correct turn ordering for the
    // Responses API input construction. Prompt caching (server-side prefix
    // match) requires that request N's serialised input is a strict prefix
    // of request N+1's. Any re-ordering of items -- especially reasoning
    // items -- destroys the prefix and tanks the cache hit rate.
    //
    // The invariant asserted is `&input2[..input1.len()] == input1` for
    // every pair of consecutive turns.
    //
    // In the sibling-Reasoning refactor, reasoning rides as
    // `ConversationItem::Reasoning(rs::ReasoningItem)` siblings in the flat
    // ordered `items` list. The serialized wire shape is produced by the
    // `From<&ConversationRequest> for rs::CreateResponse` impl with no
    // placeholder/splice dance. The old `__RAW_OUTPUT_PLACEHOLDER_`
    // / `extract_raw_input_items` / `splice_raw_input_items` tests are
    // structurally obsolete and are not ported; the invariants they pinned
    // are preserved here in a backend-shape-agnostic form.
    // ========================================================================

    /// Helper: build a sibling Reasoning item with the given id, summary
    /// text, and optional encrypted_content. This replaces the old
    /// `assistant_with_raw_output()` helper.
    fn reasoning_sibling(
        id: &str,
        summary_text: &str,
        encrypted: Option<&str>,
    ) -> ConversationItem {
        ConversationItem::Reasoning(rs::ReasoningItem {
            id: id.to_string(),
            summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                text: summary_text.to_string(),
            })],
            content: None,
            encrypted_content: encrypted.map(str::to_owned),
            status: None,
        })
    }

    /// Helper: serialise the wire `input` array to a Vec of JSON values.
    fn input_items_json(req: &ConversationRequest) -> Vec<serde_json::Value> {
        let cr: rs::CreateResponse = req.into();
        let mut body = serde_json::to_value(&cr).unwrap();
        patch_reasoning_text_types(&mut body);
        body["input"].as_array().cloned().unwrap_or_default()
    }

    /// Serialize the Responses request and apply the same provider-native input
    /// replacements that the transport applies immediately before sending.
    fn responses_body_json_for_provider(
        req: &ConversationRequest,
        provider: crate::ModelProvider,
    ) -> serde_json::Value {
        let cr: rs::CreateResponse = req.into();
        let mut body = serde_json::to_value(&cr).unwrap();
        patch_reasoning_text_types(&mut body);
        let input = body["input"].as_array_mut().expect("Responses input array");
        for replacement in req.raw_responses_input_replacements(provider) {
            *input
                .get_mut(replacement.input_item_index)
                .expect("provider-native replacement index") = replacement.value;
        }
        body
    }

    /// Helper: one-line "kind:identifier" summary for readable assertions.
    fn summarise_input(items: &[serde_json::Value]) -> Vec<String> {
        items
            .iter()
            .map(|v| {
                let ty = v.get("type").and_then(|t| t.as_str()).unwrap_or("?");
                if let Some(role) = v.get("role").and_then(|r| r.as_str()) {
                    let text = v
                        .get("content")
                        .and_then(|c| c.as_str())
                        .unwrap_or("<non-text>");
                    format!("{role}:{text}")
                } else if ty == "reasoning" {
                    let id = v.get("id").and_then(|i| i.as_str()).unwrap_or("?");
                    format!("reasoning:{id}")
                } else if ty == "function_call" {
                    let cid = v.get("call_id").and_then(|c| c.as_str()).unwrap_or("?");
                    format!("function_call:{cid}")
                } else {
                    format!("type:{ty}")
                }
            })
            .collect()
    }

    /// Assert that base request's serialized input is a byte-stable prefix
    /// of the extended request's.
    fn assert_prefix_stable(base: &ConversationRequest, extended: &ConversationRequest) {
        let base_input = input_items_json(base);
        let ext_input = input_items_json(extended);
        assert!(
            ext_input.len() >= base_input.len(),
            "extended request has fewer input items ({}) than base ({})",
            ext_input.len(),
            base_input.len(),
        );
        assert_eq!(
            &ext_input[..base_input.len()],
            base_input.as_slice(),
            "serialized input of request N must be a prefix of request N+1.\n\
             Base ({} items): {:?}\nExtended ({} items): {:?}\n\
             First divergence at index {}",
            base_input.len(),
            summarise_input(&base_input),
            ext_input.len(),
            summarise_input(&ext_input),
            base_input
                .iter()
                .zip(ext_input.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(base_input.len()),
        );
    }

    /// Cache-prefix invariant: with a single Reasoning sibling before an
    /// Assistant, the wire input must have exactly one typed reasoning
    /// item at that position -- not a placeholder, not a duplicate, and
    /// not flattened into the assistant message.
    #[test]
    fn build_responses_input_single_reasoning_sibling_lands_inline() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("sys"),
            ConversationItem::user("u1"),
            reasoning_sibling("r_abc", "thinking", Some("enc1")),
            ConversationItem::assistant("hi"),
        ]);

        let input = input_items_json(&req);
        let summary = summarise_input(&input);

        // Expected: [system, user, reasoning, assistant]
        assert_eq!(summary.len(), 4, "got: {summary:?}");
        assert_eq!(summary[0], "system:sys");
        assert_eq!(summary[1], "user:u1");
        assert_eq!(summary[2], "reasoning:r_abc");
        assert_eq!(summary[3], "assistant:hi");

        // No placeholder strings must appear (post-refactor invariant).
        let body_str = serde_json::to_string(&input).unwrap();
        assert!(
            !body_str.contains("__RAW_OUTPUT_PLACEHOLDER_"),
            "no placeholder strings post-refactor"
        );

        // The reasoning item must carry encrypted_content verbatim.
        assert_eq!(
            input[2].get("encrypted_content").and_then(|v| v.as_str()),
            Some("enc1"),
        );
    }

    /// Cache-prefix regression: with MULTIPLE turns each carrying a Reasoning
    /// sibling, each reasoning must appear at its own interleaved
    /// position -- NOT all bunched at the end. This is the exact bug
    /// class caused by the earlier placeholder design,
    /// now structurally impossible because reasoning lives in the
    /// `Vec<ConversationItem>` directly.
    #[test]
    fn build_responses_input_multi_turn_reasoning_ordering() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("sys"),
            ConversationItem::user("u1"),
            reasoning_sibling("r1", "think 1", Some("enc1")),
            ConversationItem::assistant("a1"),
            ConversationItem::tool_result("tc1", "result1"),
            ConversationItem::user("u2"),
            reasoning_sibling("r2", "think 2", Some("enc2")),
            ConversationItem::assistant("a2"),
            ConversationItem::tool_result("tc2", "result2"),
            ConversationItem::user("u3"),
            reasoning_sibling("r3", "think 3", Some("enc3")),
            ConversationItem::assistant("a3"),
        ]);

        let input = input_items_json(&req);
        let summary = summarise_input(&input);

        // INVARIANT 1: There must be exactly N reasoning items for N
        // siblings. The pre-refactor bug produced only 1.
        let reasoning_count = summary
            .iter()
            .filter(|s| s.starts_with("reasoning:"))
            .count();
        assert_eq!(
            reasoning_count, 3,
            "must have 3 reasoning items, got {reasoning_count}. Items: {summary:?}"
        );

        // INVARIANT 2: Each reasoning must be BETWEEN its corresponding
        // user message and the NEXT user message. Without this check,
        // all reasoning items bunched at the end would still pass count.
        let user_positions: Vec<usize> = summary
            .iter()
            .enumerate()
            .filter(|(_, s)| s.starts_with("user:"))
            .map(|(i, _)| i)
            .collect();
        let reasoning_positions: Vec<usize> = summary
            .iter()
            .enumerate()
            .filter(|(_, s)| s.starts_with("reasoning:"))
            .map(|(i, _)| i)
            .collect();

        assert_eq!(user_positions.len(), 3);
        assert_eq!(reasoning_positions.len(), 3);

        for (i, rp) in reasoning_positions.iter().enumerate() {
            assert!(
                *rp > user_positions[i],
                "reasoning {i} at position {rp} must be after user {i} at position {}. \
                 Items: {summary:?}",
                user_positions[i]
            );
            if i + 1 < user_positions.len() {
                assert!(
                    *rp < user_positions[i + 1],
                    "reasoning {i} at position {rp} must be before user {} at position {}. \
                     Items: {summary:?}",
                    i + 1,
                    user_positions[i + 1]
                );
            }
        }

        // INVARIANT 3: encrypted_content per item is preserved 1:1.
        let mut enc_seen: Vec<&str> = Vec::new();
        for v in &input {
            if v.get("type").and_then(|t| t.as_str()) == Some("reasoning")
                && let Some(enc) = v.get("encrypted_content").and_then(|s| s.as_str())
            {
                enc_seen.push(enc);
            }
        }
        assert_eq!(enc_seen, vec!["enc1", "enc2", "enc3"]);
    }

    /// INVARIANT: prefix stability across turns without reasoning.
    /// Context and instructions must be prefixed once and consistently
    /// across requests.
    #[test]
    fn prefix_stable_across_turns_no_reasoning() {
        let turn1_items = vec![
            ConversationItem::system("You are a helpful assistant."),
            ConversationItem::user("Hello"),
        ];
        let req1 = ConversationRequest::from_items(turn1_items.clone());

        let mut turn2_items = turn1_items.clone();
        turn2_items.push(ConversationItem::assistant("Hi there!"));
        turn2_items.push(ConversationItem::user("How are you?"));
        let req2 = ConversationRequest::from_items(turn2_items.clone());

        assert_prefix_stable(&req1, &req2);

        let mut turn3_items = turn2_items.clone();
        turn3_items.push(ConversationItem::assistant("I'm well!"));
        turn3_items.push(ConversationItem::tool_result("tc1", "x"));
        turn3_items.push(ConversationItem::user("Great"));
        let req3 = ConversationRequest::from_items(turn3_items);

        assert_prefix_stable(&req2, &req3);
    }

    /// Prefix stability when turns carry Reasoning siblings with
    /// encrypted_content. Encrypted reasoning is the cache-sensitive payload --
    /// its serialized position must be byte-identical across turns or
    /// the server-side prefix cache misses.
    #[test]
    fn prefix_stable_with_reasoning_siblings() {
        let turn1 = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("u1"),
        ];
        let req1 = ConversationRequest::from_items(turn1.clone());

        let mut turn2 = turn1.clone();
        turn2.push(reasoning_sibling("r1", "thinking 1", Some("enc1")));
        turn2.push(ConversationItem::assistant("response 1"));
        turn2.push(ConversationItem::user("u2"));
        let req2 = ConversationRequest::from_items(turn2.clone());

        assert_prefix_stable(&req1, &req2);

        let mut turn3 = turn2.clone();
        turn3.push(reasoning_sibling("r2", "thinking 2", Some("enc2")));
        turn3.push(ConversationItem::assistant("response 2"));
        turn3.push(ConversationItem::user("u3"));
        let req3 = ConversationRequest::from_items(turn3);

        assert_prefix_stable(&req2, &req3);
    }

    /// `BackendToolCall` items round-trip through the wire as their
    /// typed Item shape; their serialized position must be stable across
    /// turns. (This is the structural analogue of the old
    /// `test_backend_tool_call_skip_with_raw_output`: in the new model,
    /// BackendToolCall items are never "skipped" because there is no
    /// raw_output decompose-vs-passthrough split -- they are always
    /// passed through inline. We test that all BackendToolCall items
    /// survive serialization at their position.)
    #[test]
    fn backend_tool_call_position_stable() {
        let ws_a = ConversationItem::BackendToolCall(BackendToolCallItem {
            kind: BackendToolKind::WebSearch(rs::WebSearchToolCall {
                id: "ws_a".to_string(),
                status: rs::WebSearchToolCallStatus::Completed,
                action: rs::WebSearchToolCallAction::Search(rs::WebSearchActionSearch {
                    query: "alpha".to_string(),
                    sources: Some(vec![]),
                }),
            }),
        });
        let ws_b = ConversationItem::BackendToolCall(BackendToolCallItem {
            kind: BackendToolKind::WebSearch(rs::WebSearchToolCall {
                id: "ws_b".to_string(),
                status: rs::WebSearchToolCallStatus::Completed,
                action: rs::WebSearchToolCallAction::Search(rs::WebSearchActionSearch {
                    query: "beta".to_string(),
                    sources: Some(vec![]),
                }),
            }),
        });

        let req = ConversationRequest::from_items(vec![
            ConversationItem::user("u1"),
            reasoning_sibling("r1", "think a", Some("enc_a")),
            ws_a,
            ConversationItem::assistant("a1"),
            ConversationItem::user("u2"),
            ws_b,
            ConversationItem::assistant("a2"),
        ]);

        let input = input_items_json(&req);
        let ws_items: Vec<&serde_json::Value> = input
            .iter()
            .filter(|v| v.get("type").and_then(|t| t.as_str()) == Some("web_search_call"))
            .collect();

        // Both backend tool calls must survive serialization.
        assert_eq!(
            ws_items.len(),
            2,
            "both web_search_call items must survive; got: {:?}",
            summarise_input(&input)
        );
        let ids: Vec<&str> = ws_items
            .iter()
            .filter_map(|v| v.get("id").and_then(|i| i.as_str()))
            .collect();
        assert_eq!(ids, vec!["ws_a", "ws_b"], "ordering preserved");
    }

    /// Canary for `serde_json`'s `preserve_order` feature.
    ///
    /// With `preserve_order` (Cargo.toml), `serde_json::Map` is backed by
    /// `IndexMap` which preserves insertion (struct-declaration) order.
    /// Without it, `BTreeMap` is used which alphabetizes keys. This test
    /// serializes once and verifies that a known field ordering matches
    /// the struct declaration order (not alphabetical). If the feature
    /// is accidentally removed from Cargo.toml, the assertion will fail.
    #[test]
    fn serialization_determinism() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("You are a helpful assistant."),
            ConversationItem::user("Hello, how are you?"),
            reasoning_sibling("r1", "think", Some("enc")),
            ConversationItem::assistant("I'm well!"),
            ConversationItem::user("Tell me more."),
        ]);

        // Deterministic: same input -> same bytes.
        let body1 = serde_json::to_string(&input_items_json(&req)).unwrap();
        let body2 = serde_json::to_string(&input_items_json(&req)).unwrap();
        assert_eq!(body1, body2, "repeated serialization must be identical");

        // Insertion-order preservation: for an EasyInputMessage with
        // serde tag = "type" (renamed to snake_case), the wire JSON must
        // emit `type` before `role` before `content`. With BTreeMap
        // (no preserve_order) these would be alphabetized to
        // content, role, type.
        let input = input_items_json(&req);
        let first_item_str = serde_json::to_string(&input[0]).unwrap();
        let type_pos = first_item_str
            .find("\"type\"")
            .expect("type field must exist");
        let role_pos = first_item_str
            .find("\"role\"")
            .expect("role field must exist");
        let content_pos = first_item_str
            .find("\"content\"")
            .expect("content field must exist");
        assert!(
            type_pos < role_pos && role_pos < content_pos,
            "preserve_order must maintain struct declaration order \
             (type < role < content), got type@{type_pos} role@{role_pos} \
             content@{content_pos}. Is `preserve_order` enabled in Cargo.toml?"
        );
    }

    /// Reasoning sibling WITHOUT `encrypted_content` (e.g. synthesized
    /// from Chat Completions plaintext `reasoning_content`) still
    /// round-trips inline -- there is no "fast path" or "slow path",
    /// just typed serialization. Replaces the old
    /// `test_reasoning_without_encrypted_content_no_placeholder`.
    #[test]
    fn reasoning_without_encrypted_content_round_trips_inline() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("sys"),
            ConversationItem::user("u1"),
            reasoning_sibling("r1", "I think about this...", None),
            ConversationItem::assistant("response text"),
        ]);

        let input = input_items_json(&req);
        let summary = summarise_input(&input);

        assert_eq!(summary.len(), 4);
        assert_eq!(summary[2], "reasoning:r1");

        // Encrypted content absent on the wire.
        assert!(
            input[2].get("encrypted_content").is_none()
                || input[2]
                    .get("encrypted_content")
                    .and_then(|v| v.as_str())
                    .is_none(),
        );

        // The placeholder sentinel from the pre-refactor world must not appear.
        let body_str = serde_json::to_string(&input).unwrap();
        assert!(!body_str.contains("__RAW_OUTPUT_PLACEHOLDER_"));
    }

    /// Edge case: assistant with EMPTY content but with tool_calls,
    /// plus a preceding Reasoning sibling. The assistant must still
    /// produce its FunctionCall items, and the reasoning sibling must
    /// not be dropped or duplicated. Replaces the old
    /// `test_assistant_without_content_but_with_tool_calls_and_raw_output`.
    #[test]
    fn empty_content_assistant_with_tool_calls_and_reasoning() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::user("u1"),
            reasoning_sibling("r1", "must call a tool", Some("enc_pre_tool")),
            ConversationItem::Assistant(AssistantItem {
                content: Arc::<str>::from(""),
                tool_calls: vec![ToolCall {
                    id: Arc::<str>::from("call_1"),
                    name: "read_file".to_string(),
                    arguments: Arc::<str>::from("{}"),
                    thought_signature: None,
                }],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            ConversationItem::tool_result("call_1", "file contents"),
        ]);

        let input = input_items_json(&req);
        let summary = summarise_input(&input);

        // Expected:
        //   user:u1
        //   reasoning:r1
        //   (assistant message DROPPED because content is empty -- per
        //    conversation_item_to_input_items, lines 1718-1724)
        //   function_call:call_1
        //   function_call_output (tool result)
        //
        // No spurious extra reasoning items, no placeholder.
        let reasoning_count = summary
            .iter()
            .filter(|s| s.starts_with("reasoning:"))
            .count();
        assert_eq!(
            reasoning_count, 1,
            "exactly one reasoning item; got: {summary:?}"
        );
        assert!(
            summary.iter().any(|s| s == "function_call:call_1"),
            "function_call must appear; got: {summary:?}"
        );
        assert!(
            summary
                .iter()
                .any(|s| s.starts_with("type:function_call_output")),
            "function_call_output must appear; got: {summary:?}"
        );

        let body_str = serde_json::to_string(&input).unwrap();
        assert!(!body_str.contains("__RAW_OUTPUT_PLACEHOLDER_"));
    }

    /// Sanity guard: serializing a full ConversationRequest with multiple
    /// Reasoning siblings produces a JSON body containing no
    /// `__RAW_OUTPUT_PLACEHOLDER_` strings. Replaces the old
    /// `test_serialize_splice_removes_all_placeholders` -- in the new
    /// design the placeholder dance does not exist, so the absence of
    /// placeholders is a structural invariant rather than a behavioral
    /// one. This test prevents any future refactor from accidentally
    /// re-introducing the splice machinery.
    #[test]
    fn serialized_body_contains_no_placeholder_strings() {
        let req = ConversationRequest::from_items(vec![
            ConversationItem::system("sys"),
            ConversationItem::user("u1"),
            reasoning_sibling("r1", "first", Some("enc1")),
            ConversationItem::assistant("a1"),
            ConversationItem::user("u2"),
            reasoning_sibling("r2", "second", Some("enc2")),
            ConversationItem::assistant("a2"),
            ConversationItem::user("u3"),
        ]);

        let cr: rs::CreateResponse = (&req).into();
        let mut body = serde_json::to_value(&cr).unwrap();
        patch_reasoning_text_types(&mut body);
        let body_str = serde_json::to_string(&body).unwrap();

        assert!(
            !body_str.contains("__RAW_OUTPUT_PLACEHOLDER_"),
            "no placeholder strings post-sibling-Reasoning refactor"
        );

        // Both reasoning items must appear inline in the input array.
        let input = body["input"].as_array().unwrap();
        let reasoning_items: Vec<&serde_json::Value> = input
            .iter()
            .filter(|v| v.get("type").and_then(|t| t.as_str()) == Some("reasoning"))
            .collect();
        assert_eq!(
            reasoning_items.len(),
            2,
            "both reasoning siblings must be present"
        );
    }

    #[test]
    fn codex_compact_output_is_preserved_as_ordered_raw_input() {
        let output = vec![
            serde_json::json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "keep this"}]
            }),
            serde_json::json!({
                "type": "compaction",
                "encrypted_content": format!(
                    "opaque-server-summary{}",
                    "x".repeat(2_000)
                )
            }),
        ];
        let items = codex_compact_output_to_conversation_items(output.clone()).unwrap();
        let request = ConversationRequest::from_items(items);
        assert_eq!(
            request.items[0].role(),
            Role::User,
            "a cross-provider fallback must preserve retained message roles"
        );
        let safe_placeholders = input_items_json(&request);
        assert_eq!(safe_placeholders[0]["role"], "user");
        assert!(
            !serde_json::to_string(&safe_placeholders)
                .unwrap()
                .contains("opaque-server-summary"),
            "typed fallback input must never expose encrypted compact JSON"
        );
        let replacements = request.raw_codex_input_replacements();
        assert_eq!(replacements.len(), 2);
        assert_eq!(replacements[0].input_item_index, 0);
        assert_eq!(replacements[0].value, output[0]);
        assert_eq!(replacements[1].input_item_index, 1);
        assert_eq!(replacements[1].value, output[1]);

        let ConversationItem::BackendToolCall(compaction) = &request.items[1] else {
            panic!("compact item should use the invisible provider-item carrier");
        };
        assert_eq!(compaction.text_summary(), "[OpenAI compacted context]");
        assert!(!compaction.text_summary().contains("opaque-server-summary"));
        assert!(
            compaction.estimated_content_len() > compaction.text_summary().len(),
            "context accounting must include the hidden encrypted payload"
        );
    }

    #[test]
    fn typed_compaction_output_replays_without_fabricated_provider_id() {
        let response = rs::Response {
            background: None,
            billing: None,
            conversation: None,
            created_at: 0,
            completed_at: None,
            error: None,
            id: "resp_compact".into(),
            incomplete_details: None,
            instructions: None,
            max_output_tokens: None,
            metadata: None,
            model: "gpt-5.6-sol".into(),
            object: "response".into(),
            output: vec![rs::OutputItem::Compaction(rs::CompactionBody {
                id: String::new(),
                encrypted_content: "opaque-v2-summary".into(),
                created_by: Some("server".into()),
            })],
            parallel_tool_calls: None,
            previous_response_id: None,
            prompt: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            safety_identifier: None,
            service_tier: None,
            status: rs::Status::Completed,
            temperature: None,
            text: None,
            tool_choice: None,
            tools: None,
            top_logprobs: None,
            top_p: None,
            truncation: None,
            usage: None,
        };

        let items = response_to_conversation_items(response);
        let ConversationItem::BackendToolCall(compaction) = &items[0] else {
            panic!("compaction output must remain a raw provider item");
        };
        let BackendToolKind::CodexRawInput(raw) = &compaction.kind else {
            panic!("compaction output must remain a Codex raw input");
        };
        assert_eq!(raw.raw["type"], "compaction");
        assert_eq!(raw.raw["encrypted_content"], "opaque-v2-summary");
        assert_eq!(raw.raw["created_by"], "server");
        assert!(raw.raw.get("id").is_none());

        let request = ConversationRequest::from_items(items);
        let replay = request.raw_codex_input_replacements();
        assert_eq!(replay.len(), 1);
        assert!(replay[0].value.get("id").is_none());
    }

    #[test]
    fn codex_raw_replacement_indexes_follow_flattened_assistant_items() {
        let assistant = ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: Arc::<str>::from("call_1"),
            name: "exec".to_owned(),
            arguments: Arc::<str>::from("{}"),
            thought_signature: None,
        }]);
        let raw = serde_json::json!({
            "type": "compaction",
            "encrypted_content": "opaque"
        });
        let compact = codex_compact_output_to_conversation_items(vec![raw.clone()])
            .unwrap()
            .remove(0);
        let request = ConversationRequest::from_items(vec![
            ConversationItem::assistant("visible"),
            assistant,
            compact,
        ]);
        let replacements = request.raw_codex_input_replacements();
        // One assistant message + one function call precede the raw item.
        assert_eq!(replacements[0].input_item_index, 2);
        assert_eq!(replacements[0].value, raw);
    }

    #[test]
    fn provider_profiles_select_only_native_responses_history() {
        let x_search = serde_json::from_value::<rs::CustomToolCall>(serde_json::json!({
            "call_id": "xs_profile",
            "input": serde_json::json!({"type": "search", "query": "profiles"}).to_string(),
            "name": "x_search",
            "id": "xs_profile"
        }))
        .unwrap();
        let codex_raw = serde_json::json!({
            "type": "compaction",
            "encrypted_content": "opaque-profile-history"
        });
        let request = ConversationRequest::from_items(vec![
            ConversationItem::BackendToolCall(BackendToolCallItem {
                kind: BackendToolKind::XSearch(x_search),
            }),
            ConversationItem::BackendToolCall(BackendToolCallItem {
                kind: BackendToolKind::CodexRawInput(CodexRawInputItem {
                    id: "codex_profile".to_string(),
                    raw: codex_raw,
                    cross_provider_fallback: None,
                }),
            }),
        ]);

        struct Case {
            provider: crate::ModelProvider,
            expected_index: usize,
            expected_type: &'static str,
        }
        let cases = [
            Case {
                provider: crate::ModelProvider::Xai,
                expected_index: 0,
                expected_type: "x_search_call",
            },
            Case {
                provider: crate::ModelProvider::Codex,
                expected_index: 1,
                expected_type: "compaction",
            },
        ];

        for case in cases {
            let replacements = request.raw_responses_input_replacements(case.provider);
            assert_eq!(replacements.len(), 1, "{:?}", case.provider.profile());
            assert_eq!(replacements[0].input_item_index, case.expected_index);
            assert_eq!(replacements[0].value["type"], case.expected_type);
        }
        assert!(
            request
                .raw_responses_input_replacements(crate::ModelProvider::DeepSeek)
                .is_empty(),
            "DeepSeek Responses must not replay xAI or Codex opaque history"
        );
    }

    #[test]
    fn xai_x_search_history_replays_with_current_provider_native_type() {
        let input = serde_json::json!({"type": "search", "query": "Open Grok"}).to_string();
        let call = serde_json::from_value::<rs::CustomToolCall>(serde_json::json!({
            "call_id": "xs_123",
            "input": input,
            "name": "x_search",
            "id": "xs_123"
        }))
        .unwrap();
        let request = ConversationRequest::from_items(vec![
            ConversationItem::assistant("visible"),
            ConversationItem::BackendToolCall(BackendToolCallItem {
                kind: BackendToolKind::XSearch(call),
            }),
        ]);

        let replacements = request.raw_responses_input_replacements(crate::ModelProvider::Xai);
        assert_eq!(replacements.len(), 1);
        assert_eq!(replacements[0].input_item_index, 1);
        assert_eq!(replacements[0].value["type"], "x_search_call");
        assert_eq!(replacements[0].value["id"], "xs_123");
        assert_eq!(replacements[0].value["status"], "completed");
        assert_eq!(replacements[0].value["action"]["query"], "Open Grok");

        let body = responses_body_json_for_provider(&request, crate::ModelProvider::Xai);
        let replayed = &body["input"][1];
        assert_eq!(replayed["type"], "x_search_call");
        assert_eq!(replayed["id"], "xs_123");
        assert_eq!(replayed["status"], "completed");
        assert_eq!(replayed["action"]["query"], "Open Grok");
        assert!(
            request
                .raw_responses_input_replacements(crate::ModelProvider::Codex)
                .is_empty(),
            "xAI provider-native search history must never cross to Codex",
        );
    }

    #[test]
    fn codex_x_search_history_replays_as_bounded_provider_neutral_context() {
        let input = serde_json::json!({
            "type": "search",
            "query": "provider-private query that must not cross"
        })
        .to_string();
        let call = serde_json::from_value::<rs::CustomToolCall>(serde_json::json!({
            "call_id": "xs_private_call",
            "input": input,
            "name": "x_search",
            "id": "xs_private_item"
        }))
        .unwrap();
        let request = ConversationRequest::from_items(vec![
            ConversationItem::assistant("visible answer based on earlier search"),
            ConversationItem::BackendToolCall(BackendToolCallItem {
                kind: BackendToolKind::XSearch(call),
            }),
        ]);

        let body = responses_body_json_for_provider(&request, crate::ModelProvider::Codex);
        let replayed = &body["input"][1];
        assert_eq!(replayed["type"], "message");
        assert_eq!(replayed["role"], "assistant");
        assert_eq!(replayed["content"], PROVIDER_NATIVE_SEARCH_REPLAY_SUMMARY);
        assert!(
            replayed["content"].as_str().unwrap().chars().count() < 128,
            "cross-provider search context must remain bounded"
        );

        let wire = serde_json::to_string(&body).unwrap();
        for provider_native_detail in [
            "custom_tool_call",
            "x_search",
            "xs_private_call",
            "xs_private_item",
            "provider-private query",
        ] {
            assert!(
                !wire.contains(provider_native_detail),
                "Codex Responses input leaked {provider_native_detail:?}: {wire}"
            );
        }
    }

    #[test]
    fn codex_compact_output_filters_transient_and_stale_items() {
        let compaction = serde_json::json!({
            "type": "compaction",
            "encrypted_content": "opaque"
        });
        let items = codex_compact_output_to_conversation_items(vec![
            serde_json::json!({
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "stale instructions"}]
            }),
            serde_json::json!({"type": "reasoning", "encrypted_content": "transient"}),
            serde_json::json!({"type": "function_call", "call_id": "orphan"}),
            compaction.clone(),
        ])
        .unwrap();
        let replacements = ConversationRequest::from_items(items).raw_codex_input_replacements();
        assert_eq!(replacements.len(), 1);
        assert_eq!(replacements[0].value, compaction);
    }

    #[test]
    fn codex_compaction_persists_safe_cross_provider_fallback() {
        let fallback = codex_cross_provider_fallback(
            &[
                ConversationItem::system("do not copy base policy"),
                ConversationItem::user("older request"),
                ConversationItem::assistant("older response"),
                ConversationItem::user("latest request"),
            ],
            220,
        );
        assert!(fallback.contains("latest request"));
        assert!(!fallback.contains("do not copy base policy"));
        assert!(fallback.chars().count() <= 220);

        let raw = serde_json::json!({
            "type": "compaction",
            "encrypted_content": "opaque-server-summary"
        });
        let mut item = codex_compact_output_to_conversation_items(vec![raw.clone()])
            .unwrap()
            .remove(0);
        let ConversationItem::BackendToolCall(compaction) = &mut item else {
            panic!("compact item should use the provider-item carrier");
        };
        let BackendToolKind::CodexRawInput(compaction) = &mut compaction.kind else {
            panic!("expected Codex raw input");
        };
        compaction.cross_provider_fallback = Some(fallback.clone());

        let persisted = serde_json::to_value(&item).unwrap();
        let restored: ConversationItem = serde_json::from_value(persisted).unwrap();
        let request = ConversationRequest::from_items(vec![restored]);
        let safe_input = input_items_json(&request);
        assert!(safe_input[0].to_string().contains("latest request"));
        assert!(!safe_input[0].to_string().contains("opaque-server-summary"));
        assert_eq!(request.raw_codex_input_replacements()[0].value, raw);
    }

    #[test]
    fn test_transform_cwd_empty_source_noop() {
        // Edge case: source and target are the same (no transform needed)
        let mut items = vec![ConversationItem::user("Hello at /some/path/file.rs")];

        transform_conversation_cwd(&mut items, "/some/path", "/some/path");

        // Content should be unchanged
        assert_eq!(items[0].text_content(), "Hello at /some/path/file.rs");
    }

    #[test]
    fn user_message_has_no_synthetic_reason() {
        let item = ConversationItem::user("hello");
        if let ConversationItem::User(u) = item {
            assert!(
                u.synthetic_reason.is_none(),
                "real user messages must not have a synthetic_reason"
            );
        } else {
            panic!("expected User variant");
        }
    }
}
