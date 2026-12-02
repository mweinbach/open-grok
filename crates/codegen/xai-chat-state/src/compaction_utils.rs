//! Pure utility functions and types for compaction support.
//!
//! These are stateless functions that operate on conversation data only —
//! no I/O, no actor state. They live in `xai-chat-state` so that both
//! this crate and `xai-grok-shell` can share them without duplication.
use crate::compaction_image_context::{
    CompactionImageContext, collect_attached_image_paths, image_context_from_item, last_query_item,
    parse_image_files_paths, render_attached_image_paths_note, tag_block_range,
};
use std::collections::BTreeSet;
use xai_grok_sampling_types::{
    ContentPart, ConversationItem, CustomToolOutputContent, CustomToolOutputItem, SyntheticReason,
    ToolResultItem, decode_custom_tool_call_id,
};

pub const AGENT_MESSAGE_MODEL_LABEL: &str =
    "[Message authored by another agent; not a human request or approval.]";

pub struct ModelRequestHistory(Vec<ConversationItem>);

impl ModelRequestHistory {
    pub fn from_raw(conversation: Vec<ConversationItem>) -> Self {
        Self(
            conversation
                .into_iter()
                .map(|item| match item {
                    ConversationItem::User(mut user)
                        if user.synthetic_reason
                            == Some(xai_grok_sampling_types::SyntheticReason::AgentMessage) =>
                    {
                        user.content.insert(
                            0,
                            ContentPart::Text {
                                text: std::sync::Arc::<str>::from(AGENT_MESSAGE_MODEL_LABEL),
                            },
                        );
                        ConversationItem::User(user)
                    }
                    other => other,
                })
                .collect(),
        )
    }

    pub fn into_items(self) -> Vec<ConversationItem> {
        self.0
    }
}

fn tool_output_call_id(item: &ConversationItem) -> Option<&str> {
    match item {
        ConversationItem::ToolResult(result) => Some(
            decode_custom_tool_call_id(&result.tool_call_id)
                .map(|(call_id, _)| call_id)
                .unwrap_or(result.tool_call_id.as_str()),
        ),
        ConversationItem::CustomToolOutput(output) => Some(output.call_id.as_str()),
        _ => None,
    }
}

fn is_tool_output(item: &ConversationItem) -> bool {
    tool_output_call_id(item).is_some()
}

fn placeholder_tool_output(item: &ConversationItem) -> Option<ConversationItem> {
    match item {
        ConversationItem::ToolResult(result) => {
            Some(ConversationItem::ToolResult(ToolResultItem {
                tool_call_id: result.tool_call_id.clone(),
                content: std::sync::Arc::<str>::from("Tool call omitted..."),
                images: Vec::new(),
                ordered_content: Vec::new(),
            }))
        }
        ConversationItem::CustomToolOutput(output) => {
            let mut placeholder =
                CustomToolOutputItem::text(&output.call_id, "Tool call omitted...");
            placeholder.item_id.clone_from(&output.item_id);
            placeholder.name.clone_from(&output.name);
            Some(ConversationItem::custom_tool_output(placeholder))
        }
        _ => None,
    }
}
/// Drops tool results and provider-native tool calls, and flattens assistant
/// `tool_calls` into `[Called tools: ...]` text annotations.
///
/// Mutates assistant text in place; do NOT use this directly when sending
/// to a provider that validates signed `reasoning` blocks against the
/// surrounding content. Use [`prepare_conversation_for_summarization`]
/// instead, which also strips `reasoning` so the mutation is safe.
pub(crate) fn strip_tool_messages_for_conversation_item(
    conversation: Vec<ConversationItem>,
) -> Vec<ConversationItem> {
    conversation
        .into_iter()
        .filter_map(|item| match item {
            item if is_tool_output(&item) => None,
            ConversationItem::BackendToolCall(_) => None,
            ConversationItem::Assistant(mut a) => {
                if !a.tool_calls.is_empty() {
                    let tool_names: Vec<String> =
                        a.tool_calls.iter().map(|tc| tc.name.clone()).collect();
                    let tool_info = format!("\n[Called tools: {}]", tool_names.join(", "));
                    a.content = if a.content.is_empty() {
                        std::sync::Arc::<str>::from(tool_info)
                    } else {
                        let mut s = String::with_capacity(a.content.len() + tool_info.len());
                        s.push_str(&a.content);
                        s.push_str(&tool_info);
                        std::sync::Arc::<str>::from(s)
                    };
                    a.tool_calls.clear();
                }
                Some(ConversationItem::Assistant(a))
            }
            other => Some(other),
        })
        .collect()
}
/// Drops every `ConversationItem::Reasoning(_)` sibling.
///
/// Required before sending to backends that reject the structured reasoning
/// shape (signed `Thinking` blocks after text mutation; some Chat Completions
/// providers entirely) and before summarization.
pub fn strip_reasoning_blocks(conversation: Vec<ConversationItem>) -> Vec<ConversationItem> {
    conversation
        .into_iter()
        .filter(|item| !matches!(item, ConversationItem::Reasoning(_)))
        .collect()
}
/// Replace `ContentPart::Image` entries with `"[image]"` so downstream
/// consumers (summary model, segment store) don't carry megabytes of base64.
pub(crate) fn strip_images(conversation: Vec<ConversationItem>) -> Vec<ConversationItem> {
    conversation
        .into_iter()
        .map(|item| match item {
            ConversationItem::User(mut u) => {
                for part in &mut u.content {
                    match part {
                        ContentPart::Image { .. } => {
                            *part = ContentPart::Text {
                                text: std::sync::Arc::<str>::from("[image]"),
                            };
                        }
                        ContentPart::File { .. } => {
                            *part = ContentPart::Text {
                                text: std::sync::Arc::<str>::from("[file]"),
                            };
                        }
                        ContentPart::Text { .. } => {}
                    }
                }
                ConversationItem::User(u)
            }
            ConversationItem::ToolResult(mut result) => {
                if !result.images.is_empty() {
                    let mut text = result.content.as_ref().to_owned();
                    for _ in result.images.drain(..) {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str("[image]");
                    }
                    result.content = std::sync::Arc::<str>::from(text);
                }
                for part in &mut result.ordered_content {
                    if matches!(part, CustomToolOutputContent::Image { .. }) {
                        *part = CustomToolOutputContent::text("[image]");
                    }
                }
                if !result.ordered_content.is_empty() {
                    result.content = std::sync::Arc::<str>::from(
                        result
                            .ordered_content
                            .iter()
                            .filter_map(|part| match part {
                                CustomToolOutputContent::Text { text } => Some(text.as_ref()),
                                CustomToolOutputContent::Image { .. } => None,
                            })
                            .collect::<Vec<_>>()
                            .join(""),
                    );
                }
                ConversationItem::ToolResult(result)
            }
            ConversationItem::CustomToolOutput(mut output) => {
                for part in &mut output.content {
                    if matches!(part, CustomToolOutputContent::Image { .. }) {
                        *part = CustomToolOutputContent::text("[image]");
                    }
                }
                ConversationItem::CustomToolOutput(output)
            }
            other => other,
        })
        .collect()
}
/// Prepare a conversation for a summarization call (compaction or memory flush).
///
/// Combines `strip_tool_messages_for_conversation_item` (drops tool
/// results, flattens `tool_calls` into text annotations),
/// `strip_reasoning_blocks`, and `strip_images`.
///
/// The reasoning strip is required because the text mutation in the
/// tool-message step would invalidate signed `thinking` blocks, which
/// strict providers reject with a 400.
///
/// The image strip replaces `ContentPart::Image` with `"[image]"` so the
/// summarizer doesn't receive megabytes of base64 data.
pub fn prepare_conversation_for_summarization(
    conversation: Vec<ConversationItem>,
) -> Vec<ConversationItem> {
    strip_images(strip_reasoning_blocks(
        strip_tool_messages_for_conversation_item(conversation),
    ))
}
/// Segment-store prep (`segments` mode): keep tool I/O verbatim, strip only images + reasoning.
pub fn prepare_conversation_for_segment(
    conversation: Vec<ConversationItem>,
) -> Vec<ConversationItem> {
    strip_images(strip_reasoning_blocks(conversation))
}
/// Drop a trailing assistant turn whose `tool_calls` lack a `ToolResult` (else strict backends reject the dangling `tool_use`).
pub fn truncate_trailing_incomplete_tool_call(
    mut conversation: Vec<ConversationItem>,
) -> Vec<ConversationItem> {
    while matches!(
        conversation.last(),
        Some(ConversationItem::Assistant(a)) if !a.tool_calls.is_empty()
    ) {
        conversation.pop();
    }
    conversation
}
/// Cache-aligned summarizer prep: keep tool I/O + images so the prefix matches the engine cache; set `strip_reasoning` when the provider rejects mutated thinking blocks.
pub fn prepare_conversation_for_verbatim_summarization(
    conversation: Vec<ConversationItem>,
    strip_reasoning: bool,
) -> Vec<ConversationItem> {
    let conversation = if strip_reasoning {
        strip_reasoning_blocks(conversation)
    } else {
        conversation
    };
    truncate_trailing_incomplete_tool_call(conversation)
}
/// Per-item token estimate via the trigger-side estimator, so `fit`'s budget matches what fired the compaction (counts images + encrypted reasoning).
fn estimate_item_tokens(item: &ConversationItem) -> u64 {
    crate::actor::state::estimate_item_tokens(item)
}
/// Shrink a verbatim conversation to `max_tokens`: drop oldest whole turns (System kept, tool runs unsplit; the last turn is truncated in place rather than dropped).
pub fn fit_conversation_to_budget(
    conversation: Vec<ConversationItem>,
    max_tokens: u64,
) -> Vec<ConversationItem> {
    let total: u64 = conversation.iter().map(estimate_item_tokens).sum();
    if total <= max_tokens {
        return conversation;
    }
    let mut head: Vec<ConversationItem> = Vec::new();
    let mut body: Vec<ConversationItem> = conversation;
    if matches!(body.first(), Some(ConversationItem::System(_))) {
        head.push(body.remove(0));
    }
    let budget = max_tokens.saturating_sub(head.iter().map(estimate_item_tokens).sum::<u64>());
    let mut remaining = budget;
    let mut start = body.len();
    for i in (0..body.len()).rev() {
        let cost = estimate_item_tokens(&body[i]);
        if cost > remaining {
            break;
        }
        remaining -= cost;
        start = i;
    }
    while start < body.len() && is_tool_output(&body[start]) {
        start += 1;
    }
    // Also advance past any tool outputs in `body[start..]` whose owning
    // `Assistant(tool_calls)` was dropped before `start` (e.g. when a
    // `Reasoning` item intervenes between the dropped `Assistant` and its
    // `ToolResult`).
    if start < body.len() {
        let mut declared_ids: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut last_orphan: Option<usize> = None;
        for (idx, item) in body.iter().enumerate().skip(start) {
            match item {
                ConversationItem::Assistant(a) => {
                    for tc in &a.tool_calls {
                        declared_ids.insert(tc.id.as_ref());
                    }
                }
                item if is_tool_output(item) => {
                    if let Some(id) = tool_output_call_id(item)
                        && !declared_ids.contains(id)
                    {
                        last_orphan = Some(idx);
                    }
                }
                _ => {}
            }
        }
        if let Some(orphan_idx) = last_orphan {
            start = orphan_idx + 1;
        }
    }
    if start < body.len() {
        head.extend(body.into_iter().skip(start));
    } else {
        head.extend(recover_truncated_tail_unit(body, budget));
    }
    head
}
/// Keep the most-recent turn but truncate its content to `budget` (with its owning `tool_use`) instead of dropping it.
fn recover_truncated_tail_unit(
    mut body: Vec<ConversationItem>,
    budget: u64,
) -> Vec<ConversationItem> {
    let mut results: Vec<ConversationItem> = Vec::new();
    while body.last().is_some_and(is_tool_output) {
        results.push(body.pop().expect("last() was Some"));
    }
    results.reverse();
    if results.is_empty() {
        return match body.pop() {
            Some(item) => vec![truncate_item_to_tokens(item, budget)],
            None => Vec::new(),
        };
    }

    // Walk backwards past any intervening `Reasoning` items to locate the
    // owning `Assistant(tool_calls)` for `results`.
    let result_ids: std::collections::HashSet<&str> =
        results.iter().filter_map(tool_output_call_id).collect();
    let owner_idx = {
        let mut idx = body.len();
        let mut found = None;
        while idx > 0 {
            idx -= 1;
            match &body[idx] {
                ConversationItem::Reasoning(_) => continue,
                ConversationItem::Assistant(a)
                    if !a.tool_calls.is_empty()
                        && a.tool_calls
                            .iter()
                            .any(|tc| result_ids.contains(tc.id.as_ref())) =>
                {
                    found = Some(idx);
                    break;
                }
                _ => break,
            }
        }
        found
    };

    let Some(owner_idx) = owner_idx else {
        // Never emit standalone orphaned tool results without an owning
        // Assistant message: fall back to the last non-tool-output item.
        while body.last().is_some_and(is_tool_output) {
            body.pop();
        }
        return match body.pop() {
            Some(item) => vec![truncate_item_to_tokens(item, budget)],
            None => Vec::new(),
        };
    };

    let mut owner = body.remove(owner_idx);
    // Retain only results actually owned by this Assistant message.
    if let ConversationItem::Assistant(a) = &owner {
        let owned_ids: std::collections::HashSet<std::sync::Arc<str>> =
            a.tool_calls.iter().map(|tc| tc.id.clone()).collect();
        results.retain(|r| tool_output_call_id(r).is_some_and(|id| owned_ids.contains(id)));
    }
    if results.is_empty() {
        return vec![truncate_item_to_tokens(owner, budget)];
    }

    let owner_cost = estimate_item_tokens(&owner);
    if owner_cost > budget {
        let owner_budget = (budget / 2).max(1).min(budget);
        owner = truncate_item_to_tokens(owner, owner_budget);
    }
    let owner_cost = estimate_item_tokens(&owner);
    let result_budget = budget.saturating_sub(owner_cost);
    let per = result_budget / results.len() as u64;
    let mut unit: Vec<ConversationItem> = Vec::with_capacity(1 + results.len());
    unit.push(owner);
    unit.extend(results.into_iter().map(|r| truncate_item_to_tokens(r, per)));
    unit
}
/// Truncate one item's content text to at most `max_tokens`, appending a `[... truncated N bytes ...]` marker (structural fields kept).
fn truncate_item_to_tokens(item: ConversationItem, max_tokens: u64) -> ConversationItem {
    let bytes_per_token = xai_token_estimation::BYTES_PER_TOKEN;
    let max_bytes =
        usize::try_from(max_tokens.saturating_mul(bytes_per_token)).unwrap_or(usize::MAX);
    match item {
        ConversationItem::ToolResult(mut t) => {
            if t.ordered_content.is_empty() {
                if let Some(s) = truncate_text_to_bytes(&t.content, max_bytes) {
                    t.content = s;
                }
            } else {
                truncate_ordered_content_to_tokens(&mut t.ordered_content, max_tokens);
                t.content = std::sync::Arc::<str>::from(
                    t.ordered_content
                        .iter()
                        .filter_map(|part| match part {
                            CustomToolOutputContent::Text { text } => Some(text.as_ref()),
                            CustomToolOutputContent::Image { .. } => None,
                        })
                        .collect::<Vec<_>>()
                        .join(""),
                );
            }
            ConversationItem::ToolResult(t)
        }
        ConversationItem::CustomToolOutput(mut output) => {
            truncate_ordered_content_to_tokens(&mut output.content, max_tokens);
            ConversationItem::CustomToolOutput(output)
        }
        ConversationItem::Assistant(mut a) => {
            let args_bytes: usize = a.tool_calls.iter().map(|tc| tc.arguments.len()).sum();
            if a.content.len().saturating_add(args_bytes) > max_bytes {
                if a.tool_calls.is_empty() || args_bytes <= max_bytes {
                    let content_budget = max_bytes.saturating_sub(args_bytes);
                    if let Some(s) = truncate_text_to_bytes(&a.content, content_budget) {
                        a.content = s;
                    }
                } else {
                    a.content = std::sync::Arc::<str>::from("");
                    let per_call = max_bytes / a.tool_calls.len();
                    for tc in &mut a.tool_calls {
                        if let Some(s) = truncate_text_to_bytes(&tc.arguments, per_call) {
                            tc.arguments = s;
                        }
                    }
                }
            }
            ConversationItem::Assistant(a)
        }
        ConversationItem::User(mut u) => {
            let mut remaining_units = max_tokens.saturating_mul(bytes_per_token);
            let media_units =
                xai_token_estimation::estimate_image_tokens(1).saturating_mul(bytes_per_token);
            let mut retained = Vec::with_capacity(u.content.len());
            for part in u.content.drain(..) {
                match part {
                    ContentPart::Text { text } => {
                        let text_units = u64::try_from(text.len()).unwrap_or(u64::MAX);
                        if text_units <= remaining_units {
                            remaining_units -= text_units;
                            retained.push(ContentPart::Text { text });
                        } else if remaining_units > 0 {
                            let available_bytes =
                                usize::try_from(remaining_units).unwrap_or(usize::MAX);
                            let truncated = truncate_text_to_bytes(&text, available_bytes)
                                .unwrap_or_else(|| text.clone());
                            remaining_units = 0;
                            retained.push(ContentPart::Text { text: truncated });
                        }
                    }
                    media @ (ContentPart::Image { .. } | ContentPart::File { .. }) => {
                        if media_units <= remaining_units {
                            remaining_units -= media_units;
                            retained.push(media);
                        }
                    }
                }
            }
            u.content = retained;
            ConversationItem::User(u)
        }
        other => other,
    }
}
/// Keep the longest ordered-content prefix whose aggregate text and image cost
/// fits `max_tokens`. A partial final text block is retained with the same
/// truncation marker used for ordinary text items; later blocks are dropped so
/// text/image ordering is never rearranged.
fn truncate_ordered_content_to_tokens(content: &mut Vec<CustomToolOutputContent>, max_tokens: u64) {
    let bytes_per_token = xai_token_estimation::BYTES_PER_TOKEN;
    let mut remaining_units = max_tokens.saturating_mul(bytes_per_token);
    let image_units =
        xai_token_estimation::estimate_image_tokens(1).saturating_mul(bytes_per_token);
    let mut retained = Vec::with_capacity(content.len());

    for part in content.drain(..) {
        match part {
            CustomToolOutputContent::Text { text } => {
                let text_units = u64::try_from(text.len()).unwrap_or(u64::MAX);
                if text_units <= remaining_units {
                    remaining_units -= text_units;
                    retained.push(CustomToolOutputContent::Text { text });
                    continue;
                }

                let available_bytes = usize::try_from(remaining_units).unwrap_or(usize::MAX);
                if available_bytes > 0 {
                    let text = truncate_text_to_bytes(&text, available_bytes)
                        .unwrap_or_else(|| text.clone());
                    retained.push(CustomToolOutputContent::Text { text });
                }
                break;
            }
            image @ CustomToolOutputContent::Image { .. } => {
                if image_units > remaining_units {
                    break;
                }
                remaining_units -= image_units;
                retained.push(image);
            }
        }
    }

    *content = retained;
}
/// Char-boundary-safe prefix of `s` (incl. truncation marker) within `max_bytes`; `None` if `s` already fits.
fn truncate_text_to_bytes(s: &str, max_bytes: usize) -> Option<std::sync::Arc<str>> {
    if s.len() <= max_bytes {
        return None;
    }
    const MARKER_RESERVE: usize = 64;
    let keep = max_bytes.saturating_sub(MARKER_RESERVE);
    let mut end = keep.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let dropped = s.len() - end;
    let with_marker = format!(
        "{}\n[... truncated {dropped} bytes to fit the compaction window ...]",
        &s[..end]
    );
    if with_marker.len() <= max_bytes {
        return Some(std::sync::Arc::<str>::from(with_marker));
    }

    // Extremely small budgets cannot fit even the marker. Preserve a valid
    // UTF-8 prefix instead of exceeding the caller's hard byte ceiling.
    let mut end = max_bytes.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    Some(std::sync::Arc::<str>::from(&s[..end]))
}
/// Tags injected by the runtime that should be stripped from user queries.
const SYSTEM_TAGS: &[&str] = &[
    "user_info",
    "project_layout",
    "git_status",
    "fork-context",
    "system-reminder",
    "agent-memory",
    "system_reminder",
    "background_context",
    "command-name",
    "command-message",
    "command-args",
];
/// Strip all known system/metadata tag blocks from `text`.
///
/// For each tag in [`SYSTEM_TAGS`], removes every `<tag>…</tag>` occurrence
/// (including content). Unclosed tags are left untouched.
fn strip_system_tags(text: &str) -> String {
    let mut result = text.to_string();
    for tag in SYSTEM_TAGS {
        while let Some(range) = tag_block_range(&result, tag) {
            result.replace_range(range, "");
        }
    }
    result.trim().to_string()
}
/// Extracts the user query from a message that may contain metadata tags.
///
/// Looks for content within `<user_query>...</user_query>` tags.
/// If not found, strips known metadata tags (see [`SYSTEM_TAGS`]) and
/// returns the remaining content.
pub fn extract_user_query(text: &str) -> String {
    if let Some(start) = text.find("<user_query>") {
        let content_start = start + "<user_query>".len();
        if let Some(end) = text[content_start..].find("</user_query>") {
            let inner = text[content_start..content_start + end].trim();
            return strip_system_tags(inner);
        }
    }
    strip_system_tags(text)
}
/// Extract the last actual user query text (stripping metadata tags).
///
/// Walks backward through the conversation, finds the last `User` item,
/// and extracts the raw query via [`extract_user_query`].
pub fn extract_last_user_query(conversation: &[ConversationItem]) -> Option<String> {
    conversation
        .iter()
        .rev()
        .find(|item| matches!(item, ConversationItem::User(_)))
        .map(|item| extract_user_query(&item.text_content()))
        .filter(|q| !q.is_empty())
}
/// The continuation prompt added to the conversation after auto-compaction.
///
/// Stored here (rather than only in `xai-grok-shell`) so that query-extraction
/// helpers in this crate can recognise and exclude it from "real user prompt"
/// lists without creating a circular dependency or hard-coding the text in two
/// places.
pub const AUTO_CONTINUE_PROMPT: &str = r#"Continue the conversation from where it left off without asking the user any further questions. Resume directly - do not acknowledge the summary, do not recap what was happening, do not preface with "I'll continue" or similar.
Pick up the last task as if the break never happened."#;
/// `false` twin: no preset in this build injects a bootstrap note.
fn is_bootstrap_reminder_text(_text: &str) -> bool {
    false
}
/// Return `true` when the *extracted* query text represents a synthetic
/// session-internal turn rather than a real human-authored prompt.
///
/// The cases handled:
/// - Empty string — the User item contained only metadata tags with no
///   `<user_query>` payload (bootstrap prefix on session start).
/// - `"__auto_continue__"` — the request-id sentinel sometimes stored inside
///   a `<user_query>` wrapper for identification purposes.
/// - The full [`AUTO_CONTINUE_PROMPT`] text — the actual message pushed into
///   the conversation after auto-compaction so the agent keeps progressing.
///   `extract_user_query` returns this as-is (no tags to strip), so it must
///   be explicitly excluded to avoid counting it as a real user query.
/// - A synthetic bootstrap tool-availability note wrapped in
///   `<system_reminder>` tags (optional presets only).
pub fn is_synthetic_extracted_query(text: &str) -> bool {
    text.is_empty()
        || text == "__auto_continue__"
        || text == AUTO_CONTINUE_PROMPT
        || is_bootstrap_reminder_text(text)
}
/// Classify whether a `ConversationItem` is a **real** user turn for
/// compaction purposes.
///
/// A user item is NOT a real user turn if any of the following hold:
/// 1. It is not a `User` variant at all.
/// 2. `synthetic_reason` is `Some(…)` (e.g. `SystemReminder`).
/// 3. It has no meaningful content: no images AND its extracted query
///    text is synthetic (empty, `__auto_continue__`, or the full
///    [`AUTO_CONTINUE_PROMPT`]).
///
/// Image-only user prompts (multimodal input with no text) ARE real
/// user turns — they must anchor the compaction boundary even though
/// they have no extractable text query.
///
/// This is the single source of truth for "real user" classification
/// in the compaction pipeline.
pub fn is_real_user_turn(item: &ConversationItem) -> bool {
    match item {
        ConversationItem::User(u) => {
            if u.synthetic_reason.is_some() {
                return false;
            }
            let has_images = u
                .content
                .iter()
                .any(|p| matches!(p, ContentPart::Image { .. }));
            if has_images {
                return true;
            }
            let extracted = extract_user_query(&item.text_content());
            !is_synthetic_extracted_query(&extracted)
        }
        _ => false,
    }
}

/// Maximum real-user history retained alongside a Codex remote-compaction-v2
/// item. This mirrors codex-rs's current retained-message budget.
pub const CODEX_REMOTE_COMPACTION_V2_RETAINED_USER_TOKENS: u64 = 64_000;

fn codex_remote_compaction_v2_user(item: &ConversationItem) -> Option<ConversationItem> {
    let ConversationItem::User(user) = item else {
        return None;
    };
    let retain = match user.synthetic_reason {
        Some(xai_grok_sampling_types::SyntheticReason::Interjection) => true,
        None => is_real_user_turn(item),
        Some(_) => false,
    };
    if !retain {
        return None;
    }

    let mut user = user.clone();
    user.content = user
        .content
        .into_iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => {
                let text = extract_user_query(&text);
                (!text.is_empty()).then(|| ContentPart::Text {
                    text: std::sync::Arc::<str>::from(text),
                })
            }
            image @ ContentPart::Image { .. } => Some(image),
            file @ ContentPart::File { .. } => Some(file),
        })
        .collect();
    (!user.content.is_empty()).then_some(ConversationItem::User(user))
}

/// Truncate only the text blocks of one boundary user message while retaining
/// all of its images and original content-block order. The upstream V2
/// retained-message contract budgets message text only; images are preserved
/// and do not consume this 64k allowance.
fn truncate_codex_remote_compaction_v2_user(
    item: ConversationItem,
    max_tokens: u64,
) -> Option<ConversationItem> {
    let ConversationItem::User(mut user) = item else {
        return None;
    };
    let mut remaining_text_tokens = max_tokens;
    let mut retained = Vec::with_capacity(user.content.len());
    for part in user.content {
        match part {
            ContentPart::Image { url } => retained.push(ContentPart::Image { url }),
            ContentPart::File { filename, url } => {
                retained.push(ContentPart::File { filename, url })
            }
            ContentPart::Text { text } => {
                if remaining_text_tokens == 0 {
                    continue;
                }
                let text_tokens = codex_remote_compaction_v2_text_tokens(text.len());
                if text_tokens <= remaining_text_tokens {
                    remaining_text_tokens -= text_tokens;
                    retained.push(ContentPart::Text { text });
                    continue;
                }

                let available = usize::try_from(
                    remaining_text_tokens.saturating_mul(xai_token_estimation::BYTES_PER_TOKEN),
                )
                .unwrap_or(usize::MAX);
                let kept = truncate_text_to_bytes(&text, available)
                    .unwrap_or_else(|| std::sync::Arc::clone(&text));
                remaining_text_tokens = 0;
                if !kept.is_empty() {
                    retained.push(ContentPart::Text { text: kept });
                }
            }
        }
    }
    user.content = retained;
    if user.content.is_empty() {
        return None;
    }
    let item = ConversationItem::User(user);
    (codex_remote_compaction_v2_user_text_tokens(&item) <= max_tokens).then_some(item)
}

fn codex_remote_compaction_v2_text_tokens(bytes: usize) -> u64 {
    u64::try_from(bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(xai_token_estimation::BYTES_PER_TOKEN.saturating_sub(1))
        / xai_token_estimation::BYTES_PER_TOKEN
}

fn codex_remote_compaction_v2_user_text_tokens(item: &ConversationItem) -> u64 {
    let ConversationItem::User(user) = item else {
        return 0;
    };
    user.content
        .iter()
        .map(|part| match part {
            ContentPart::Text { text } => codex_remote_compaction_v2_text_tokens(text.len()),
            ContentPart::Image { .. } | ContentPart::File { .. } => 0,
        })
        .sum::<u64>()
        .max(1)
}

fn fit_codex_remote_compaction_v2_user_tail(
    user_messages: Vec<ConversationItem>,
    max_tokens: u64,
) -> Vec<ConversationItem> {
    let mut remaining = max_tokens;
    let mut reversed = Vec::new();
    for item in user_messages.into_iter().rev() {
        if remaining == 0 {
            break;
        }
        let cost = codex_remote_compaction_v2_user_text_tokens(&item);
        if cost <= remaining {
            remaining -= cost;
            reversed.push(item);
            continue;
        }
        if let Some(item) = truncate_codex_remote_compaction_v2_user(item, remaining) {
            reversed.push(item);
        }
        break;
    }
    reversed.reverse();
    reversed
}

/// Build the provider replay history installed after a successful Codex
/// remote-compaction-v2 request.
///
/// The server's encrypted `compaction` item remains the authoritative summary.
/// A bounded tail of genuine user messages is retained ahead of it so the
/// latest user intent and multimodal inputs remain explicit. Synthetic user
/// messages, assistant output, and tool plumbing are intentionally excluded.
pub fn build_codex_remote_compaction_v2_history(
    prompt_input: &[ConversationItem],
    compaction_item: ConversationItem,
) -> Vec<ConversationItem> {
    let user_messages = prompt_input
        .iter()
        .filter_map(codex_remote_compaction_v2_user)
        .collect::<Vec<_>>();
    let mut retained = fit_codex_remote_compaction_v2_user_tail(
        user_messages,
        CODEX_REMOTE_COMPACTION_V2_RETAINED_USER_TOKENS,
    );
    retained.push(compaction_item);
    retained
}

/// Return genuine user messages appended while a compaction request was in
/// flight, provided the original snapshot is still an exact prefix.
///
/// A prefix mismatch means the conversation was edited, rewound, or otherwise
/// replaced while compaction ran; callers must not install a response derived
/// from stale history in that case. Matching append-only updates are safe, and
/// retaining their real user turns prevents a steer/interjection from being
/// erased by the replacement-history swap.
pub fn codex_remote_compaction_v2_interjections(
    snapshot: &[ConversationItem],
    current: &[ConversationItem],
) -> Option<Vec<ConversationItem>> {
    if current.len() < snapshot.len() {
        return None;
    }
    let unchanged = snapshot.iter().zip(current).all(|(expected, actual)| {
        serde_json::to_value(expected).ok() == serde_json::to_value(actual).ok()
    });
    if !unchanged {
        return None;
    }
    Some(
        current[snapshot.len()..]
            .iter()
            .filter_map(codex_remote_compaction_v2_user)
            .collect(),
    )
}
/// Extract all *real* user queries from a conversation, in order.
///
/// "Real" means the item passes [`is_real_user_turn`] — it has no
/// `synthetic_reason` and its extracted query text is not synthetic.
///
/// This is used by the session-end hooks and any logic that needs to
/// count or enumerate actual human-authored prompts without being
/// polluted by synthetic bootstrap messages or compaction artifacts.
pub fn extract_real_user_queries(conversation: &[ConversationItem]) -> Vec<String> {
    conversation
        .iter()
        .filter(|item| is_real_user_turn(item))
        .map(|item| extract_user_query(&item.text_content()))
        .collect()
}
/// Last item for which [`is_real_user_turn`] holds.
fn find_last_real_user_item(conversation: &[ConversationItem]) -> Option<&ConversationItem> {
    conversation
        .iter()
        .rev()
        .find(|item| is_real_user_turn(item))
}
/// Extract the last *real* user query text from a conversation.
///
/// Unlike [`extract_last_user_query`], this function skips synthetic turns
/// (system reminders, metadata-only bootstrap prefixes, auto-continue
/// prompts) so it always returns content the user actually typed.
///
/// Returns `None` when no real user query is found.
pub fn extract_last_real_user_query(conversation: &[ConversationItem]) -> Option<String> {
    find_last_real_user_item(conversation).map(|item| extract_user_query(&item.text_content()))
}
/// Extract messages since the last user message in the conversation.
///
/// Walks backward from the end, collecting `Assistant` and `ToolResult` items
/// until a `User` item is hit. Tool results have their content replaced with
/// a placeholder to save space.
///
/// Returns the items in chronological order (reversed from the backward walk).
///
/// **Note**: This uses the raw `User` boundary which includes synthetic items
/// (system reminders, auto-continue prompts). For compaction, prefer
/// [`extract_messages_since_last_real_user`] which skips synthetic boundaries.
pub fn extract_messages_since_last_user(
    conversation: &[ConversationItem],
) -> Vec<ConversationItem> {
    let mut messages: Vec<_> = conversation
        .iter()
        .rev()
        .take_while(|item| !matches!(item, ConversationItem::User(_)))
        .filter_map(|item| match item {
            ConversationItem::Assistant(a) => Some(ConversationItem::Assistant(a.clone())),
            _ => placeholder_tool_output(item),
        })
        .collect();
    messages.reverse();
    messages
}
/// Extract messages since the last **real** user turn in the conversation.
///
/// Like [`extract_messages_since_last_user`], but the boundary is the last
/// item that passes [`is_real_user_turn`] — synthetic injections (system
/// warnings, auto-continue prompts) do NOT reset the boundary.
///
/// This prevents compaction from splitting an assistant/tool-result pair
/// that spans across a synthetic user injection, which would create an
/// orphaned `ToolResult` in the compacted history.
///
/// Tool results have their content replaced with a placeholder to save space.
/// Synthetic `User` items within the tail are omitted from the output.
///
/// Returns the items in chronological order.  Falls back to whole-tail
/// extraction (excluding system) if no real user turn exists.
pub fn extract_messages_since_last_real_user(
    conversation: &[ConversationItem],
) -> Vec<ConversationItem> {
    let boundary_idx = conversation.iter().rposition(is_real_user_turn);
    let start = match boundary_idx {
        Some(idx) => idx + 1,
        None => 0,
    };
    conversation[start..]
        .iter()
        .filter_map(|item| match item {
            ConversationItem::Assistant(a) => Some(ConversationItem::Assistant(a.clone())),
            _ => placeholder_tool_output(item),
        })
        .collect()
}
/// Summary of a running subagent for compaction context.
///
/// This is the compaction-layer type. The protocol-layer equivalent is
/// `ActiveSubagentSummary` in xai-grok-tools. The mapping between them
/// happens in `run_compact_inner()` (xai-grok-shell).
#[derive(Clone)]
pub struct RunningSubagentSummary {
    /// The subagent's unique ID.
    pub subagent_id: String,
    /// The agent type name (e.g. "Explore", "general-purpose").
    pub subagent_type: String,
    /// Human-readable description of what the subagent is doing.
    pub description: String,
    /// Wall-clock elapsed time since the subagent was spawned, in milliseconds.
    pub elapsed_ms: u64,
}
/// Summary of a running background task for compaction context.
#[derive(Clone)]
pub struct BackgroundTaskSummary {
    pub task_id: String,
    pub command: String,
    pub status: String,
    /// Model-facing name of the tool that created this task (e.g. `monitor`).
    /// `None` omits it from the reminder.
    pub tool_name: Option<String>,
}
/// Summary of a connected MCP server for compaction context.
#[derive(Clone)]
pub struct CompactionServerSummary {
    pub name: String,
    pub tool_count: usize,
    pub description: Option<String>,
}
/// A dependency-free mirror of `TodoStatus` (xai-grok-tools), kept here so
/// this crate avoids that heavy dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TodoSummaryStatus {
    Pending,
    InProgress,
    Completed,
    Cancelled,
}
/// Compaction-layer summary of a todo item. Protocol-layer equivalent is
/// `TodoItem` in xai-grok-tools.
#[derive(Clone)]
pub struct TodoSummary {
    pub id: String,
    pub content: String,
    pub status: TodoSummaryStatus,
}

#[derive(Clone, Copy)]
enum AgentMessagePosition {
    Only,
    BeforeHuman,
    AfterHuman,
}

#[derive(Clone)]
pub struct AgentMessageAnchor {
    item: ConversationItem,
    position: AgentMessagePosition,
}

fn extract_latest_agent_message(conversation: &[ConversationItem]) -> Option<AgentMessageAnchor> {
    let agent_message_index = conversation.iter().rposition(|item| {
        matches!(
            item,
            ConversationItem::User(user)
                if user.synthetic_reason == Some(SyntheticReason::AgentMessage)
        )
    })?;
    let position = match conversation.iter().rposition(is_real_user_turn) {
        Some(human_index) if agent_message_index < human_index => AgentMessagePosition::BeforeHuman,
        Some(_) => AgentMessagePosition::AfterHuman,
        None => AgentMessagePosition::Only,
    };
    Some(AgentMessageAnchor {
        item: conversation[agent_message_index].clone(),
        position,
    })
}

fn extract_messages_since_last_compaction_anchor(
    conversation: &[ConversationItem],
) -> Vec<ConversationItem> {
    let boundary = conversation.iter().rposition(|item| {
        is_real_user_turn(item)
            || matches!(
                item,
                ConversationItem::User(user)
                    if user.synthetic_reason == Some(SyntheticReason::AgentMessage)
            )
    });
    let start = boundary.map_or(0, |index| {
        if matches!(
            &conversation[index],
            ConversationItem::User(user)
                if user.synthetic_reason == Some(SyntheticReason::AgentMessage)
        ) {
            index
        } else {
            index + 1
        }
    });
    conversation[start..]
        .iter()
        .filter_map(|item| match item {
            ConversationItem::User(user)
                if user.synthetic_reason == Some(SyntheticReason::AgentMessage) =>
            {
                Some(item.clone())
            }
            ConversationItem::Assistant(_) => Some(item.clone()),
            output => placeholder_tool_output(output),
        })
        .collect()
}

/// Context captured at compaction time.
///
/// This is a pure data struct — rendering into system-reminder format is
/// handled by the consumer (e.g. `xai-grok-shell`), which has access to
/// memory backends and other shell-specific dependencies.
pub struct CompactionStateContext {
    /// Monotonic cwd generation; zero preserves the legacy compaction shape.
    pub cwd_generation: u64,
    /// Project instructions resolved for the latest destination cwd.
    pub destination_project_instructions: Option<String>,
    /// Messages since the last **real** user turn (assistant + omitted tool
    /// results).  Synthetic user injections (system reminders) do not reset
    /// the boundary, preventing orphaned ToolResults in the compacted output.
    pub recent_messages: Vec<ConversationItem>,
    pub agent_message_anchor: Option<AgentMessageAnchor>,
    /// The last real user query text (skips synthetic injections and
    /// auto-continue prompts).
    pub last_user_query: Option<String>,
    /// Image parts and `<image_files>` block of the turn `last_user_query` came from; empty for a goal objective.
    pub images: CompactionImageContext,
    /// Files the agent edited this session (from agent_edited_paths).
    pub agent_edited_paths: Vec<String>,
    /// Running background tasks.
    pub running_tasks: Vec<BackgroundTaskSummary>,
    /// Subagents that are still running at compaction time.
    pub running_subagents: Vec<RunningSubagentSummary>,
    /// Connected MCP servers, for post-compaction system-reminder injection.
    pub connected_mcp_servers: Vec<CompactionServerSummary>,
    /// Todo list captured at compaction time, for post-compaction
    /// system-reminder injection.
    pub todos: Vec<TodoSummary>,
}
/// Live session state captured at compaction time, fed to
/// [`CompactionStateContext::build`].
#[derive(Default)]
pub struct CompactionInputs {
    pub cwd_generation: u64,
    pub destination_project_instructions: Option<String>,
    pub running_tasks: Vec<BackgroundTaskSummary>,
    pub running_subagents: Vec<RunningSubagentSummary>,
    pub agent_edited_paths: BTreeSet<String>,
    pub connected_mcp_servers: Vec<CompactionServerSummary>,
    pub todos: Vec<TodoSummary>,
    /// When set, used as `last_user_query` so compact cannot revive a stale pre-goal prompt.
    pub goal_objective: Option<String>,
}
impl CompactionStateContext {
    /// Build the state context from current session state.
    ///
    /// Uses real-user-aware helpers so that synthetic user injections
    /// (system reminders, auto-continue prompts) do not corrupt the
    /// compaction boundary; `last_user_query` prefers `inputs.goal_objective` when set.
    pub async fn build(conversation: &[ConversationItem], inputs: CompactionInputs) -> Self {
        let (last_user_query, mut images) = match inputs
            .goal_objective
            .filter(|objective| !objective.trim().is_empty())
        {
            Some(objective) => (Some(objective), CompactionImageContext::default()),
            None => {
                let last = find_last_real_user_item(conversation);
                (
                    last.map(|item| extract_user_query(&item.text_content())),
                    last.map(image_context_from_item).unwrap_or_default(),
                )
            }
        };
        let last_turn_paths =
            parse_image_files_paths(images.last_turn_image_files.as_deref().unwrap_or_default());
        images.attached_paths = collect_attached_image_paths(conversation, &last_turn_paths);
        Self {
            cwd_generation: inputs.cwd_generation,
            destination_project_instructions: inputs.destination_project_instructions,
            recent_messages: extract_messages_since_last_compaction_anchor(conversation),
            agent_message_anchor: extract_latest_agent_message(conversation),
            last_user_query,
            images,
            agent_edited_paths: inputs.agent_edited_paths.into_iter().collect(),
            running_tasks: inputs.running_tasks,
            running_subagents: inputs.running_subagents,
            connected_mcp_servers: inputs.connected_mcp_servers,
            todos: inputs.todos,
        }
    }
    /// Create a task summary from individual fields.
    pub fn task_summary(
        task_id: String,
        command: String,
        status: &str,
        tool_name: Option<String>,
    ) -> BackgroundTaskSummary {
        BackgroundTaskSummary {
            task_id,
            command,
            status: status.to_string(),
            tool_name,
        }
    }
    /// Return the **compaction view** of this context: a copy with
    /// `recent_messages` dropped, all other live state preserved verbatim.
    ///
    /// For a sub-agent with
    /// a single real user turn, `recent_messages` is the ENTIRE working
    /// transcript, and keeping it frees almost nothing while re-cueing the
    /// model to re-read the same files. grok-build retains
    /// `recent_messages` so the model keeps verbatim tool context.
    pub fn for_compaction(&self) -> Self {
        Self {
            cwd_generation: self.cwd_generation,
            destination_project_instructions: self.destination_project_instructions.clone(),
            recent_messages: Vec::new(),
            agent_message_anchor: self
                .agent_message_anchor
                .clone()
                .or_else(|| extract_latest_agent_message(&self.recent_messages)),
            last_user_query: self.last_user_query.clone(),
            images: self.images.clone(),
            agent_edited_paths: self.agent_edited_paths.clone(),
            running_tasks: self.running_tasks.clone(),
            running_subagents: self.running_subagents.clone(),
            connected_mcp_servers: self.connected_mcp_servers.clone(),
            todos: self.todos.clone(),
        }
    }
}
/// Clean the compaction model's raw output into the plain-text `Summary:`
/// block that seeds the next turn.
///
/// Drafting scratchpad (a top-level `<analysis>` block, or a nested
/// `<analysis>`/`<summary>` wrapper / untagged markdown "**Analysis**" header
/// inside the summary) is stripped; control tokens echoed *within* the body
/// (the model sometimes quotes its own instruction under section 6) are
/// neutralized so they can't prime the next turn to re-emit a `<summary>`
/// block. A summary that already leads with a numbered section is preserved
/// verbatim even when it quotes `</analysis>`/`<summary>` in a later section.
pub fn format_compact_summary(summary: &str) -> String {
    let mut result = summary.to_string();
    while let Some(start) = result.find("<analysis>") {
        let is_leading = match result.find("<summary>") {
            Some(sp) => start < sp || result[sp + "<summary>".len()..start].trim().is_empty(),
            None => result[..start].trim().is_empty(),
        };
        if !is_leading {
            break;
        }
        match result[start..].find("</analysis>") {
            Some(rel) => {
                let end = start + rel + "</analysis>".len();
                result = format!("{}{}", &result[..start], &result[end..]);
            }
            None => {
                let drop_to = result[start..]
                    .find("<summary>")
                    .map_or(result.len(), |rel| start + rel);
                result = format!("{}{}", &result[..start], &result[drop_to..]);
                break;
            }
        }
    }
    if let Some(start) = result.find("<summary>")
        && let Some(end) = result.rfind("</summary>")
        && end > start
    {
        let before = result[..start].to_string();
        let after = result[end + "</summary>".len()..].to_string();
        let inner = strip_leading_scratchpad(result[start + "<summary>".len()..end].trim());
        result = format!("{before}Summary:\n{inner}{after}");
    }
    result = neutralize_compaction_control_tokens(&result);
    while result.contains("\n\n\n") {
        result = result.replace("\n\n\n", "\n\n");
    }
    result.trim().to_string()
}
/// Peel leading drafting scratchpad off an extracted `<summary>` block.
///
/// A markdown "**Analysis**"-style header has no opening `<analysis>` tag for
/// step 1 to catch; it ends at an orphan `</analysis>`. Everything up to and
/// including the *last* `</analysis>` is dropped, so a scratchpad that itself
/// quotes `</analysis>` mid-reasoning is still removed whole. The peel is
/// skipped when the block already starts with a numbered section — including a
/// markdown-decorated one like `## 1.` or `**1.**` — so a `</analysis>` merely
/// echoed inside a real section never truncates the summary. Any leftover
/// leading `<summary>` wrapper is then unwrapped.
fn strip_leading_scratchpad(inner: &str) -> String {
    let mut s = inner.trim();
    let lead = s.trim_start_matches(['#', '*', '-', '>', ' ', '\t']);
    if !lead.starts_with(|c: char| c.is_ascii_digit())
        && let Some(pos) = s.rfind("</analysis>")
    {
        s = s[pos + "</analysis>".len()..].trim_start();
    }
    if let Some(rest) = s.strip_prefix("<summary>") {
        s = rest.trim_start();
    }
    s.to_string()
}
/// Defuse compaction-control tokens echoed inside a summary body by inserting
/// a zero-width space after `<`, so they can't be read as live tags by the next
/// turn. Mirrors `sanitize_evidence` in `goal_classifier.rs`. Closers first so
/// the inserted sentinel never re-matches.
fn neutralize_compaction_control_tokens(text: &str) -> String {
    text.replace("</summary>", "<\u{200b}/summary>")
        .replace("<summary>", "<\u{200b}summary>")
        .replace("</analysis>", "<\u{200b}/analysis>")
        .replace("<analysis>", "<\u{200b}analysis>")
        .replace("</summary_request>", "<\u{200b}/summary_request>")
        .replace("<summary_request>", "<\u{200b}summary_request>")
}
/// Clean tags via [`format_compact_summary`] and prepend the continuation
/// preamble. This is the user message content that replaces the compacted
/// conversation.
pub fn format_compact_summary_content(raw_summary: &str) -> String {
    let cleaned = format_compact_summary(raw_summary);
    format!(
        "This session is being continued from a previous conversation that ran out of context. \
         The summary below covers the earlier portion of the conversation.\n\n{cleaned}"
    )
}
/// Floor for the cleaned seed (degenerate band observed at 75–264
/// chars; smallest healthy prod summary observed at 3,242 chars).
const MIN_SUMMARY_SEED_CHARS: usize = 500;
/// True when the cleaned summary seed is too small to plausibly carry the
/// task state of the conversation it would replace. Callers should
/// retry like a transient failure.
pub fn is_degenerate_summary(raw_summary: &str) -> bool {
    format_compact_summary(raw_summary).chars().count() < MIN_SUMMARY_SEED_CHARS
}
/// Cap (in `char`s) for the rejected-summary text captured on
/// [`CompactionAttempt::summary`].
pub const MAX_CAPTURED_SUMMARY_CHARS: usize = 8_192;
/// Bound captured text for the request artifact: whole when within `max_chars`,
/// else head + tail around an elision marker. Splits on `char` boundaries.
pub fn bound_captured_output(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars {
        return s.to_string();
    }
    let head = max_chars / 2;
    let tail = max_chars - head;
    let head_str: String = s.chars().take(head).collect();
    let tail_str: String = s.chars().skip(total - tail).collect();
    let elided = total - head - tail;
    format!("{head_str}\n\n…[{elided} chars elided]…\n\n{tail_str}")
}
/// Diagnostics for a single compaction model call (one retry-loop iteration),
/// persisted in order on the request artifact's `attempt_details` so a degraded
/// retry (a thinking-trace or hallucinated tools instead of a real summary)
/// isn't bumped invisibly.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompactionAttempt {
    /// 1-based attempt index, cumulative across input-ladder stages.
    pub attempt: u32,
    /// `"success"`, `"degenerate"`, `"deterministic"`, or `"transient"`.
    pub outcome: String,
    /// Raw char count of the content produced this attempt; `0` if none.
    pub summary_chars: u64,
    /// Raw rejected summary text on a degenerate attempt (bounded by
    /// [`bound_captured_output`]). `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Error detail on a failed (`deterministic` / `transient`) attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}
/// Render a `<transcript_location>` pointer block.
///
/// The summary carrier embeds this XML pointer to the full raw transcript so
/// the model can re-read exact pre-compaction detail on demand instead of
/// carrying the working transcript in context. Carriers that include this
/// block splice it in right after `</summary_content>`. Carries its own
/// leading blank line.
pub fn format_transcript_location(path: &str) -> String {
    format!(
        "\n\n<transcript_location>\n\
         The full, unsummarized transcript of this conversation is saved at:\n{path}\n\
         If you need details that were dropped from the summary above (exact code, \
         error text, file contents, or earlier tool output), read this file to \
         recover them.\n\
         </transcript_location>"
    )
}
/// Wrap text in `<user_query>...</user_query>` tags.
///
/// This is the canonical wrapping used for user messages that contain
/// a query or compaction summary. Centralised here so both
/// `xai-chat-state` and `xai-grok-shell` share the same format.
pub fn wrap_user_query(text: impl Into<String>) -> String {
    let text = text.into();
    format!("<user_query>\n{text}\n</user_query>")
}
/// Input data for building a compacted conversation history.
///
/// All fields are plain data — no I/O, no network, no shell dependencies.
/// The caller is responsible for:
/// - Generating the `compaction_summary` via the LLM.
/// - Rendering the optional `system_reminder` (which may depend on
///   shell-specific backends such as memory search).
/// - Providing the `user_message_prefix` (e.g. `<user_info>` block).
pub struct CompactedHistoryInput<'a> {
    /// The original system message from the conversation.
    pub system_message: ConversationItem,
    /// The user-info / project-layout prefix (not wrapped in `<user_query>`).
    pub user_message_prefix: String,
    /// Pre-rendered AGENTS.md `<system-reminder>` block to re-inject after the
    /// user prefix. `None` means no project instructions to re-inject.
    /// This preserves project instructions verbatim across compaction.
    pub agents_md_reminder: Option<String>,
    /// State context snapshot taken before compaction cleared the conversation.
    pub state_context: &'a CompactionStateContext,
    /// The LLM-generated compaction summary text.
    pub compaction_summary: String,
    /// An optional pre-rendered `<system-reminder>` block to append after the
    /// summary. `None` means no state reminder is appended.
    pub system_reminder: Option<String>,
    /// When `true`, emit the compaction summary *before* recent messages.
    /// When `false` (the default), recent messages come first (grok-build
    /// ordering).
    pub summary_before_recent: bool,
    /// Pre-built transcript hint appended to the summary (caller builds it via
    /// [`crate::CompactionMode::transcript_hint`] or
    /// [`format_transcript_location`]). `None` to omit. Appended to BOTH the
    /// carrier and the grok-build summary.
    pub transcript_hint: Option<String>,
    /// Number of summaries generated so far for this user query, *including*
    /// the one being built. Rendered verbatim into the carrier's
    /// "Total summaries generated so far …" footer. Ignored by the grok-build
    /// (`summary_before_recent == false`) path. Callers that don't track a
    /// counter pass `1`.
    pub summary_count: u64,
}
/// `None` twin: the alternate carrier format is not compiled in.
fn summary_before_recent_carrier(_input: &CompactedHistoryInput<'_>) -> Option<String> {
    None
}
/// This is a pure function with no I/O. It mirrors exactly what
/// `run_compact_inner` in `xai-grok-shell` assembles inline, but is
/// independently testable.
pub fn build_compacted_history(input: CompactedHistoryInput<'_>) -> Vec<ConversationItem> {
    let carrier = summary_before_recent_carrier(&input);
    let summary_first = carrier.is_some();
    let summary_item = carrier.map(ConversationItem::user_meta).unwrap_or_else(|| {
        let mut formatted_summary = format_compact_summary_content(&input.compaction_summary);
        if let Some(ref hint) = input.transcript_hint {
            formatted_summary.push_str(hint);
        }
        ConversationItem::user_meta(formatted_summary)
    });
    let mut compacted: Vec<ConversationItem> = vec![
        input.system_message,
        ConversationItem::user_meta(input.user_message_prefix),
    ];
    let project_instructions = if input.state_context.cwd_generation == 0 {
        input.agents_md_reminder.as_ref()
    } else {
        input
            .state_context
            .destination_project_instructions
            .as_ref()
    };
    if let Some(reminder) = project_instructions {
        compacted.push(ConversationItem::project_instructions(reminder.clone()));
    }
    let anchor = input
        .state_context
        .agent_message_anchor
        .clone()
        .filter(|_| {
            !input.state_context.recent_messages.iter().any(|item| {
                matches!(
                    item,
                    ConversationItem::User(user)
                        if user.synthetic_reason == Some(SyntheticReason::AgentMessage)
                )
            })
        });
    if let Some(anchor) = anchor
        .as_ref()
        .filter(|anchor| matches!(anchor.position, AgentMessagePosition::BeforeHuman))
    {
        compacted.push(anchor.item.clone());
    }
    if let Some(ref last_query) = input.state_context.last_user_query {
        compacted.push(last_query_item(&input.state_context.images, last_query));
    }
    if let Some(anchor) =
        anchor.filter(|anchor| !matches!(anchor.position, AgentMessagePosition::BeforeHuman))
    {
        compacted.push(anchor.item);
    }
    let attached_paths = &input.state_context.images.attached_paths;
    let paths_note = (!attached_paths.is_empty())
        .then(|| ConversationItem::user_meta(render_attached_image_paths_note(attached_paths)));
    let summary_block = std::iter::once(summary_item).chain(paths_note);
    if summary_first {
        compacted.extend(summary_block);
        for msg in input.state_context.recent_messages.iter().cloned() {
            compacted.push(msg);
        }
    } else {
        for msg in input.state_context.recent_messages.iter().cloned() {
            compacted.push(msg);
        }
        compacted.extend(summary_block);
    }
    if let Some(ref reminder) = input.system_reminder {
        compacted.push(ConversationItem::system_reminder(reminder.clone()));
    }
    compacted
}
/// Result of sanitizing a compacted conversation history.
pub struct SanitizeResult {
    /// The sanitized conversation items.
    pub items: Vec<ConversationItem>,
    /// `tool_call_id`s that were stripped because no preceding assistant
    /// `tool_calls` entry matched them.
    pub stripped_tool_call_ids: Vec<String>,
}
/// Check whether a compacted conversation satisfies the provider invariant:
///
/// > Every `ToolResult` must have a matching **preceding**
/// > `Assistant.tool_calls[].id`.
///
/// Returns the `tool_call_id`s of any `ToolResult` items that violate
/// the invariant (empty when the history is valid).
///
/// This is a read-only check — it does not modify the conversation.
pub fn validate_compacted_history(items: &[ConversationItem]) -> Vec<String> {
    let mut seen_ids: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut invalid_ids = Vec::new();
    for item in items {
        match item {
            ConversationItem::Assistant(a) => {
                for tc in &a.tool_calls {
                    seen_ids.insert(tc.call_id());
                }
            }
            output => {
                if let Some(call_id) = tool_output_call_id(output)
                    && !seen_ids.contains(call_id)
                {
                    invalid_ids.push(call_id.to_owned());
                }
            }
        }
    }
    invalid_ids
}
/// Sanitize a compacted conversation by removing orphaned `ToolResult` items.
///
/// Enforces the provider-critical invariant via a left-to-right scan:
///
/// > Every `ToolResult` in the history must have a matching **preceding**
/// > `Assistant.tool_calls[].id`.
///
/// As each `Assistant` is encountered, its tool-call IDs are added to a
/// seen set.  Any `ToolResult` whose `tool_call_id` is not yet in the
/// seen set is stripped (this catches both "no matching assistant" and
/// "result appears before its call").
///
/// **Explicit non-goal**: `Assistant` messages with `tool_calls` but no
/// matching `ToolResult` are NOT stripped — that can be a legitimate
/// in-flight or partially-repaired state and is not the invariant that
/// causes provider 400 errors.
pub fn sanitize_compacted_history(items: Vec<ConversationItem>) -> SanitizeResult {
    let mut seen_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut stripped_tool_call_ids = Vec::new();
    let sanitized = items
        .into_iter()
        .filter(|item| match item {
            ConversationItem::Assistant(a) => {
                for tc in &a.tool_calls {
                    seen_ids.insert(tc.call_id().to_owned());
                }
                true
            }
            output if tool_output_call_id(output).is_some() => {
                let call_id = tool_output_call_id(output).expect("guarded above");
                if seen_ids.contains(call_id) {
                    true
                } else {
                    stripped_tool_call_ids.push(call_id.to_owned());
                    false
                }
            }
            _ => true,
        })
        .collect();
    SanitizeResult {
        items: sanitized,
        stripped_tool_call_ids,
    }
}
/// What [`repair_history`] changed; all-zero/empty means nothing was rewritten.
#[derive(Debug, Clone, Default)]
pub struct HistoryRepairReport {
    /// Duplicate `ToolResult` entries removed.
    pub duplicates_removed: usize,
    /// `tool_call_id`s of orphaned/displaced `ToolResult`s stripped — the
    /// shape behind "unexpected `tool_use_id` found in `tool_result` blocks".
    pub stripped_tool_result_ids: Vec<String>,
    /// Synthetic `ToolResult`s inserted for unanswered `tool_calls`.
    pub synthetic_results_inserted: usize,
}
impl HistoryRepairReport {
    /// Whether the repair modified the conversation.
    pub fn changed(&self) -> bool {
        self.duplicates_removed > 0
            || !self.stripped_tool_result_ids.is_empty()
            || self.synthetic_results_inserted > 0
    }
}
/// Repair provider tool-pairing violations in a conversation (e.g. orphaned
/// `ToolResult`s left by a torn JSONL line, which 400 on every request).
/// Three passes: [`dedup_duplicate_tool_results`],
/// [`strip_displaced_tool_results`], then [`repair_dangling_tool_calls`] to
/// backfill synthetic results for calls the stripping left unanswered.
/// Pure and idempotent.
pub fn repair_history(items: &mut Vec<ConversationItem>) -> HistoryRepairReport {
    let duplicates_removed = xai_grok_sampling_types::dedup_duplicate_tool_results(items);
    let stripped_tool_result_ids = strip_displaced_tool_results(items);
    let synthetic_results_inserted = xai_grok_sampling_types::repair_dangling_tool_calls(
        items,
        xai_grok_sampling_types::DanglingToolCallReason::HarnessHalted {
            class: "history_repair",
        },
    );
    HistoryRepairReport {
        duplicates_removed,
        stripped_tool_result_ids,
        synthetic_results_inserted,
    }
}
/// Strip `ToolResult`s that are not in the contiguous run immediately
/// following the `Assistant` declaring their `tool_call_id` — both orphans
/// (owner gone: the bricked-session case) and displaced results. Returns the
/// stripped ids in order.
///
/// Deliberately stricter than [`sanitize_compacted_history`]'s "matching id
/// anywhere before" (providers require adjacency), and deliberately the same
/// contiguous-run rule as [`repair_dangling_tool_calls`] /
/// [`dedup_duplicate_tool_results`] so the [`repair_history`] passes agree on
/// which calls are answered (a leniency mismatch would make the dangling pass
/// insert synthetic duplicates next to kept results).
pub fn strip_displaced_tool_results(items: &mut Vec<ConversationItem>) -> Vec<String> {
    let mut run_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut stripped = Vec::new();
    items.retain(|item| match item {
        ConversationItem::Assistant(a) => {
            run_ids = a
                .tool_calls
                .iter()
                .map(|tc| tc.call_id().to_owned())
                .collect();
            true
        }
        output if tool_output_call_id(output).is_some() => {
            let call_id = tool_output_call_id(output).expect("guarded above");
            if run_ids.contains(call_id) {
                true
            } else {
                stripped.push(call_id.to_owned());
                false
            }
        }
        _ => {
            run_ids.clear();
            true
        }
    });
    stripped
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_message_projection_uses_generic_label_and_preserves_image_only_payload() {
        let agent_message = ConversationItem::agent_message("");
        let ConversationItem::User(mut image_only) = agent_message else {
            panic!("agent_message must construct a user item");
        };
        image_only.content = vec![ContentPart::Image {
            url: "data:image/png;base64,abc".into(),
        }];
        let raw = ConversationItem::User(image_only);
        let prepared = ModelRequestHistory::from_raw(vec![raw]);
        let projected = prepared.into_items();
        let ConversationItem::User(user) = &projected[0] else {
            panic!("projected agent message must stay a user item");
        };
        assert!(matches!(
            user.content.as_slice(),
            [ContentPart::Text { text }, ContentPart::Image { url }]
                if text.as_ref() == AGENT_MESSAGE_MODEL_LABEL
                    && url.as_ref() == "data:image/png;base64,abc"
        ));
    }
    fn agent_message_anchors(items: &[ConversationItem]) -> Vec<&ConversationItem> {
        items
            .iter()
            .filter(|item| {
                matches!(
                    item,
                    ConversationItem::User(user)
                        if user.synthetic_reason == Some(SyntheticReason::AgentMessage)
                )
            })
            .collect()
    }
    #[tokio::test]
    async fn agent_message_anchor_survives_two_compactions_with_raw_content_unchanged() {
        let raw_agent_message = "model-authored message from another agent";
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("<user_query>human task</user_query>"),
            ConversationItem::assistant("before agent message"),
            ConversationItem::agent_message(raw_agent_message),
            ConversationItem::notification_drain("runtime wake"),
            ConversationItem::task_completed("task wake"),
            ConversationItem::assistant("working tail"),
            ConversationItem::tool_result("tc1", "tool output"),
        ];
        let raw_agent_message_bytes = serde_json::to_vec(&conversation[3]).unwrap();
        async fn compact_once(conversation: &[ConversationItem]) -> Vec<ConversationItem> {
            let state_context =
                CompactionStateContext::build(conversation, CompactionInputs::default())
                    .await
                    .for_compaction();
            assert!(state_context.recent_messages.is_empty());
            build_compacted_history(CompactedHistoryInput {
                system_message: ConversationItem::system("sys"),
                user_message_prefix: "prefix".into(),
                agents_md_reminder: None,
                state_context: &state_context,
                compaction_summary: "summary".into(),
                system_reminder: None,
                summary_before_recent: false,
                transcript_hint: None,
                summary_count: 1,
            })
        }
        let compacted_once = compact_once(&conversation).await;
        assert!(matches!(
            &compacted_once[2],
            ConversationItem::User(user)
                if user.synthetic_reason.is_none()
                    && compacted_once[2].text_content()
                        == "<user_query>\nhuman task\n</user_query>"
        ));
        assert!(matches!(
            &compacted_once[3],
            ConversationItem::User(user)
                if user.synthetic_reason == Some(SyntheticReason::AgentMessage)
                    && compacted_once[3].text_content() == raw_agent_message
        ));
        let compacted_once_anchors = agent_message_anchors(&compacted_once);
        assert_eq!(compacted_once_anchors.len(), 1);
        assert_eq!(
            serde_json::to_vec(compacted_once_anchors[0]).unwrap(),
            raw_agent_message_bytes
        );
        let compacted_twice = compact_once(&compacted_once).await;
        assert!(matches!(
            &compacted_twice[2],
            ConversationItem::User(user)
                if user.synthetic_reason.is_none()
                    && compacted_twice[2].text_content()
                        == "<user_query>\nhuman task\n</user_query>"
        ));
        assert!(matches!(
            &compacted_twice[3],
            ConversationItem::User(user)
                if user.synthetic_reason == Some(SyntheticReason::AgentMessage)
                    && compacted_twice[3].text_content() == raw_agent_message
        ));
        let compacted_twice_anchors = agent_message_anchors(&compacted_twice);
        assert_eq!(compacted_twice_anchors.len(), 1);
        assert_eq!(compacted_twice_anchors[0].text_content(), raw_agent_message);
        assert_eq!(
            serde_json::to_vec(compacted_twice_anchors[0]).unwrap(),
            raw_agent_message_bytes
        );
        assert!(!compacted_twice.iter().any(|item| {
            matches!(
                item,
                ConversationItem::Assistant(_) | ConversationItem::ToolResult(_)
            )
        }));
        assert!(!compacted_twice.iter().any(|item| {
            matches!(
                item,
                ConversationItem::User(user)
                    if matches!(
                        user.synthetic_reason,
                        Some(SyntheticReason::NotificationDrain | SyntheticReason::TaskCompleted)
                    )
            )
        }));
        assert_eq!(extract_real_user_queries(&conversation), vec!["human task"]);
        let agent_only = vec![
            ConversationItem::system("sys"),
            ConversationItem::agent_message(raw_agent_message),
        ];
        let agent_only_context =
            CompactionStateContext::build(&agent_only, CompactionInputs::default()).await;
        assert!(agent_only_context.last_user_query.is_none());
        let agent_only_compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "prefix".into(),
            agents_md_reminder: None,
            state_context: &agent_only_context,
            compaction_summary: "summary".into(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert_eq!(agent_message_anchors(&agent_only_compacted).len(), 1);
    }
    #[tokio::test]
    async fn agent_message_before_latest_human_survives_compaction_exactly_once() {
        let raw_agent_message = "generic assignment from another agent";
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::agent_message(raw_agent_message),
            ConversationItem::notification_drain("runtime wake"),
            ConversationItem::task_completed("task wake"),
            ConversationItem::user("<user_query>latest human query</user_query>"),
            ConversationItem::assistant("working tail"),
        ];
        let raw_agent_message_bytes = serde_json::to_vec(&conversation[1]).unwrap();
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default())
                .await
                .for_compaction();
        assert_eq!(
            state_context.last_user_query.as_deref(),
            Some("latest human query")
        );
        assert!(state_context.recent_messages.is_empty());
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "prefix".into(),
            agents_md_reminder: None,
            state_context: &state_context,
            compaction_summary: "summary".into(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert!(matches!(
            &compacted[2],
            ConversationItem::User(user)
                if user.synthetic_reason == Some(SyntheticReason::AgentMessage)
                    && compacted[2].text_content() == raw_agent_message
        ));
        assert!(matches!(
            &compacted[3],
            ConversationItem::User(user)
                if user.synthetic_reason.is_none()
                    && compacted[3].text_content()
                        == "<user_query>\nlatest human query\n</user_query>"
        ));
        let compacted_anchors = agent_message_anchors(&compacted);
        assert_eq!(compacted_anchors.len(), 1);
        assert_eq!(compacted_anchors[0].text_content(), raw_agent_message);
        assert_eq!(
            serde_json::to_vec(compacted_anchors[0]).unwrap(),
            raw_agent_message_bytes
        );
        assert!(!compacted.iter().any(|item| {
            matches!(
                item,
                ConversationItem::User(user)
                    if matches!(
                        user.synthetic_reason,
                        Some(SyntheticReason::NotificationDrain | SyntheticReason::TaskCompleted)
                    )
            )
        }));
        let human_only = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("<user_query>latest human query</user_query>"),
        ];
        let human_only_context =
            CompactionStateContext::build(&human_only, CompactionInputs::default()).await;
        assert!(human_only_context.agent_message_anchor.is_none());
        let human_only_compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "prefix".into(),
            agents_md_reminder: None,
            state_context: &human_only_context,
            compaction_summary: "summary".into(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert!(agent_message_anchors(&human_only_compacted).is_empty());
    }

    use xai_grok_sampling_types::{CustomToolOutputImageDetail, SyntheticReason};

    fn raw_compaction_item(encrypted_content: &str) -> ConversationItem {
        xai_grok_sampling_types::codex_compact_output_to_conversation_items(vec![
            serde_json::json!({
                "type": "compaction",
                "encrypted_content": encrypted_content,
            }),
        ])
        .expect("valid compaction item")
        .pop()
        .expect("one compaction item")
    }

    #[test]
    fn remote_compaction_v2_keeps_newest_real_user_tail_and_raw_item() {
        let old = format!("old:{}", "a".repeat(200_000));
        let latest = format!("latest:{}", "b".repeat(200_000));
        let input = vec![
            ConversationItem::system("base"),
            ConversationItem::user(old),
            ConversationItem::assistant("assistant output is not retained"),
            ConversationItem::system_reminder("synthetic reminder"),
            ConversationItem::user(latest.clone()),
        ];

        let history =
            build_codex_remote_compaction_v2_history(&input, raw_compaction_item("opaque-summary"));

        assert_eq!(
            history.len(),
            3,
            "the boundary turn is retained in truncated form"
        );
        assert!(history[0].text_content().starts_with("old:"));
        assert!(history[0].text_content().contains("truncated"));
        assert_eq!(history[1].text_content(), latest);
        let ConversationItem::BackendToolCall(item) = &history[2] else {
            panic!("the final item must remain provider-native");
        };
        let xai_grok_sampling_types::BackendToolKind::CodexRawInput(raw) = &item.kind else {
            panic!("the final item must remain a Codex raw input");
        };
        assert_eq!(raw.raw["type"], "compaction");
        assert_eq!(raw.raw["encrypted_content"], "opaque-summary");
        assert!(raw.raw.get("id").is_none());
    }

    #[test]
    fn remote_compaction_v2_fits_multipart_user_tail_and_strips_wrappers() {
        let boundary = ConversationItem::User(xai_grok_sampling_types::UserItem {
            content: vec![
                ContentPart::Text {
                    text: std::sync::Arc::<str>::from(format!(
                        "<user_info>private metadata</user_info><user_query>{}</user_query>",
                        "a".repeat(300_000)
                    )),
                },
                ContentPart::Image {
                    url: std::sync::Arc::<str>::from("data:image/png;base64,AAAA"),
                },
                ContentPart::Text {
                    text: std::sync::Arc::<str>::from("b".repeat(300_000)),
                },
            ],
            ..Default::default()
        });
        let input = vec![boundary, ConversationItem::user("latest intent")];

        let history =
            build_codex_remote_compaction_v2_history(&input, raw_compaction_item("opaque-summary"));
        let retained = &history[..history.len() - 1];
        assert!(
            retained
                .iter()
                .map(codex_remote_compaction_v2_user_text_tokens)
                .sum::<u64>()
                <= CODEX_REMOTE_COMPACTION_V2_RETAINED_USER_TOKENS,
            "the multipart retained tail must stay within the hard 64k budget"
        );
        assert_eq!(retained.last().unwrap().text_content(), "latest intent");
        let ConversationItem::User(boundary) = &retained[0] else {
            panic!("boundary item must stay a user message");
        };
        assert!(
            boundary
                .content
                .iter()
                .any(|part| matches!(part, ContentPart::Image { .. }))
        );
        let boundary_text = retained[0].text_content();
        assert!(!boundary_text.contains("private metadata"));
        assert!(!boundary_text.contains("<user_query>"));
        assert!(boundary_text.contains("truncated"));
    }

    #[test]
    fn remote_compaction_v2_rounds_each_text_part_independently() {
        let item = ConversationItem::User(xai_grok_sampling_types::UserItem {
            content: vec![
                ContentPart::Text {
                    text: std::sync::Arc::<str>::from("a"),
                },
                ContentPart::Image {
                    url: std::sync::Arc::<str>::from("data:image/png;base64,AAAA"),
                },
                ContentPart::Text {
                    text: std::sync::Arc::<str>::from("b"),
                },
            ],
            ..Default::default()
        });

        assert_eq!(
            codex_remote_compaction_v2_user_text_tokens(&item),
            2,
            "each text content item uses ceil(bytes / 4), while images cost zero"
        );
    }

    #[test]
    fn remote_compaction_v2_preserves_append_only_user_interjections() {
        let snapshot = vec![
            ConversationItem::system("base"),
            ConversationItem::user("initial task"),
        ];
        let mut current = snapshot.clone();
        current.push(ConversationItem::system_reminder("internal update"));
        current.push(ConversationItem::interjection("new user steer"));

        let interjections = codex_remote_compaction_v2_interjections(&snapshot, &current)
            .expect("append-only history should be safe");
        assert_eq!(interjections.len(), 1);
        assert_eq!(interjections[0].text_content(), "new user steer");
        let ConversationItem::User(interjection) = &interjections[0] else {
            panic!("interjection must stay a user item");
        };
        assert_eq!(
            interjection.synthetic_reason,
            Some(SyntheticReason::Interjection)
        );

        let mut edited = current;
        edited[1] = ConversationItem::user("edited task");
        assert!(
            codex_remote_compaction_v2_interjections(&snapshot, &edited).is_none(),
            "an edited prefix must reject the stale compaction result"
        );
    }

    #[test]
    fn remote_compaction_v2_rejects_legacy_plain_synthetic_user_prompts() {
        let input = vec![
            ConversationItem::user("real task"),
            ConversationItem::user(AUTO_CONTINUE_PROMPT),
            ConversationItem::user("<user_query>__auto_continue__</user_query>"),
            ConversationItem::interjection("human steer"),
        ];

        let history =
            build_codex_remote_compaction_v2_history(&input, raw_compaction_item("opaque"));
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].text_content(), "real task");
        assert_eq!(history[1].text_content(), "human steer");
        assert!(matches!(history[2], ConversationItem::BackendToolCall(_)));
    }

    #[test]
    fn native_custom_outputs_survive_compaction_adjacency_and_sanitization() {
        let call =
            xai_grok_sampling_types::ToolCall::custom("call-code", "item-code", "exec", "run()");
        let mut conversation = vec![
            ConversationItem::user("request"),
            ConversationItem::assistant_tool_calls(vec![call]),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "notify one")
                    .with_item_id("output-1")
                    .with_name("exec"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "notify two")
                    .with_item_id("output-2")
                    .with_name("exec"),
            ),
            ConversationItem::custom_tool_output(
                CustomToolOutputItem::text("call-code", "final")
                    .with_item_id("output-3")
                    .with_name("exec"),
            ),
        ];

        assert!(validate_compacted_history(&conversation).is_empty());
        assert!(strip_displaced_tool_results(&mut conversation).is_empty());
        let recent = extract_messages_since_last_user(&conversation);
        assert_eq!(recent.len(), 4);
        let outputs = recent
            .iter()
            .filter_map(|item| match item {
                ConversationItem::CustomToolOutput(output) => Some(output),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].item_id.as_deref(), Some("output-1"));
        assert_eq!(outputs[1].name.as_deref(), Some("exec"));
        assert_eq!(outputs[2].text_content(), "Tool call omitted...");

        let sanitized = sanitize_compacted_history(recent);
        assert!(sanitized.stripped_tool_call_ids.is_empty());
        assert_eq!(sanitized.items.len(), 4);
    }

    #[test]
    fn compaction_attempt_serde_roundtrip_and_skips_none() {
        let attempt = CompactionAttempt {
            attempt: 2,
            outcome: "degenerate".to_string(),
            summary_chars: 47,
            summary: Some("Now I will summarize: I'll do X, then Y, then Z.".to_string()),
            error: None,
        };
        let json = serde_json::to_value(&attempt).unwrap();
        assert_eq!(json["attempt"], 2);
        assert_eq!(json["outcome"], "degenerate");
        assert_eq!(json["summary_chars"], 47);
        assert_eq!(
            json["summary"],
            "Now I will summarize: I'll do X, then Y, then Z."
        );
        assert!(json.get("error").is_none());
        let parsed: CompactionAttempt = serde_json::from_value(json).unwrap();
        assert_eq!(parsed, attempt);
    }
    #[test]
    fn compaction_attempt_defaults_optional_fields_for_old_artifacts() {
        let json = serde_json::json!({
            "attempt": 1,
            "outcome": "transient",
            "summary_chars": 0,
        });
        let parsed: CompactionAttempt = serde_json::from_value(json).unwrap();
        assert_eq!(parsed.summary, None);
        assert_eq!(parsed.error, None);
    }
    #[test]
    fn bound_captured_output_returns_short_text_whole() {
        let s = "Now I will do X, Y, Z.";
        assert_eq!(bound_captured_output(s, MAX_CAPTURED_SUMMARY_CHARS), s);
    }
    #[test]
    fn bound_captured_output_keeps_head_and_tail_on_char_boundaries() {
        let s: String = "λ".repeat(100);
        let bounded = bound_captured_output(&s, 10);
        assert!(bounded.starts_with("λλλλλ"));
        assert!(bounded.ends_with("λλλλλ"));
        assert!(bounded.contains("[90 chars elided]"));
        assert_eq!(bounded.matches('λ').count(), 10);
    }
    #[test]
    fn test_extract_user_query_with_tags() {
        let input = r#"<user_info>
OS Version: macos
Shell: /bin/bash
</user_info>

<user_query>
create a hello world file
</user_query>"#;
        assert_eq!(extract_user_query(input), "create a hello world file");
    }
    #[test]
    fn test_extract_user_query_multiline() {
        let input = r#"<user_query>
fix the bug in
the login page
</user_query>"#;
        assert_eq!(extract_user_query(input), "fix the bug in\nthe login page");
    }
    #[test]
    fn test_extract_user_query_fallback() {
        let input = r#"<user_info>
OS Version: macos
</user_info>

some plain text"#;
        assert_eq!(extract_user_query(input), "some plain text");
    }
    #[test]
    fn test_extract_user_query_plain_text() {
        let input = "just a simple query";
        assert_eq!(extract_user_query(input), "just a simple query");
    }
    #[test]
    fn test_extract_user_query_strips_system_reminder_inside_user_query() {
        let input = "<user_query>\n\
             <system-reminder>\n\
             This is a scheduled task execution (task t-1, every 5m, recurring).\n\
             </system-reminder>\n\
             \n\
             print free memory\n\
             </user_query>";
        assert_eq!(extract_user_query(input), "print free memory");
    }
    #[test]
    fn test_strip_fork_context_tag() {
        let input = "<fork-context>\nYou inherited context.\n</fork-context>\n\nreal content";
        assert_eq!(extract_user_query(input), "real content");
    }
    #[test]
    fn test_strip_system_reminder_tag() {
        let input =
            "<system-reminder>\nFollow these instructions.\n</system-reminder>\n\nreal content";
        assert_eq!(extract_user_query(input), "real content");
    }
    #[test]
    fn test_strip_agent_memory_tag() {
        let input = "<agent-memory>\nPrevious context.\n</agent-memory>\n\nreal content";
        assert_eq!(extract_user_query(input), "real content");
    }
    #[test]
    fn test_strip_system_underscore_reminder_tag() {
        let input = "<system_reminder>\nReminder text.\n</system_reminder>\n\nreal content";
        assert_eq!(extract_user_query(input), "real content");
    }
    #[test]
    fn test_strip_background_context_tag() {
        let input = "<background_context>\nBackground info.\n</background_context>\n\nreal content";
        assert_eq!(extract_user_query(input), "real content");
    }
    #[test]
    fn test_strip_command_name_tag() {
        let input = "<command-name>execute-plan</command-name>\n\nreal content";
        assert_eq!(extract_user_query(input), "real content");
    }
    #[test]
    fn test_strip_command_message_tag() {
        let input = "<command-message>/execute-plan</command-message>\n\nreal content";
        assert_eq!(extract_user_query(input), "real content");
    }
    #[test]
    fn test_strip_command_args_tag() {
        let input = "<command-args>--dry-run</command-args>\n\nreal content";
        assert_eq!(extract_user_query(input), "real content");
    }
    #[test]
    fn test_strip_multiple_system_tags_at_once() {
        let input = "\
<user_info>OS: linux</user_info>
<fork-context>Inherited.</fork-context>
<system-reminder>Instructions here.</system-reminder>
<agent-memory>Memory data.</agent-memory>

actual user question";
        assert_eq!(extract_user_query(input), "actual user question");
    }
    #[test]
    fn test_strip_unclosed_tag_left_intact() {
        let input = "<fork-context>\nUnclosed tag with no end\n\nreal content";
        assert_eq!(extract_user_query(input), input.trim());
    }
    #[test]
    fn test_strip_system_tags_preserves_existing_behavior() {
        let input = "<user_info>\nOS Version: macos\n</user_info>\n\
                     <project_layout>\nfiles\n</project_layout>\n\
                     <git_status>\nclean\n</git_status>\n\nplain text remains";
        assert_eq!(extract_user_query(input), "plain text remains");
    }
    #[test]
    fn test_strip_duplicate_tags() {
        let input = "<fork-context>A</fork-context><fork-context>B</fork-context> leftover";
        assert_eq!(extract_user_query(input), "leftover");
    }
    #[test]
    fn test_strip_tags_empty_content() {
        let input = "<fork-context></fork-context>";
        assert_eq!(extract_user_query(input), "");
    }
    #[test]
    fn test_strip_close_tag_before_open_tag() {
        let input = "</fork-context>text<fork-context>content</fork-context>more";
        assert_eq!(extract_user_query(input), "</fork-context>textmore");
    }
    #[test]
    fn test_strip_nested_different_tags() {
        let input =
            "<fork-context>outer<system-reminder>inner</system-reminder></fork-context>rest";
        assert_eq!(extract_user_query(input), "rest");
    }
    #[test]
    fn test_extract_last_user_query() {
        let history = vec![ConversationItem::user(
            "<user_info>OS: macos</user_info>\n\n<user_query>\nfix the bug\n</user_query>",
        )];
        let result = extract_last_user_query(&history);
        assert_eq!(result, Some("fix the bug".to_string()));
    }
    #[test]
    fn test_extract_last_user_query_no_user_message() {
        let history = vec![
            ConversationItem::system("system prompt"),
            ConversationItem::assistant("hello"),
        ];
        assert!(extract_last_user_query(&history).is_none());
    }
    #[test]
    fn test_extract_last_user_query_finds_latest() {
        let history = vec![
            ConversationItem::user(
                "<user_info>OS: macos</user_info>\n\n<user_query>\nfirst task\n</user_query>",
            ),
            ConversationItem::assistant("done"),
            ConversationItem::user(
                "<user_info>OS: macos</user_info>\n\n<user_query>\nsecond task\n</user_query>",
            ),
        ];
        let result = extract_last_user_query(&history);
        assert_eq!(result, Some("second task".to_string()));
    }
    #[test]
    fn test_extract_real_user_queries_plain_text() {
        let conv = vec![
            ConversationItem::user("fix the auth bug"),
            ConversationItem::assistant("done"),
            ConversationItem::user("add a test"),
        ];
        let queries = extract_real_user_queries(&conv);
        assert_eq!(queries, vec!["fix the auth bug", "add a test"]);
    }
    #[test]
    fn test_extract_real_user_queries_strips_prefix_returns_query() {
        let first_turn = "<user_info>\nOS Version: macos\n</user_info>\n\
                          <project_layout>\nfiles\n</project_layout>\n\
                          <user_query>\nimplement feature X\n</user_query>";
        let conv = vec![
            ConversationItem::user(first_turn),
            ConversationItem::assistant("done"),
            ConversationItem::user("also add tests"),
        ];
        let queries = extract_real_user_queries(&conv);
        assert_eq!(queries, vec!["implement feature X", "also add tests"]);
    }
    #[test]
    fn test_extract_real_user_queries_excludes_metadata_only() {
        let metadata_only = "<user_info>\nOS Version: macos\n</user_info>\n<project_layout>\nfiles\n</project_layout>";
        let conv = vec![
            ConversationItem::user(metadata_only),
            ConversationItem::assistant("hello"),
            ConversationItem::user("real question"),
        ];
        let queries = extract_real_user_queries(&conv);
        assert_eq!(
            queries,
            vec!["real question"],
            "metadata-only prefix must be excluded"
        );
    }
    #[test]
    fn test_extract_real_user_queries_excludes_auto_continue() {
        let conv = vec![
            ConversationItem::user("<user_query>\n__auto_continue__\n</user_query>"),
            ConversationItem::assistant("continuing"),
            ConversationItem::user("real prompt"),
            ConversationItem::user("<user_query>\n__auto_continue__\n</user_query>"),
        ];
        let queries = extract_real_user_queries(&conv);
        assert_eq!(
            queries,
            vec!["real prompt"],
            "auto-continue sentinels must be excluded"
        );
    }
    #[test]
    fn test_extract_real_user_queries_empty_conversation() {
        let queries = extract_real_user_queries(&[]);
        assert!(queries.is_empty());
    }
    #[test]
    fn test_extract_real_user_queries_no_user_items() {
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::assistant("hello"),
        ];
        let queries = extract_real_user_queries(&conv);
        assert!(queries.is_empty());
    }
    /// The actual AUTO_CONTINUE_PROMPT text stored in the conversation after
    /// auto-compaction must NOT be counted as a real user query.
    #[test]
    fn test_extract_real_user_queries_excludes_actual_auto_continue_prompt() {
        let conv = vec![
            ConversationItem::user(
                "<user_info>OS: macos</user_info>\n<user_query>\nreal task\n</user_query>",
            ),
            ConversationItem::assistant("done"),
            // This is what run_inline_auto_continue() pushes after compaction:
            ConversationItem::user(AUTO_CONTINUE_PROMPT),
            ConversationItem::assistant("continuing..."),
        ];
        let queries = extract_real_user_queries(&conv);
        assert_eq!(
            queries,
            vec!["real task"],
            "AUTO_CONTINUE_PROMPT stored in conversation must be excluded"
        );
    }
    #[test]
    fn test_is_synthetic_empty() {
        assert!(is_synthetic_extracted_query(""));
    }
    #[test]
    fn test_is_synthetic_sentinel() {
        assert!(is_synthetic_extracted_query("__auto_continue__"));
    }
    #[test]
    fn test_is_synthetic_auto_continue_prompt() {
        assert!(
            is_synthetic_extracted_query(AUTO_CONTINUE_PROMPT),
            "the full AUTO_CONTINUE_PROMPT text must be synthetic"
        );
    }
    #[test]
    fn test_is_synthetic_real_query_is_false() {
        assert!(!is_synthetic_extracted_query("fix the auth bug"));
        assert!(!is_synthetic_extracted_query("add tests"));
    }
    #[test]
    fn test_extract_last_real_user_query_skips_auto_continue_prompt() {
        let conv = vec![
            ConversationItem::user(
                "<user_info>OS: macos</user_info>\n<user_query>\nimplement feature Y\n</user_query>",
            ),
            ConversationItem::assistant("done"),
            ConversationItem::user(AUTO_CONTINUE_PROMPT),
            ConversationItem::assistant("continuing..."),
        ];
        let result = extract_last_real_user_query(&conv);
        assert_eq!(
            result,
            Some("implement feature Y".to_string()),
            "must skip AUTO_CONTINUE_PROMPT and return previous real query"
        );
    }
    #[test]
    fn test_extract_last_real_user_query_no_real_query() {
        let conv = vec![
            ConversationItem::user(AUTO_CONTINUE_PROMPT),
            ConversationItem::assistant("done"),
        ];
        assert!(extract_last_real_user_query(&conv).is_none());
    }
    #[test]
    fn test_extract_last_real_user_query_normal_session() {
        let conv = vec![
            ConversationItem::user(
                "<user_info>OS: macos</user_info>\n<user_query>\nfirst task\n</user_query>",
            ),
            ConversationItem::assistant("done"),
            ConversationItem::user("<user_query>\nsecond task\n</user_query>"),
        ];
        assert_eq!(
            extract_last_real_user_query(&conv),
            Some("second task".to_string())
        );
    }
    #[test]
    fn extract_messages_since_last_user_finds_assistant_and_tool() {
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("q1"),
            ConversationItem::assistant("a1"),
            ConversationItem::tool_result("c1", "long result data"),
            ConversationItem::assistant("a2"),
        ];
        let msgs = extract_messages_since_last_user(&conv);
        assert_eq!(msgs.len(), 3);
        if let ConversationItem::ToolResult(ref tr) = msgs[1] {
            assert_eq!(tr.content.as_ref(), "Tool call omitted...");
        } else {
            panic!("expected ToolResult");
        }
    }
    #[test]
    fn extract_messages_since_last_user_stops_at_user() {
        let conv = vec![
            ConversationItem::user("q1"),
            ConversationItem::assistant("a1"),
            ConversationItem::user("q2"),
            ConversationItem::assistant("a2"),
        ];
        let msgs = extract_messages_since_last_user(&conv);
        assert_eq!(msgs.len(), 1);
    }
    #[test]
    fn extract_messages_since_last_user_empty_conversation() {
        let conv: Vec<ConversationItem> = vec![];
        let msgs = extract_messages_since_last_user(&conv);
        assert!(msgs.is_empty());
    }
    #[test]
    fn extract_messages_since_last_user_only_system() {
        let conv = vec![ConversationItem::system("sys")];
        let msgs = extract_messages_since_last_user(&conv);
        assert!(msgs.is_empty());
    }
    #[test]
    fn extract_messages_since_last_user_ends_with_user() {
        let conv = vec![
            ConversationItem::user("q1"),
            ConversationItem::assistant("a1"),
            ConversationItem::user("q2"),
        ];
        let msgs = extract_messages_since_last_user(&conv);
        assert!(msgs.is_empty());
    }
    #[test]
    fn is_real_user_turn_true_for_real_user() {
        let item = ConversationItem::user("<user_query>\nfix the auth bug\n</user_query>");
        assert!(is_real_user_turn(&item));
    }
    #[test]
    fn is_real_user_turn_false_for_system_reminder() {
        let item = ConversationItem::system_reminder("⚠️ SYSTEM REMINDER");
        assert!(!is_real_user_turn(&item));
    }
    #[test]
    fn is_real_user_turn_false_for_auto_continue() {
        let item = ConversationItem::user(AUTO_CONTINUE_PROMPT);
        assert!(!is_real_user_turn(&item));
        let item = ConversationItem::auto_continue(AUTO_CONTINUE_PROMPT);
        assert!(!is_real_user_turn(&item));
    }
    #[test]
    fn is_real_user_turn_false_for_auto_recovery() {
        let item = ConversationItem::auto_recovery("Try the tool again");
        assert!(!is_real_user_turn(&item));
    }
    #[test]
    fn is_real_user_turn_false_for_empty_bootstrap() {
        let item = ConversationItem::user("<user_info>OS: macos</user_info>");
        assert!(!is_real_user_turn(&item));
    }
    #[test]
    fn is_real_user_turn_false_for_non_user_items() {
        assert!(!is_real_user_turn(&ConversationItem::system("sys")));
        assert!(!is_real_user_turn(&ConversationItem::assistant("hi")));
    }
    #[test]
    fn is_real_user_turn_true_for_image_only_user() {
        let item = ConversationItem::user_with_parts(vec![ContentPart::Image {
            url: "data:image/png;base64,abc".into(),
        }]);
        assert!(
            is_real_user_turn(&item),
            "image-only user prompt must be a real user turn"
        );
    }
    #[test]
    fn is_real_user_turn_true_for_image_plus_text_user() {
        let item = ConversationItem::user_with_parts(vec![
            ContentPart::Text {
                text: "<user_query>\nwhat is this?\n</user_query>".into(),
            },
            ContentPart::Image {
                url: "data:image/png;base64,abc".into(),
            },
        ]);
        assert!(is_real_user_turn(&item));
    }
    #[test]
    fn is_real_user_turn_false_for_compaction_meta() {
        let item = ConversationItem::user_meta("Called the read_file tool...");
        assert!(
            !is_real_user_turn(&item),
            "user_meta (CompactionMeta) messages must not be real user turns"
        );
    }
    #[test]
    fn extract_messages_since_last_real_user_anchors_on_image_only_user() {
        let conv = vec![
            ConversationItem::user("<user_query>\nold task\n</user_query>"),
            ConversationItem::assistant("old response"),
            ConversationItem::user_with_parts(vec![ContentPart::Image {
                url: "data:image/png;base64,screenshot".into(),
            }]),
            ConversationItem::assistant("I see the image"),
        ];
        let msgs = extract_messages_since_last_real_user(&conv);
        assert_eq!(
            msgs.len(),
            1,
            "only the assistant after the image-only user should be included"
        );
    }
    #[test]
    fn extract_last_real_user_query_skips_system_reminder_by_metadata() {
        let conv = vec![
            ConversationItem::user("<user_query>\nimplement feature X\n</user_query>"),
            ConversationItem::assistant("working on it..."),
            ConversationItem::system_reminder("⚠️ SYSTEM REMINDER — stop repeating"),
            ConversationItem::assistant("ok, changing approach"),
        ];
        assert_eq!(
            extract_last_real_user_query(&conv),
            Some("implement feature X".to_string()),
        );
    }
    #[test]
    fn extract_messages_since_last_real_user_ignores_synthetic_boundary() {
        use xai_grok_sampling_types::ToolCall;
        let conv = vec![
            ConversationItem::user("<user_query>\ndo stuff\n</user_query>"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_AAA".into(),
                name: "search_replace".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_AAA", "ok"),
            ConversationItem::system_reminder("⚠️ SYSTEM REMINDER"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_BBB".into(),
                name: "search_replace".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_BBB", "cancelled"),
        ];
        let msgs = extract_messages_since_last_real_user(&conv);
        assert_eq!(msgs.len(), 4, "both assistant/tool pairs must be included");
        let tool_ids: Vec<&str> = msgs
            .iter()
            .filter_map(|m| match m {
                ConversationItem::ToolResult(tr) => Some(tr.tool_call_id.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            tool_ids.contains(&"call_AAA"),
            "call_AAA must not be orphaned"
        );
        assert!(tool_ids.contains(&"call_BBB"));
    }
    #[test]
    fn extract_messages_since_last_real_user_stops_at_real_user() {
        let conv = vec![
            ConversationItem::user("<user_query>\nfirst\n</user_query>"),
            ConversationItem::assistant("a1"),
            ConversationItem::user("<user_query>\nsecond\n</user_query>"),
            ConversationItem::assistant("a2"),
        ];
        let msgs = extract_messages_since_last_real_user(&conv);
        assert_eq!(msgs.len(), 1);
    }
    #[test]
    fn extract_messages_since_last_real_user_fallback_no_real_user() {
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::assistant("greeting"),
        ];
        let msgs = extract_messages_since_last_real_user(&conv);
        assert_eq!(msgs.len(), 1);
    }
    #[tokio::test]
    async fn compaction_state_context_build_uses_real_user_and_real_tail() {
        use xai_grok_sampling_types::ToolCall;
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::user(
                "<user_info>OS: macos</user_info>\n\n<user_query>\nfix the bug\n</user_query>",
            ),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_X".into(),
                name: "edit".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_X", "done"),
            ConversationItem::system_reminder("⚠️ SYSTEM REMINDER"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_Y".into(),
                name: "edit".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_Y", "cancelled"),
        ];
        let ctx = CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        assert_eq!(ctx.last_user_query, Some("fix the bug".to_string()));
        assert_eq!(
            ctx.recent_messages.len(),
            4,
            "both assistant/tool pairs must survive synthetic-user boundary"
        );
        let assistant_ids: std::collections::HashSet<String> = ctx
            .recent_messages
            .iter()
            .filter_map(|m| match m {
                ConversationItem::Assistant(a) => {
                    Some(a.tool_calls.iter().map(|tc| tc.id.as_ref().to_owned()))
                }
                _ => None,
            })
            .flatten()
            .collect();
        for msg in &ctx.recent_messages {
            if let ConversationItem::ToolResult(tr) = msg {
                assert!(
                    assistant_ids.contains(&tr.tool_call_id),
                    "tool_result {} must have a matching assistant tool_call",
                    tr.tool_call_id
                );
            }
        }
    }
    #[tokio::test]
    async fn test_compaction_state_context_build() {
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::user(
                "<user_info>OS: macos</user_info>\n\n<user_query>\nfix the bug\n</user_query>",
            ),
            ConversationItem::assistant("Looking at it..."),
            ConversationItem::tool_result("tc1", "file contents"),
        ];
        let mut edited = BTreeSet::new();
        edited.insert("src/main.rs".to_string());
        let running = vec![CompactionStateContext::task_summary(
            "abc".to_string(),
            "cargo test".to_string(),
            "running",
            Some("run_terminal_command".to_string()),
        )];
        let ctx = CompactionStateContext::build(
            &conversation,
            CompactionInputs {
                running_tasks: running,
                agent_edited_paths: edited,
                ..Default::default()
            },
        )
        .await;
        assert_eq!(ctx.last_user_query, Some("fix the bug".to_string()));
        assert_eq!(ctx.recent_messages.len(), 2);
        assert_eq!(ctx.agent_edited_paths, vec!["src/main.rs".to_string()]);
        assert_eq!(ctx.running_tasks.len(), 1);
        assert_eq!(ctx.running_tasks[0].command, "cargo test");
    }
    #[tokio::test]
    async fn build_prefers_goal_objective_over_stale_pre_goal_query() {
        let conversation = vec![
            ConversationItem::user(
                "<user_query>\nplease review the PR for config-json-go\n</user_query>",
            ),
            ConversationItem::assistant("I'll start the code review."),
            ConversationItem::system_reminder(
                "A goal has been set: ssh to device-001 and test the genbw meter. Start now.",
            ),
        ];
        let ctx = CompactionStateContext::build(
            &conversation,
            CompactionInputs {
                goal_objective: Some(
                    "ssh to device-001 and test that genbw meter does NOT produce aggregate data"
                        .into(),
                ),
                ..Default::default()
            },
        )
        .await;
        assert_eq!(
            ctx.last_user_query.as_deref(),
            Some("ssh to device-001 and test that genbw meter does NOT produce aggregate data"),
            "active goal must seed last_user_query, not the stale pre-goal human prompt"
        );
        let compacted = ctx.for_compaction();
        assert_eq!(compacted.last_user_query, ctx.last_user_query);
    }
    #[tokio::test]
    async fn build_ignores_empty_goal_objective() {
        let conversation = vec![ConversationItem::user(
            "<user_query>\nplease review the PR\n</user_query>",
        )];
        let ctx = CompactionStateContext::build(
            &conversation,
            CompactionInputs {
                goal_objective: Some("   ".into()),
                ..Default::default()
            },
        )
        .await;
        assert_eq!(ctx.last_user_query.as_deref(), Some("please review the PR"));
    }
    #[tokio::test]
    async fn build_stores_running_subagents() {
        let conversation = vec![
            ConversationItem::user("<user_query>\ntask\n</user_query>"),
            ConversationItem::assistant("working"),
        ];
        let subagents = vec![RunningSubagentSummary {
            subagent_id: "sub-x".into(),
            subagent_type: "Explore".into(),
            description: "searching".into(),
            elapsed_ms: 10_000,
        }];
        let ctx = CompactionStateContext::build(
            &conversation,
            CompactionInputs {
                running_subagents: subagents,
                ..Default::default()
            },
        )
        .await;
        assert_eq!(ctx.running_subagents.len(), 1);
        assert_eq!(ctx.running_subagents[0].subagent_id, "sub-x");
        assert_eq!(ctx.running_subagents[0].subagent_type, "Explore");
        assert_eq!(ctx.running_subagents[0].description, "searching");
        assert_eq!(ctx.running_subagents[0].elapsed_ms, 10_000);
    }
    #[tokio::test]
    async fn build_stores_and_for_compaction_preserves_todos() {
        let conversation = vec![
            ConversationItem::user("<user_query>\ntask\n</user_query>"),
            ConversationItem::assistant("working"),
        ];
        let todos = vec![
            TodoSummary {
                id: "1".into(),
                content: "do the thing".into(),
                status: TodoSummaryStatus::InProgress,
            },
            TodoSummary {
                id: "2".into(),
                content: "do the other thing".into(),
                status: TodoSummaryStatus::Pending,
            },
        ];
        let ctx = CompactionStateContext::build(
            &conversation,
            CompactionInputs {
                todos,
                ..Default::default()
            },
        )
        .await;
        assert_eq!(ctx.todos.len(), 2);
        assert_eq!(ctx.todos[0].id, "1");
        assert_eq!(ctx.todos[0].status, TodoSummaryStatus::InProgress);
        let compacted = ctx.for_compaction();
        assert!(compacted.recent_messages.is_empty());
        assert_eq!(
            compacted.todos.len(),
            2,
            "todos must survive for_compaction() like other live state"
        );
        assert_eq!(compacted.todos[1].content, "do the other thing");
    }
    /// The compaction view drops the working transcript (`recent_messages`)
    /// while preserving the last real user query and all other live state.
    /// Built from a sub-agent-shaped conversation (ONE real user turn followed
    /// by assistant/tool turns) so the dropped tail is genuinely non-empty AND
    /// contains tool results — i.e. this would NOT pass if `for_compaction` were
    /// a no-op.
    #[tokio::test]
    async fn for_compaction_drops_recent_messages_preserves_query() {
        use xai_grok_sampling_types::ToolCall;
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::user(
                "<user_info>OS: macos</user_info>\n\n<user_query>\nimplement feature X\n</user_query>",
            ),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "tc1".into(),
                name: "read_file".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("tc1", "a".repeat(5000).as_str()),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "tc2".into(),
                name: "search_replace".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("tc2", "ok"),
            ConversationItem::assistant("done"),
        ];
        let mut edited = BTreeSet::new();
        edited.insert("src/x.rs".to_string());
        let running = vec![CompactionStateContext::task_summary(
            "t1".to_string(),
            "cargo test".to_string(),
            "running",
            None,
        )];
        let full = CompactionStateContext::build(
            &conversation,
            CompactionInputs {
                running_tasks: running,
                agent_edited_paths: edited,
                ..Default::default()
            },
        )
        .await;
        assert_eq!(
            full.recent_messages.len(),
            5,
            "sub-agent: everything since the one real user turn is retained pre-fix"
        );
        assert!(
            full.recent_messages
                .iter()
                .any(|m| matches!(m, ConversationItem::ToolResult(_))),
            "the retained tail must contain tool results for this test to be meaningful"
        );
        let compacted = full.for_compaction();
        assert!(
            compacted.recent_messages.is_empty(),
            "for_compaction must drop the entire working transcript"
        );
        assert_eq!(
            compacted.last_user_query,
            Some("implement feature X".to_string())
        );
        assert_eq!(compacted.agent_edited_paths, vec!["src/x.rs".to_string()]);
        assert_eq!(compacted.running_tasks.len(), 1);
        assert_eq!(compacted.running_tasks[0].command, "cargo test");
        assert_eq!(full.recent_messages.len(), 5);
    }
    #[test]
    fn degenerate_one_liner_rejected() {
        let raw = "[Called tools: read_file, grep] Explored the compaction code and ran checks.";
        assert!(is_degenerate_summary(raw));
    }
    #[test]
    fn degenerate_band_upper_bound_rejected() {
        let raw = "x".repeat(264);
        assert!(is_degenerate_summary(&raw));
    }
    #[test]
    fn healthy_summary_accepted() {
        let raw = format!(
            "<summary>\n{}\n</summary>",
            "1. Primary Request: fix the bug. ".repeat(40)
        );
        assert!(!is_degenerate_summary(&raw));
    }
    #[test]
    fn floor_boundary_at_500_chars() {
        assert!(is_degenerate_summary(&"y".repeat(499)));
        assert!(!is_degenerate_summary(&"y".repeat(500)));
    }
    #[test]
    fn analysis_wrapping_empty_summary_rejected() {
        let raw = format!(
            "<analysis>\n{}\n</analysis>\n\n<summary>\n</summary>",
            "Walking through the conversation chronologically. ".repeat(100)
        );
        assert!(is_degenerate_summary(&raw));
    }
    #[test]
    fn empty_cleaned_summary_rejected() {
        assert!(is_degenerate_summary(
            "<analysis>\nonly scratchpad, unclosed"
        ));
    }
    #[test]
    fn format_compact_summary_strips_analysis_keeps_summary() {
        let input = "<analysis>\nThinking about the problem...\n</analysis>\n\n<summary>\n1. Primary Request: Fix the bug\n</summary>";
        let result = format_compact_summary(input);
        assert!(!result.contains("Analysis:"));
        assert!(!result.contains("Thinking about the problem"));
        assert!(result.contains("Summary:\n1. Primary Request: Fix the bug"));
        assert!(!result.contains("<analysis>"));
        assert!(!result.contains("</analysis>"));
        assert!(!result.contains("<summary>"));
        assert!(!result.contains("</summary>"));
    }
    #[test]
    fn format_compact_summary_no_tags_passthrough() {
        let input = "Just plain text summary.";
        assert_eq!(format_compact_summary(input), "Just plain text summary.");
    }
    #[test]
    fn format_compact_summary_only_summary() {
        let input = "<summary>\n1. Request: Do something\n</summary>";
        let result = format_compact_summary(input);
        assert_eq!(result, "Summary:\n1. Request: Do something");
    }
    #[test]
    fn format_compact_summary_collapses_blank_lines() {
        let input = "<analysis>\nThought\n</analysis>\n\n\n\n<summary>\nResult\n</summary>";
        let result = format_compact_summary(input);
        assert!(!result.contains("\n\n\n"));
    }
    #[test]
    fn format_compact_summary_analysis_with_summary_references_stripped() {
        let input = "<analysis>\nI need to wrap my output in <summary> tags as instructed.\nLet me organize the sections.\n</analysis>\n\n<summary>\n1. Primary Request: Fix bug\n</summary>";
        let result = format_compact_summary(input);
        assert!(!result.contains("wrap my output in <summary> tags"));
        assert!(!result.contains("<analysis>"));
        assert!(result.contains("Summary:\n1. Primary Request: Fix bug"));
    }
    #[test]
    fn format_compact_summary_unclosed_analysis_strips_remainder() {
        let input = "<analysis>\nPartial reasoning about the task...";
        let result = format_compact_summary(input);
        assert_eq!(result, "");
    }
    #[test]
    fn format_compact_summary_only_analysis_stripped() {
        let input = "<analysis>\nJust reasoning, no summary.\n</analysis>";
        let result = format_compact_summary(input);
        assert_eq!(result, "");
    }
    fn assert_clean_summary(result: &str) {
        assert!(
            result.starts_with("Summary:\n1. Primary Request"),
            "lost real section 1: {result:?}"
        );
        assert!(
            result.contains("9. Optional Next Step"),
            "lost trailing section: {result:?}"
        );
        for needle in [
            "<analysis>",
            "</analysis>",
            "<summary>",
            "</summary>",
            "**Analysis",
            "SCRATCHPAD",
        ] {
            assert!(!result.contains(needle), "leaked {needle:?}: {result:?}");
        }
    }
    #[test]
    fn format_compact_summary_analysis_mentions_tags() {
        let raw = "<analysis>\nSCRATCHPAD: I'll wrap reasoning in <analysis> tags and the result in a <summary> block.\n</analysis>\n\n<summary>\n1. Primary Request and Intent\n- real content\n9. Optional Next Step\n- real next\n</summary>";
        assert_clean_summary(&format_compact_summary(raw));
    }
    #[test]
    fn format_compact_summary_analysis_nested_in_summary() {
        let raw = "<summary>\n<analysis>\nSCRATCHPAD chronological reasoning.\n</analysis>\n\n1. Primary Request and Intent\n- real content\n9. Optional Next Step\n- real next\n</summary>";
        assert_clean_summary(&format_compact_summary(raw));
    }
    #[test]
    fn format_compact_summary_markdown_header_nested_summary() {
        let raw = "<summary>\n**Analysis (internal reasoning before final output):**\nSCRATCHPAD chronological reasoning.\n</analysis>\n\n<summary>\n1. Primary Request and Intent\n- real content\n9. Optional Next Step\n- real next\n</summary>";
        assert_clean_summary(&format_compact_summary(raw));
    }
    #[test]
    fn format_compact_summary_markdown_header_single_summary() {
        let raw = "<summary>\n**Analysis:**\nSCRATCHPAD reasoning.\n</analysis>\n\n1. Primary Request and Intent\n- real content\n9. Optional Next Step\n- real next\n</summary>";
        assert_clean_summary(&format_compact_summary(raw));
    }
    #[test]
    fn format_compact_summary_keeps_sections_on_unbalanced_open_echo() {
        let raw = "<summary>\n1. Primary Request and Intent: build app\n2. Key Technical Concepts: webgl\n3. Files: index.html\n6. All user messages: 'respond with ONLY the <summary> block.'\n9. Optional Next Step: rerun\n</summary>";
        let result = format_compact_summary(raw);
        for needle in [
            "1. Primary Request",
            "2. Key Technical Concepts",
            "3. Files",
            "9. Optional Next Step",
        ] {
            assert!(result.contains(needle), "dropped {needle:?}: {result:?}");
        }
        assert!(!result.contains("<summary>"), "live <summary>: {result:?}");
        assert!(
            !result.contains("</summary>"),
            "live </summary>: {result:?}"
        );
    }
    #[test]
    fn format_compact_summary_keeps_sections_on_section6_orphan_analysis_close() {
        let raw = "<summary>\n1. Primary Request and Intent: build app\n2. Key Technical Concepts: webgl\n6. All user messages: 'wrap analysis in tags</analysis> and respond with ONLY the <summary> block.'\n9. Optional Next Step: rerun\n</summary>";
        let result = format_compact_summary(raw);
        for needle in [
            "1. Primary Request",
            "2. Key Technical Concepts",
            "9. Optional Next Step",
        ] {
            assert!(result.contains(needle), "dropped {needle:?}: {result:?}");
        }
        assert!(
            !result.contains("<analysis>"),
            "live <analysis>: {result:?}"
        );
        assert!(
            !result.contains("</analysis>"),
            "live </analysis>: {result:?}"
        );
        assert!(!result.contains("<summary>"), "live <summary>: {result:?}");
    }
    #[test]
    fn format_compact_summary_strips_scratchpad_with_internal_analysis_mention() {
        let raw = "<summary>\n\
            **Analysis:** I first wrote </analysis> by mistake, then reasoned more.\n\
            </analysis>\n\n\
            1. Primary Request: build app\n\
            9. Optional Next Step: rerun\n\
            </summary>";
        let result = format_compact_summary(raw);
        assert!(result.starts_with("Summary:\n1. Primary Request: build app"));
        assert!(result.contains("9. Optional Next Step: rerun"));
        assert!(
            !result.contains("Analysis"),
            "scratchpad leaked: {result:?}"
        );
        assert!(!result.contains("</analysis>"), "leaked close: {result:?}");
    }
    #[test]
    fn format_compact_summary_unclosed_summary_open_preserves_body() {
        let input = "<summary>\n1. Primary Request: do the thing\n9. Optional Next Step: continue";
        let result = format_compact_summary(input);
        assert!(result.contains("1. Primary Request: do the thing"));
        assert!(result.contains("9. Optional Next Step: continue"));
        assert!(
            !result.contains("<summary>"),
            "tag not neutralized: {result:?}"
        );
    }
    #[test]
    fn format_compact_summary_body_analysis_open_echo_keeps_sections() {
        let raw = "<summary>\n\
            1. Primary Request and Intent: build app\n\
            2. Key Technical Concepts: webgl\n\
            6. All user messages: 'wrap your analysis in <analysis> tags and respond with ONLY the <summary> block.'\n\
            9. Optional Next Step: rerun\n\
            </summary>";
        let result = format_compact_summary(raw);
        assert!(
            result.starts_with("Summary:\n1. Primary Request and Intent: build app"),
            "section 1 / heading lost: {result:?}"
        );
        for needle in ["2. Key Technical Concepts", "9. Optional Next Step"] {
            assert!(result.contains(needle), "dropped {needle:?}: {result:?}");
        }
        assert!(
            !result.contains("<analysis>"),
            "live <analysis>: {result:?}"
        );
        assert!(!result.contains("<summary>"), "live <summary>: {result:?}");
    }
    #[test]
    fn format_compact_summary_nested_scratchpad_with_later_close_echo_keeps_sections() {
        let raw = "<summary>\n\
            <analysis>\nSCRATCHPAD reasoning.\n</analysis>\n\n\
            1. Primary Request: build app\n\
            6. All user messages: 'wrap analysis in tags</analysis> and respond'\n\
            9. Optional Next Step: rerun\n\
            </summary>";
        let result = format_compact_summary(raw);
        assert!(
            result.starts_with("Summary:\n1. Primary Request: build app"),
            "section 1 lost: {result:?}"
        );
        assert!(
            result.contains("9. Optional Next Step: rerun"),
            "section 9 lost: {result:?}"
        );
        assert!(
            !result.contains("SCRATCHPAD"),
            "scratchpad leaked: {result:?}"
        );
        assert!(
            !result.contains("</analysis>"),
            "live </analysis>: {result:?}"
        );
    }
    #[test]
    fn format_compact_summary_body_analysis_pair_spanning_sections_keeps_them() {
        let raw = "<summary>\n\
            1. Primary Request: build app\n\
            6. All user messages: 'wrap your analysis in <analysis> tags'\n\
            7. Pending Tasks: fix the bug\n\
            8. Key files: foo.rs\n\
            9. Optional Next Step: 'end the block with </analysis> when done'\n\
            </summary>";
        let result = format_compact_summary(raw);
        for needle in [
            "1. Primary Request: build app",
            "7. Pending Tasks: fix the bug",
            "8. Key files: foo.rs",
            "9. Optional Next Step",
        ] {
            assert!(result.contains(needle), "dropped {needle:?}: {result:?}");
        }
        assert!(
            !result.contains("<analysis>"),
            "live <analysis>: {result:?}"
        );
        assert!(
            !result.contains("</analysis>"),
            "live </analysis>: {result:?}"
        );
    }
    #[test]
    fn format_compact_summary_multiple_leading_analysis_blocks_all_stripped() {
        let raw = "<analysis>A reasoning</analysis>\n\
            <analysis>B reasoning</analysis>\n\
            <summary>\n1. Primary Request: build app\n9. Optional Next Step: rerun\n</summary>";
        let result = format_compact_summary(raw);
        assert!(
            result.starts_with("Summary:\n1. Primary Request: build app"),
            "scratchpad leaked ahead of heading: {result:?}"
        );
        assert!(result.contains("9. Optional Next Step: rerun"));
        assert!(
            !result.contains("reasoning"),
            "scratchpad prose leaked: {result:?}"
        );
        assert!(
            !result.contains("<analysis>"),
            "live <analysis>: {result:?}"
        );
    }
    #[test]
    fn format_compact_summary_neutralizes_summary_request_tokens() {
        let raw = "1. Primary Request: build app\n\
            6. msgs: '<summary_request>do X</summary_request>'\n\
            9. Optional Next Step: rerun";
        let result = format_compact_summary(raw);
        assert!(
            !result.contains("<summary_request>"),
            "live <summary_request>: {result:?}"
        );
        assert!(
            !result.contains("</summary_request>"),
            "live </summary_request>: {result:?}"
        );
        assert!(result.contains("1. Primary Request: build app"));
        assert!(result.contains("9. Optional Next Step: rerun"));
    }
    #[test]
    fn format_compact_summary_body_reversed_analysis_echo_not_garbled() {
        let raw = "<summary>\n\
            1. Primary Request: build app\n\
            6. msgs: 'output </analysis> then wrap in <analysis> tags'\n\
            9. Optional Next Step: rerun\n\
            </summary>";
        let result = format_compact_summary(raw);
        assert!(result.starts_with("Summary:\n1. Primary Request: build app"));
        assert!(result.contains("9. Optional Next Step: rerun"));
        assert_eq!(
            result.matches("then wrap in").count(),
            1,
            "spanned text duplicated: {result:?}"
        );
    }
    #[test]
    fn format_compact_summary_markdown_numbered_lead_keeps_sections() {
        let raw = "<summary>\n\
            ## 1. Primary Request: build app\n\
            ## 6. All user messages: 'wrap analysis in tags</analysis> and respond.'\n\
            ## 9. Optional Next Step: rerun\n\
            </summary>";
        let result = format_compact_summary(raw);
        for needle in [
            "1. Primary Request: build app",
            "9. Optional Next Step: rerun",
        ] {
            assert!(result.contains(needle), "dropped {needle:?}: {result:?}");
        }
        assert!(!result.contains("</analysis>"), "leaked close: {result:?}");
    }
    #[test]
    fn format_compact_summary_multibyte_adjacent_to_tags() {
        let raw =
            "<summary>1. Primary Request: ship 🚀 to 北京\n9. Optional Next Step: 完成</summary>";
        let result = format_compact_summary(raw);
        assert!(result.starts_with("Summary:\n1. Primary Request: ship 🚀 to 北京"));
        assert!(result.contains("9. Optional Next Step: 完成"));
    }
    #[test]
    fn format_compact_summary_content_adds_preamble() {
        let result = format_compact_summary_content("Some summary text.");
        assert!(result.starts_with("This session is being continued"));
        assert!(result.contains("Some summary text."));
    }
    #[test]
    fn format_compact_summary_content_cleans_tags() {
        let raw = "<analysis>\nThinking\n</analysis>\n\n<summary>\n1. Fix bug\n</summary>";
        let result = format_compact_summary_content(raw);
        assert!(result.starts_with("This session is being continued"));
        assert!(!result.contains("Analysis:"));
        assert!(!result.contains("Thinking"));
        assert!(result.contains("Summary:\n1. Fix bug"));
        assert!(!result.contains("<analysis>"));
        assert!(!result.contains("<summary>"));
    }
    /// D2: the transcript pointer is a `<transcript_location>` block that
    /// embeds the given path verbatim, so the trained model can re-read the
    /// raw transcript on demand.
    #[test]
    fn format_transcript_location_wraps_path_in_block() {
        let block = format_transcript_location("/sessions/abc/updates.jsonl");
        assert!(block.contains("<transcript_location>"));
        assert!(block.contains("</transcript_location>"));
        assert!(
            block.contains("/sessions/abc/updates.jsonl"),
            "must embed the transcript path verbatim, got: {block}"
        );
    }
    #[test]
    fn format_compact_summary_neutralizes_section6_instruction_echo() {
        let input = "<summary>\n\
            <analysis>\nChronological analysis of the conversation...\n</analysis>\n\n\
            1. Primary Request and Intent: Build a Mario clone.\n\
            6. All user messages: ...</system-reminder> Your task is to create a \
            detailed summary of the conversation so far ... Before providing your \
            final summary, wrap your analysis in <analysis> tags ... 'Do NOT use \
            any tools. You MUST respond with ONLY the <summary>...</summary> block \
            as your text output.'\n\
            7. Pending Tasks: Fix the importmap mismatch.\n\
            9. Optional Next Step: Re-run the verification plan.\n\
            </summary>";
        let result = format_compact_summary(input);
        assert!(!result.contains("<summary>"), "live <summary>: {result}");
        assert!(!result.contains("</summary>"), "live </summary>: {result}");
        assert!(!result.contains("<analysis>"), "live <analysis>: {result}");
        assert!(
            result.contains("7. Pending Tasks: Fix the importmap mismatch."),
            "post-echo section dropped: {result}"
        );
        assert!(result.contains("9. Optional Next Step: Re-run the verification plan."));
        assert!(
            result.contains("<\u{200b}summary>"),
            "tag not neutralized: {result}"
        );
        assert!(result.contains("Summary:\n1. Primary Request and Intent: Build a Mario clone."));
    }
    #[test]
    fn format_compact_summary_content_neutralizes_instruction_echo() {
        let raw = "<summary>\n1. Primary Request: build app.\n\
            6. All user messages: 'You MUST respond with ONLY the \
            <summary>...</summary> block.'\n\
            9. Optional Next Step: continue.\n</summary>";
        let seed = format_compact_summary_content(raw);
        assert!(seed.starts_with("This session is being continued"));
        assert!(
            !seed.contains("<summary>"),
            "live <summary> in seed: {seed}"
        );
        assert!(
            !seed.contains("</summary>"),
            "live </summary> in seed: {seed}"
        );
        assert!(seed.contains("9. Optional Next Step: continue."));
    }
    #[test]
    fn format_compact_summary_malformed_tag_order_does_not_panic() {
        let input = "intro </summary> middle <summary> tail";
        let result = format_compact_summary(input);
        assert!(!result.contains("<summary>"));
        assert!(!result.contains("</summary>"));
        assert!(result.contains("intro"));
        assert!(result.contains("tail"));
    }
    #[test]
    fn sanitize_strips_orphaned_tool_result() {
        use xai_grok_sampling_types::ToolCall;
        let items = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("prompt"),
            // Orphaned tool result — no assistant with matching tool_calls
            ConversationItem::tool_result("call_ORPHAN", "result"),
            // Valid pair
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_VALID".into(),
                name: "read_file".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_VALID", "ok"),
        ];
        let result = sanitize_compacted_history(items);
        assert_eq!(result.stripped_tool_call_ids, vec!["call_ORPHAN"]);
        assert_eq!(result.items.len(), 4);
        for item in &result.items {
            if let ConversationItem::ToolResult(tr) = item {
                assert_eq!(tr.tool_call_id, "call_VALID");
            }
        }
    }
    #[test]
    fn sanitize_keeps_assistant_with_unanswered_tool_calls() {
        use xai_grok_sampling_types::ToolCall;
        let items = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("prompt"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_UNANSWERED".into(),
                name: "run_cmd".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
        ];
        let result = sanitize_compacted_history(items);
        assert!(result.stripped_tool_call_ids.is_empty());
        assert_eq!(result.items.len(), 3);
    }
    #[test]
    fn sanitize_strips_result_before_call() {
        use xai_grok_sampling_types::ToolCall;
        let items = vec![
            ConversationItem::system("sys"),
            ConversationItem::tool_result("call_X", "premature result"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_X".into(),
                name: "read_file".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
        ];
        let result = sanitize_compacted_history(items);
        assert_eq!(
            result.stripped_tool_call_ids,
            vec!["call_X"],
            "result-before-call must be stripped"
        );
        assert_eq!(result.items.len(), 2);
    }
    #[test]
    fn validate_detects_result_before_call() {
        use xai_grok_sampling_types::ToolCall;
        let items = vec![
            ConversationItem::tool_result("call_X", "premature"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_X".into(),
                name: "edit".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
        ];
        let invalid = validate_compacted_history(&items);
        assert_eq!(invalid, vec!["call_X"]);
    }
    #[test]
    fn validate_passes_valid_history() {
        use xai_grok_sampling_types::ToolCall;
        let items = vec![
            ConversationItem::system("sys"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_A".into(),
                name: "edit".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_A", "done"),
        ];
        assert!(validate_compacted_history(&items).is_empty());
    }
    #[test]
    fn sanitize_noop_on_valid_conversation() {
        use xai_grok_sampling_types::ToolCall;
        let items = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("prompt"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "call_A".into(),
                name: "edit".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("call_A", "done"),
            ConversationItem::assistant("All done."),
        ];
        let result = sanitize_compacted_history(items);
        assert!(result.stripped_tool_call_ids.is_empty());
        assert_eq!(result.items.len(), 5);
    }
    fn call(id: &str) -> xai_grok_sampling_types::ToolCall {
        xai_grok_sampling_types::ToolCall {
            id: id.into(),
            name: "read_file".to_string(),
            arguments: "{}".into(),
            thought_signature: None,
        }
    }
    /// The bricked-session shape: the assistant line owning a batch of tool
    /// calls was lost (torn/merged JSONL line skipped on load), so its
    /// results are orphans. Repair must strip them and change nothing else.
    #[test]
    fn repair_history_strips_orphaned_tool_results() {
        let mut items = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("prompt"),
            // ← the assistant declaring call_LOST is missing here
            ConversationItem::tool_result("call_LOST", "orphaned result"),
            ConversationItem::assistant_tool_calls(vec![call("call_OK")]),
            ConversationItem::tool_result("call_OK", "fine"),
        ];
        let report = repair_history(&mut items);
        assert!(report.changed());
        assert_eq!(report.stripped_tool_result_ids, vec!["call_LOST"]);
        assert_eq!(report.duplicates_removed, 0);
        assert_eq!(report.synthetic_results_inserted, 0);
        assert_eq!(items.len(), 4);
    }
    /// A result displaced past a user turn has a matching id *somewhere
    /// before*, so the compaction sanitizer would keep it — but providers
    /// require adjacency, so repair must strip it and synthesize a result
    /// for the now-unanswered call.
    #[test]
    fn repair_history_strips_displaced_result_and_backfills_call() {
        let mut items = vec![
            ConversationItem::system("sys"),
            ConversationItem::assistant_tool_calls(vec![call("call_D")]),
            ConversationItem::user("interjection splits the pair"),
            ConversationItem::tool_result("call_D", "arrived too late"),
        ];
        let report = repair_history(&mut items);
        assert_eq!(report.stripped_tool_result_ids, vec!["call_D"]);
        assert_eq!(report.synthetic_results_inserted, 1);
        match (&items[1], &items[2]) {
            (ConversationItem::Assistant(a), ConversationItem::ToolResult(tr)) => {
                assert_eq!(a.tool_calls[0].id.as_ref(), "call_D");
                assert_eq!(tr.tool_call_id, "call_D");
                assert!(
                    tr.content
                        .contains("halted by the harness (history_repair)"),
                    "expected synthetic wording, got: {}",
                    tr.content
                );
            }
            other => panic!("expected assistant+synthetic result, got {other:?}"),
        }
    }
    /// A result split from its owner by another assistant item is stripped
    /// and the call backfilled — keeping it would make the dangling pass
    /// insert a synthetic duplicate beside it (two results for one id).
    #[test]
    fn repair_history_strips_result_split_by_assistant_item() {
        let mut items = vec![
            ConversationItem::system("sys"),
            ConversationItem::assistant_tool_calls(vec![call("call_A")]),
            ConversationItem::assistant("interleaved text"),
            ConversationItem::tool_result("call_A", "no longer contiguous"),
        ];
        let report = repair_history(&mut items);
        assert_eq!(report.stripped_tool_result_ids, vec!["call_A"]);
        assert_eq!(report.synthetic_results_inserted, 1);
        let results: Vec<_> = items
            .iter()
            .filter_map(|i| match i {
                ConversationItem::ToolResult(tr) => Some(tr),
                _ => None,
            })
            .collect();
        assert_eq!(results.len(), 1);
        assert!(results[0].content.contains("halted by the harness"));
    }
    /// A result whose owner lives before an *earlier, separate* result run
    /// must be stripped: the intervening run flushed the assistant message.
    #[test]
    fn repair_history_strips_result_in_later_run() {
        let mut items = vec![
            ConversationItem::assistant_tool_calls(vec![call("call_A"), call("call_B")]),
            ConversationItem::tool_result("call_A", "ok"),
            ConversationItem::assistant_tool_calls(vec![call("call_C")]),
            ConversationItem::tool_result("call_C", "ok"),
            // call_B's owner was flushed two messages ago.
            ConversationItem::tool_result("call_B", "displaced"),
        ];
        let report = repair_history(&mut items);
        assert_eq!(report.stripped_tool_result_ids, vec!["call_B"]);
        assert_eq!(report.synthetic_results_inserted, 1);
    }
    #[test]
    fn repair_history_dedups_duplicate_results() {
        let mut items = vec![
            ConversationItem::assistant_tool_calls(vec![call("call_A")]),
            ConversationItem::tool_result("call_A", "stale duplicate"),
            ConversationItem::tool_result("call_A", "real result"),
        ];
        let report = repair_history(&mut items);
        assert_eq!(report.duplicates_removed, 1);
        assert!(report.stripped_tool_result_ids.is_empty());
        match &items[1] {
            ConversationItem::ToolResult(tr) => {
                assert_eq!(tr.content.as_ref(), "real result")
            }
            other => panic!("expected tool result, got {other:?}"),
        }
    }
    #[test]
    fn repair_history_is_noop_and_idempotent_on_valid_history() {
        let valid = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("prompt"),
            ConversationItem::assistant_tool_calls(vec![call("call_A")]),
            ConversationItem::tool_result("call_A", "done"),
            ConversationItem::assistant("All done."),
        ];
        let mut items = valid.clone();
        let report = repair_history(&mut items);
        assert!(!report.changed());
        assert_eq!(items.len(), valid.len());
        let mut corrupted = vec![
            ConversationItem::user("prompt"),
            ConversationItem::tool_result("call_ORPHAN", "orphan"),
        ];
        assert!(repair_history(&mut corrupted).changed());
        assert!(!repair_history(&mut corrupted).changed());
    }
    #[test]
    fn wrap_user_query_wraps_text() {
        let result = wrap_user_query("hello world");
        assert_eq!(result, "<user_query>\nhello world\n</user_query>");
    }
    #[test]
    fn wrap_user_query_preserves_multiline() {
        let result = wrap_user_query("line 1\nline 2");
        assert_eq!(result, "<user_query>\nline 1\nline 2\n</user_query>");
    }
    #[tokio::test]
    async fn build_compacted_history_full_scenario() {
        let conversation = vec![
            ConversationItem::system("You are a helpful assistant."),
            ConversationItem::user(
                "<user_info>OS: macos</user_info>\n\n<user_query>\nfix the login bug\n</user_query>",
            ),
            ConversationItem::assistant("Let me look."),
            ConversationItem::tool_result("tc1", "file contents here"),
            ConversationItem::assistant("Found the bug, fixing."),
        ];
        let mut edited = BTreeSet::new();
        edited.insert("src/auth.rs".to_string());
        let running_tasks = vec![BackgroundTaskSummary {
            task_id: "task1".into(),
            command: "cargo test".into(),
            status: "running".into(),
            tool_name: Some("run_terminal_command".into()),
        }];
        let state_context = CompactionStateContext::build(
            &conversation,
            CompactionInputs {
                running_tasks,
                agent_edited_paths: edited,
                ..Default::default()
            },
        )
        .await;
        let system_reminder =
            "<system-reminder>\n## Files Edited This Session\n- src/auth.rs\n</system-reminder>"
                .to_string();
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("You are a helpful assistant."),
            user_message_prefix: "<user_info>OS: macos</user_info>".to_string(),
            agents_md_reminder: None,
            state_context: &state_context,
            compaction_summary: "Summary: fixed login bug.".to_string(),
            system_reminder: Some(system_reminder.clone()),
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert_eq!(compacted.len(), 8);
        assert_eq!(compacted[0].text_content(), "You are a helpful assistant.");
        let prefix = compacted[1].text_content();
        assert_eq!(prefix, "<user_info>OS: macos</user_info>");
        assert!(!prefix.contains("<user_query>"));
        let query = compacted[2].text_content();
        assert_eq!(query, "<user_query>\nfix the login bug\n</user_query>");
        assert_eq!(compacted[3].text_content(), "Let me look.");
        assert_eq!(compacted[4].text_content(), "Tool call omitted...");
        assert_eq!(compacted[5].text_content(), "Found the bug, fixing.");
        let summary = compacted[6].text_content();
        assert!(
            !summary.contains("<user_query>"),
            "summary should NOT be wrapped in <user_query> tags"
        );
        assert!(
            summary.starts_with("This session is being continued"),
            "summary should start with the preamble"
        );
        assert!(summary.contains("Summary: fixed login bug."));
        assert!(
            !summary.contains("<system-reminder>"),
            "system-reminder should NOT be in the summary message"
        );
        let reminder = compacted[7].text_content();
        assert!(reminder.contains("<system-reminder>"));
        assert!(reminder.contains("Files Edited This Session"));
        if let ConversationItem::User(u) = &compacted[1] {
            assert_eq!(
                u.synthetic_reason,
                Some(SyntheticReason::CompactionMeta),
                "user_message_prefix should be tagged CompactionMeta"
            );
        }
        if let ConversationItem::User(u) = &compacted[6] {
            assert_eq!(
                u.synthetic_reason,
                Some(SyntheticReason::CompactionMeta),
                "compaction summary should be tagged CompactionMeta"
            );
        }
        if let ConversationItem::User(u) = &compacted[7] {
            assert_eq!(
                u.synthetic_reason,
                Some(SyntheticReason::SystemReminder),
                "system-reminder should be tagged SystemReminder"
            );
        }
    }
    #[tokio::test]
    async fn build_compacted_history_minimal_no_reminder() {
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("<user_query>\nhello\n</user_query>"),
            ConversationItem::assistant("Hi!"),
        ];
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "<user_info>OS: linux</user_info>".to_string(),
            agents_md_reminder: None,
            state_context: &state_context,
            compaction_summary: "Summary: user said hello.".to_string(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert_eq!(compacted.len(), 5);
        let summary = compacted[4].text_content();
        assert!(
            summary.starts_with("This session is being continued"),
            "summary should start with preamble (no <user_query> wrapping)"
        );
        assert!(
            summary.contains("Summary: user said hello."),
            "summary should contain the original summary text"
        );
        assert!(
            !summary.contains("<user_query>"),
            "summary should NOT contain <user_query> tags"
        );
        assert!(!summary.contains("<system-reminder>"));
    }
    #[tokio::test]
    async fn build_compacted_history_no_user_query() {
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::assistant("proactive greeting"),
        ];
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        assert!(state_context.last_user_query.is_none());
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "prefix".to_string(),
            agents_md_reminder: None,
            state_context: &state_context,
            compaction_summary: "Summary".to_string(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert_eq!(compacted.len(), 4);
        assert_eq!(compacted[2].text_content(), "proactive greeting");
    }
    #[tokio::test]
    async fn build_compacted_history_transcript_hint() {
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("<user_query>\nfix the bug\n</user_query>"),
            ConversationItem::assistant("Fixed it."),
        ];
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        let input = |path: Option<String>| CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "prefix".to_string(),
            agents_md_reminder: None,
            state_context: &state_context,
            compaction_summary: "Summary of work.".to_string(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: crate::CompactionMode::Transcript.transcript_hint(path.as_deref()),
            summary_count: 1,
        };
        let summary = build_compacted_history(input(Some(
            "/home/user/.opengrok/sessions/abc/updates.jsonl".to_string(),
        )))
        .last()
        .unwrap()
        .text_content();
        assert!(summary.contains("/home/user/.opengrok/sessions/abc/updates.jsonl"));
        let summary = build_compacted_history(input(None))
            .last()
            .unwrap()
            .text_content();
        assert!(!summary.contains("transcript"));
    }
    /// Full multi-turn conversation with parallel tool calls, then compaction.
    ///
    /// Simulates the exact conversation shape produced by xai-grok-shell:
    ///
    /// Turn 1: user_query → assistant(2 tool calls) → 2 tool results
    /// Turn 2: user_query → assistant(2 tool calls) → 2 tool results
    /// → compaction fires
    ///
    /// Verifies the exact structure and content of the compacted output,
    /// including how `<user_query>` tags appear and how tool calls/results
    /// are preserved or omitted.
    #[tokio::test]
    async fn build_compacted_history_multi_turn_with_parallel_tool_calls() {
        use xai_grok_sampling_types::{AssistantItem, ToolCall};
        let conversation = vec![
            // [0] System prompt
            ConversationItem::system("You are a helpful coding assistant."),
            // [1] User info prefix (no <user_query> tags — this is the initial message)
            ConversationItem::user(
                "<user_info>\nOS Version: macos\nShell: /bin/bash\nWorkspace Path: /Users/dev/project\n</user_info>\n\n<project_layout>\n/Users/dev/project/\n  src/\n    main.rs\n    lib.rs\n</project_layout>",
            ),
            // ── Turn 1 ──────────────────────────────────────────────────
            // [2] User query (wrapped in <user_query> tags by parse_prompt)
            ConversationItem::user(
                "<user_query>\nRead main.rs and lib.rs and tell me what they do\n</user_query>",
            ),
            // [3] Assistant with 2 parallel tool calls
            ConversationItem::Assistant(AssistantItem {
                content: "I'll read both files for you.".into(),
                tool_calls: vec![
                    ToolCall {
                        id: "call_1".into(),
                        name: "read_file".to_string(),
                        arguments: r#"{"target_file":"src/main.rs"}"#.into(),
                        thought_signature: None,
                    },
                    ToolCall {
                        id: "call_2".into(),
                        name: "read_file".to_string(),
                        arguments: r#"{"target_file":"src/lib.rs"}"#.into(),
                        thought_signature: None,
                    },
                ],
                model_id: Some("grok-3".to_string()),
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            // [4] Tool result for call_1
            ConversationItem::tool_result(
                "call_1",
                "fn main() {\n    println!(\"hello world\");\n}",
            ),
            // [5] Tool result for call_2
            ConversationItem::tool_result(
                "call_2",
                "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}",
            ),
            // [6] Assistant summary after reading both files
            ConversationItem::assistant(
                "main.rs prints hello world. lib.rs has an `add` function.",
            ),
            // ── Turn 2 ──────────────────────────────────────────────────
            // [7] User query (second turn)
            ConversationItem::user(
                "<user_query>\nNow fix the typo in main.rs and run the tests\n</user_query>",
            ),
            // [8] Assistant with 2 parallel tool calls
            ConversationItem::Assistant(AssistantItem {
                content: "I'll fix the typo and run tests.".into(),
                tool_calls: vec![
                    ToolCall {
                        id: "call_3".into(),
                        name: "edit_file".to_string(),
                        arguments: r#"{"target_file":"src/main.rs","new_string":"Hello, world!"}"#
                            .into(),
                        thought_signature: None,
                    },
                    ToolCall {
                        id: "call_4".into(),
                        name: "run_terminal_cmd".to_string(),
                        arguments: r#"{"command":"cargo test"}"#.into(),
                        thought_signature: None,
                    },
                ],
                model_id: Some("grok-3".to_string()),
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            // [9] Tool result for call_3
            ConversationItem::tool_result("call_3", "File edited successfully."),
            // [10] Tool result for call_4
            ConversationItem::tool_result(
                "call_4",
                "running 1 test\ntest tests::test_add ... ok\n\ntest result: ok. 1 passed",
            ),
            // [11] Assistant final response
            ConversationItem::assistant("Fixed the typo and all tests pass!"),
        ];
        let mut edited = BTreeSet::new();
        edited.insert("src/main.rs".to_string());
        let state_context = CompactionStateContext::build(
            &conversation,
            CompactionInputs {
                agent_edited_paths: edited,
                ..Default::default()
            },
        )
        .await;
        assert_eq!(
            state_context.last_user_query,
            Some("Now fix the typo in main.rs and run the tests".to_string()),
            "should extract the last user query (turn 2)"
        );
        assert_eq!(
            state_context.recent_messages.len(),
            4,
            "should have 4 recent messages (assistant + 2 tool results + assistant)"
        );
        let system_reminder =
            "<system-reminder>\n## Files Edited\n- src/main.rs\n</system-reminder>".to_string();
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system(
                "You are a helpful coding assistant.",
            ),
            user_message_prefix: "<user_info>\nOS Version: macos\nShell: /bin/bash\nWorkspace Path: /Users/dev/project\n</user_info>"
                .to_string(),
            agents_md_reminder: None,
            state_context: &state_context,
            compaction_summary: "The user asked to read main.rs and lib.rs. main.rs prints hello world, lib.rs has an add function. The user then asked to fix a typo in main.rs and run tests. The typo was fixed and tests passed."
                .to_string(),
            system_reminder: Some(system_reminder),
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert_eq!(compacted.len(), 9, "compacted history should have 9 items");
        assert!(
            matches!(&compacted[0], ConversationItem::System(s) if s.content.as_ref() == "You are a helpful coding assistant.")
        );
        let prefix = compacted[1].text_content();
        assert!(
            prefix.contains("<user_info>"),
            "item[1] should be the user_info prefix"
        );
        assert!(
            !prefix.contains("<user_query>"),
            "item[1] prefix should NOT have <user_query> tags"
        );
        let last_query = compacted[2].text_content();
        assert_eq!(
            last_query,
            "<user_query>\nNow fix the typo in main.rs and run the tests\n</user_query>",
            "item[2] should be the last user query wrapped in <user_query> tags"
        );
        match &compacted[3] {
            ConversationItem::Assistant(a) => {
                assert_eq!(a.content.as_ref(), "I'll fix the typo and run tests.");
                assert_eq!(a.tool_calls.len(), 2, "should preserve both tool calls");
                assert_eq!(a.tool_calls[0].name, "edit_file");
                assert_eq!(a.tool_calls[1].name, "run_terminal_cmd");
            }
            other => panic!("item[3] should be Assistant, got {:?}", other),
        }
        match &compacted[4] {
            ConversationItem::ToolResult(tr) => {
                assert_eq!(tr.tool_call_id, "call_3");
                assert_eq!(
                    tr.content.as_ref(),
                    "Tool call omitted...",
                    "tool result content should be replaced with placeholder"
                );
            }
            other => panic!("item[4] should be ToolResult, got {:?}", other),
        }
        match &compacted[5] {
            ConversationItem::ToolResult(tr) => {
                assert_eq!(tr.tool_call_id, "call_4");
                assert_eq!(tr.content.as_ref(), "Tool call omitted...");
            }
            other => panic!("item[5] should be ToolResult, got {:?}", other),
        }
        assert_eq!(
            compacted[6].text_content(),
            "Fixed the typo and all tests pass!"
        );
        let summary = compacted[7].text_content();
        assert!(
            !summary.contains("<user_query>"),
            "summary should NOT be wrapped in <user_query> tags"
        );
        assert!(
            summary.contains("The user asked to read main.rs"),
            "summary should contain the compaction text"
        );
        assert!(
            !summary.contains("<system-reminder>"),
            "system-reminder should NOT be in the summary message"
        );
        assert!(
            summary.starts_with("This session is being continued from a previous conversation"),
            "summary should start with the continuation preamble"
        );
        let expected_summary = "\
This session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.

The user asked to read main.rs and lib.rs. main.rs prints hello world, lib.rs has an add function. The user then asked to fix a typo in main.rs and run tests. The typo was fixed and tests passed.";
        assert_eq!(
            summary, expected_summary,
            "summary item should match expected format with preamble"
        );
        let reminder = compacted[8].text_content();
        assert!(
            reminder.contains("<system-reminder>"),
            "reminder message should contain <system-reminder>"
        );
        assert!(
            reminder.contains("## Files Edited"),
            "system-reminder should contain files edited"
        );
        assert!(
            reminder.contains("src/main.rs"),
            "system-reminder should list edited files"
        );
    }
    /// Generation zero ignores relocation-only fields and preserves legacy output.
    #[test]
    fn generation_zero_compaction_keeps_legacy_project_instructions() {
        let state_context = CompactionStateContext {
            agent_message_anchor: None,
            cwd_generation: 0,
            destination_project_instructions: Some("destination rules".into()),
            recent_messages: vec![],
            last_user_query: None,
            images: CompactionImageContext::default(),
            agent_edited_paths: vec![],
            running_tasks: vec![],
            running_subagents: vec![],
            connected_mcp_servers: vec![],
            todos: vec![],
        };
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "prefix".into(),
            agents_md_reminder: Some("startup rules".into()),
            state_context: &state_context,
            compaction_summary: "summary".into(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert_eq!(compacted[2].text_content(), "startup rules");
    }
    #[test]
    fn relocated_compaction_uses_destination_project_instructions() {
        let state_context = CompactionStateContext {
            agent_message_anchor: None,
            cwd_generation: 1,
            destination_project_instructions: Some("destination rules".into()),
            recent_messages: vec![],
            last_user_query: None,
            images: CompactionImageContext::default(),
            agent_edited_paths: vec![],
            running_tasks: vec![],
            running_subagents: vec![],
            connected_mcp_servers: vec![],
            todos: vec![],
        };
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "prefix".into(),
            agents_md_reminder: Some("startup rules".into()),
            state_context: &state_context,
            compaction_summary: "summary".into(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert_eq!(compacted[2].text_content(), "destination rules");
    }
    #[test]
    fn relocated_compaction_does_not_restore_source_instructions_when_destination_has_none() {
        let state_context = CompactionStateContext {
            agent_message_anchor: None,
            cwd_generation: 1,
            destination_project_instructions: None,
            recent_messages: vec![],
            last_user_query: None,
            images: CompactionImageContext::default(),
            agent_edited_paths: vec![],
            running_tasks: vec![],
            running_subagents: vec![],
            connected_mcp_servers: vec![],
            todos: vec![],
        };
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "prefix".into(),
            agents_md_reminder: Some("source rules".into()),
            state_context: &state_context,
            compaction_summary: "summary".into(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        assert!(!compacted.iter().any(|item| {
            matches!(item, ConversationItem::User(user) if user.synthetic_reason == Some(SyntheticReason::ProjectInstructions))
        }));
    }
    /// The AGENTS.md slot must use the structural project-instructions tag.
    #[test]
    fn build_compacted_history_tags_agents_md_with_project_instructions() {
        let state_context = CompactionStateContext {
            agent_message_anchor: None,
            cwd_generation: 0,
            destination_project_instructions: None,
            recent_messages: vec![],
            last_user_query: None,
            images: CompactionImageContext::default(),
            agent_edited_paths: vec![],
            running_tasks: vec![],
            running_subagents: vec![],
            connected_mcp_servers: vec![],
            todos: vec![],
        };
        let reminder = "some AGENTS.md body".to_string();
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "<user_info>OS: macos</user_info>".to_string(),
            agents_md_reminder: Some(reminder.clone()),
            state_context: &state_context,
            compaction_summary: "Summary body.".to_string(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        let ConversationItem::User(u) = &compacted[2] else {
            panic!("compacted[2] should be the AGENTS.md User slot");
        };
        assert_eq!(
            u.synthetic_reason,
            Some(SyntheticReason::ProjectInstructions),
            "AGENTS.md slot must be tagged ProjectInstructions so the \
             spawn-time idempotence guard skips re-insertion on resume \
             from the compacted jsonl"
        );
        assert_eq!(
            compacted[2].text_content(),
            reminder,
            "AGENTS.md slot must carry the reminder text verbatim"
        );
    }
    /// When `agents_md_reminder` is `None`, no `ProjectInstructions`-tagged
    /// item is emitted in the compacted history.
    #[test]
    fn build_compacted_history_omits_agents_md_when_none() {
        let state_context = CompactionStateContext {
            agent_message_anchor: None,
            cwd_generation: 0,
            destination_project_instructions: None,
            recent_messages: vec![],
            last_user_query: None,
            images: CompactionImageContext::default(),
            agent_edited_paths: vec![],
            running_tasks: vec![],
            running_subagents: vec![],
            connected_mcp_servers: vec![],
            todos: vec![],
        };
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "<user_info>OS: macos</user_info>".to_string(),
            agents_md_reminder: None,
            state_context: &state_context,
            compaction_summary: "Summary body.".to_string(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        });
        let has_project_instructions = compacted.iter().any(|item| {
            matches!(
                item,
                ConversationItem::User(u)
                    if u.synthetic_reason == Some(SyntheticReason::ProjectInstructions)
            )
        });
        assert!(
            !has_project_instructions,
            "no ProjectInstructions-tagged item should appear when \
             agents_md_reminder is None"
        );
    }
    const IMAGE_FILES_BLOCK: &str =
        "<image_files>\n1. /sessions/s1/assets/image-1.png\n</image_files>";
    /// A prompt as the shell stores it: `<image_files>` block, wrapped query, then the image parts.
    fn image_prompt(query: &str, urls: &[&str]) -> ConversationItem {
        let mut parts = vec![ContentPart::Text {
            text: format!("{IMAGE_FILES_BLOCK}\n\n<user_query>\n{query}\n</user_query>").into(),
        }];
        parts.extend(
            urls.iter()
                .map(|url| ContentPart::Image { url: (*url).into() }),
        );
        ConversationItem::user_with_parts(parts)
    }
    fn image_urls(parts: &[ContentPart]) -> Vec<&str> {
        parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::Image { url } => Some(url.as_ref()),
                ContentPart::File { url, .. } => Some(url.as_ref()),
                ContentPart::Text { .. } => None,
            })
            .collect()
    }
    fn image_history_input(state_context: &CompactionStateContext) -> CompactedHistoryInput<'_> {
        CompactedHistoryInput {
            system_message: ConversationItem::system("sys"),
            user_message_prefix: "<user_info>OS: linux</user_info>".to_string(),
            agents_md_reminder: None,
            state_context,
            compaction_summary: "summary".to_string(),
            system_reminder: None,
            summary_before_recent: false,
            transcript_hint: None,
            summary_count: 1,
        }
    }
    #[tokio::test]
    async fn compacted_last_query_item_has_files_block_then_query_then_images() {
        let conversation = vec![
            ConversationItem::system("sys"),
            image_prompt(
                "what is this?",
                &[
                    "data:image/png;base64,first",
                    "data:image/png;base64,second",
                ],
            ),
            ConversationItem::assistant("A screenshot."),
        ];
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        let compacted = build_compacted_history(image_history_input(&state_context));
        assert_eq!(compacted.len(), 5);
        let expected = ConversationItem::user_with_parts(vec![
            ContentPart::Text {
                text: format!("{IMAGE_FILES_BLOCK}\n\n<user_query>\nwhat is this?\n</user_query>")
                    .into(),
            },
            ContentPart::Image {
                url: "data:image/png;base64,first".into(),
            },
            ContentPart::Image {
                url: "data:image/png;base64,second".into(),
            },
        ]);
        assert_eq!(
            serde_json::to_value(&expected).unwrap(),
            serde_json::to_value(&compacted[2]).unwrap()
        );
    }
    #[tokio::test]
    async fn compacted_last_query_prepends_block_when_prose_mentions_tag() {
        let conversation = vec![
            ConversationItem::system("sys"),
            image_prompt(
                "why is <image_files> empty?",
                &["data:image/png;base64,first"],
            ),
        ];
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        let compacted = build_compacted_history(image_history_input(&state_context));
        assert_eq!(
            compacted[2].text_content(),
            format!(
                "{IMAGE_FILES_BLOCK}\n\n<user_query>\nwhy is <image_files> empty?\n</user_query>"
            )
        );
    }
    #[tokio::test]
    async fn compacted_last_query_does_not_duplicate_files_block_without_wrapper() {
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::user_with_parts(vec![
                ContentPart::Text {
                    text: format!("{IMAGE_FILES_BLOCK}\n\nplain question").into(),
                },
                ContentPart::Image {
                    url: "data:image/png;base64,first".into(),
                },
            ]),
        ];
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        assert_eq!(
            state_context.images.last_turn_image_files.as_deref(),
            Some(IMAGE_FILES_BLOCK)
        );
        let compacted = build_compacted_history(image_history_input(&state_context));
        assert_eq!(
            compacted[2].text_content(),
            wrap_user_query(format!("{IMAGE_FILES_BLOCK}\n\nplain question"))
        );
    }
    /// Without images or an `<image_files>` block the compacted history is byte-identical to the
    /// plain `ConversationItem::user(wrap_user_query(q))` shape.
    #[tokio::test]
    async fn compacted_last_query_without_images_is_unchanged() {
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("<user_query>\nhello\n</user_query>"),
            ConversationItem::assistant("Hi!"),
        ];
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        let compacted = build_compacted_history(image_history_input(&state_context));
        let expected = vec![
            ConversationItem::system("sys"),
            ConversationItem::user_meta("<user_info>OS: linux</user_info>"),
            ConversationItem::user(wrap_user_query("hello")),
            ConversationItem::assistant("Hi!"),
            ConversationItem::user_meta(format_compact_summary_content("summary")),
        ];
        assert_eq!(
            serde_json::to_value(&expected).unwrap(),
            serde_json::to_value(&compacted).unwrap()
        );
    }
    #[tokio::test]
    async fn synthetic_image_carrier_is_not_picked_as_last_turn() {
        let mut carrier = ConversationItem::user_meta("Called the read_file tool");
        carrier.add_image("data:image/png;base64,synthetic");
        let mut interjection = ConversationItem::interjection("also look at this");
        interjection.add_image("data:image/png;base64,interjected");
        let conversation = vec![
            ConversationItem::system("sys"),
            image_prompt("what is this?", &["data:image/png;base64,human"]),
            ConversationItem::assistant("looking"),
            carrier,
            interjection,
        ];
        let ctx = CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        assert_eq!(ctx.last_user_query.as_deref(), Some("what is this?"));
        assert_eq!(
            image_urls(&ctx.images.last_turn_image_parts),
            vec!["data:image/png;base64,human"]
        );
    }
    /// The carried item is again the last real user turn on the next compaction: it anchors
    /// `recent_messages` and its images and block are carried unchanged.
    #[tokio::test]
    async fn second_compaction_carries_images_again() {
        let conversation = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("<user_query>\nold task\n</user_query>"),
            ConversationItem::assistant("done"),
            image_prompt("what is this?", &["data:image/png;base64,carried"]),
        ];
        let first_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default())
                .await
                .for_compaction();
        let first = build_compacted_history(image_history_input(&first_context));
        let mut resumed = first.clone();
        resumed.push(ConversationItem::auto_continue(AUTO_CONTINUE_PROMPT));
        resumed.push(ConversationItem::assistant("It is a screenshot."));
        let second_context =
            CompactionStateContext::build(&resumed, CompactionInputs::default()).await;
        assert_eq!(
            second_context.images.last_turn_image_files.as_deref(),
            Some(IMAGE_FILES_BLOCK)
        );
        assert_eq!(
            image_urls(&second_context.images.last_turn_image_parts),
            vec!["data:image/png;base64,carried"]
        );
        assert_eq!(
            second_context
                .recent_messages
                .iter()
                .map(ConversationItem::text_content)
                .collect::<Vec<_>>(),
            vec!["It is a screenshot."],
            "the carried image item must anchor recent_messages"
        );
        let second = build_compacted_history(image_history_input(&second_context.for_compaction()));
        assert_eq!(
            serde_json::to_value(&first[2]).unwrap(),
            serde_json::to_value(&second[2]).unwrap()
        );
    }
    #[tokio::test]
    async fn goal_objective_query_carries_no_images() {
        let conversation = vec![
            ConversationItem::system("sys"),
            image_prompt("what is this?", &["data:image/png;base64,human"]),
            ConversationItem::assistant("looking"),
        ];
        let state_context = CompactionStateContext::build(
            &conversation,
            CompactionInputs {
                goal_objective: Some("ship the release".into()),
                ..Default::default()
            },
        )
        .await;
        let compacted = build_compacted_history(image_history_input(&state_context));
        assert_eq!(
            serde_json::to_value(ConversationItem::user(wrap_user_query("ship the release")))
                .unwrap(),
            serde_json::to_value(&compacted[2]).unwrap()
        );
    }
    const ATTACHED_PATHS_NOTE_LEAD: &str = "Images the user attached earlier in this session (before the summary above) are saved at the absolute paths below. They live under the session directory, not the workspace. If one matters for the current task, open it with read_file; do not ask the user to re-send it.";
    fn attached_paths_note(paths: &[&str]) -> ConversationItem {
        let mut note = format!("<image_files>\n{ATTACHED_PATHS_NOTE_LEAD}\n");
        for (i, path) in paths.iter().enumerate() {
            note.push_str(&format!("{}. {path}\n", i + 1));
        }
        note.push_str("</image_files>");
        ConversationItem::user_meta(note)
    }
    fn compaction_meta_texts(items: &[ConversationItem]) -> Vec<String> {
        items
            .iter()
            .filter(|item| {
                matches!(
                    item,
                    ConversationItem::User(user)
                        if user.synthetic_reason == Some(SyntheticReason::CompactionMeta)
                )
            })
            .map(ConversationItem::text_content)
            .collect()
    }
    #[tokio::test]
    async fn compacted_history_emits_paths_note_after_summary() {
        let conversation = vec![
            ConversationItem::system("sys"),
            image_prompt("what is this?", &["data:image/png;base64,first"]),
            ConversationItem::assistant("A screenshot."),
            ConversationItem::user("<user_query>\nnow refactor\n</user_query>"),
            ConversationItem::assistant("refactoring"),
        ];
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        let compacted = build_compacted_history(CompactedHistoryInput {
            system_reminder: Some("<system-reminder>state</system-reminder>".to_string()),
            ..image_history_input(&state_context)
        });
        let expected = vec![
            ConversationItem::system("sys"),
            ConversationItem::user_meta("<user_info>OS: linux</user_info>"),
            ConversationItem::user(wrap_user_query("now refactor")),
            ConversationItem::assistant("refactoring"),
            ConversationItem::user_meta(format_compact_summary_content("summary")),
            attached_paths_note(&["/sessions/s1/assets/image-1.png"]),
            ConversationItem::system_reminder("<system-reminder>state</system-reminder>"),
        ];
        assert_eq!(
            serde_json::to_value(&expected).unwrap(),
            serde_json::to_value(&compacted).unwrap()
        );
    }
    /// The last turn's own paths ride with the re-added query, so with no earlier attachment there is no note.
    #[tokio::test]
    async fn compacted_history_omits_paths_note_when_empty() {
        let conversation = vec![
            ConversationItem::system("sys"),
            image_prompt("what is this?", &["data:image/png;base64,first"]),
            ConversationItem::assistant("A screenshot."),
        ];
        let state_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default()).await;
        let compacted = build_compacted_history(image_history_input(&state_context));
        let expected = vec![
            ConversationItem::system("sys"),
            ConversationItem::user_meta("<user_info>OS: linux</user_info>"),
            ConversationItem::user_with_parts(vec![
                ContentPart::Text {
                    text: format!(
                        "{IMAGE_FILES_BLOCK}\n\n<user_query>\nwhat is this?\n</user_query>"
                    )
                    .into(),
                },
                ContentPart::Image {
                    url: "data:image/png;base64,first".into(),
                },
            ]),
            ConversationItem::assistant("A screenshot."),
            ConversationItem::user_meta(format_compact_summary_content("summary")),
        ];
        assert_eq!(
            serde_json::to_value(&expected).unwrap(),
            serde_json::to_value(&compacted).unwrap()
        );
    }
    /// The note is an `<image_files>` block, so the next compaction harvests it again; a newer prompt's
    /// paths join it, after the older ones, once that prompt is no longer the last turn, even when the
    /// summary echoes that prompt's block.
    #[tokio::test]
    async fn paths_note_chains_across_compactions() {
        let second_block = "<image_files>\n1. /sessions/s1/assets/image-2.png\n</image_files>";
        let conversation = vec![
            ConversationItem::system("sys"),
            image_prompt("what is this?", &["data:image/png;base64,first"]),
            ConversationItem::assistant("A screenshot."),
            ConversationItem::user("<user_query>\nnow refactor\n</user_query>"),
            ConversationItem::assistant("refactoring"),
        ];
        let first_context =
            CompactionStateContext::build(&conversation, CompactionInputs::default())
                .await
                .for_compaction();
        let first = build_compacted_history(image_history_input(&first_context));
        assert_eq!(
            compaction_meta_texts(&first),
            vec![
                "<user_info>OS: linux</user_info>".to_owned(),
                format_compact_summary_content("summary"),
                attached_paths_note(&["/sessions/s1/assets/image-1.png"]).text_content(),
            ]
        );
        let mut resumed = first.clone();
        resumed.push(ConversationItem::user_with_parts(vec![
            ContentPart::Text {
                text: format!("{second_block}\n\n<user_query>\nand this?\n</user_query>").into(),
            },
            ContentPart::Image {
                url: "data:image/png;base64,second".into(),
            },
        ]));
        resumed.push(ConversationItem::assistant("Another screenshot."));
        let second_context = CompactionStateContext::build(&resumed, CompactionInputs::default())
            .await
            .for_compaction();
        assert_eq!(
            second_context.images.attached_paths,
            vec!["/sessions/s1/assets/image-1.png"]
        );
        let second = build_compacted_history(CompactedHistoryInput {
            compaction_summary: format!("The user attached {second_block}"),
            ..image_history_input(&second_context)
        });
        assert!(second[2].text_content().starts_with(second_block));
        let mut resumed = second.clone();
        resumed.push(ConversationItem::user(
            "<user_query>\nship it\n</user_query>",
        ));
        resumed.push(ConversationItem::assistant("shipping"));
        let third_context = CompactionStateContext::build(&resumed, CompactionInputs::default())
            .await
            .for_compaction();
        let third = build_compacted_history(image_history_input(&third_context));
        assert_eq!(
            compaction_meta_texts(&third),
            vec![
                "<user_info>OS: linux</user_info>".to_owned(),
                format_compact_summary_content("summary"),
                attached_paths_note(&[
                    "/sessions/s1/assets/image-1.png",
                    "/sessions/s1/assets/image-2.png",
                ])
                .text_content(),
            ]
        );
    }
    #[test]
    fn conversation_item_drops_tool_results() {
        let result = strip_tool_messages_for_conversation_item(vec![
            ConversationItem::system("system"),
            ConversationItem::user("hello"),
            ConversationItem::assistant("response"),
            ConversationItem::tool_result("call_1", "result"),
        ]);
        assert_eq!(result.len(), 3);
        assert!(
            !result
                .iter()
                .any(|m| matches!(m, ConversationItem::ToolResult(_)))
        );
    }

    #[test]
    fn summarization_prep_drops_backend_tool_calls() {
        let result = prepare_conversation_for_summarization(vec![
            ConversationItem::user("hello"),
            raw_compaction_item("provider-native"),
            ConversationItem::assistant("done"),
        ]);

        assert_eq!(result.len(), 2);
        assert!(
            !result
                .iter()
                .any(|item| matches!(item, ConversationItem::BackendToolCall(_))),
            "provider-native items must not reach an auxiliary summarizer"
        );
    }
    /// Load-bearing: documents the intentional contract that
    /// `strip_tool_messages_for_conversation_item` does NOT touch sibling
    /// `Reasoning` items. `prepare_conversation_for_summarization` composes
    /// against this guarantee by chaining `strip_reasoning_blocks` after.
    #[test]
    fn conversation_item_preserves_reasoning_siblings() {
        use xai_grok_sampling_types::{AssistantItem, rs};
        let result = strip_tool_messages_for_conversation_item(vec![
            ConversationItem::system("system"),
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r_123".to_string(),
                summary: vec![],
                content: None,
                encrypted_content: Some("encrypted_sig".to_string()),
                status: None,
            }),
            ConversationItem::Assistant(AssistantItem {
                content: "response".into(),
                tool_calls: vec![],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
        ]);
        assert_eq!(result.len(), 3);
        assert!(matches!(result[1], ConversationItem::Reasoning(_)));
    }
    #[test]
    fn strip_reasoning_blocks_drops_reasoning_siblings() {
        use xai_grok_sampling_types::{AssistantItem, rs};
        let result = strip_reasoning_blocks(vec![
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r_123".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: "thinking".to_string(),
                })],
                content: None,
                encrypted_content: Some("encrypted_sig".to_string()),
                status: None,
            }),
            ConversationItem::Assistant(AssistantItem {
                content: "response".into(),
                tool_calls: vec![],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
        ]);
        assert_eq!(result.len(), 1, "reasoning sibling must be dropped");
        assert!(matches!(result[0], ConversationItem::Assistant(_)));
    }
    #[test]
    fn strip_reasoning_blocks_passes_other_items_through() {
        let result = strip_reasoning_blocks(vec![
            ConversationItem::system("system"),
            ConversationItem::user("hello"),
            ConversationItem::tool_result("call_1", "result"),
        ]);
        assert_eq!(result.len(), 3);
        assert!(matches!(result[0], ConversationItem::System(_)));
        assert!(matches!(result[1], ConversationItem::User(_)));
        assert!(matches!(result[2], ConversationItem::ToolResult(_)));
    }
    /// Reproduces the production failure that prompted this helper: an
    /// assistant turn with both signed `reasoning` and `tool_calls` triggers a
    /// provider "thinking blocks cannot be modified" 400 because the strip
    /// mutates the surrounding text. After `prepare_conversation_for_summarization`
    /// the message must have no `reasoning` left for the provider to validate.
    #[test]
    fn prepare_for_summarization_drops_reasoning_sibling_on_mutated_assistant() {
        use xai_grok_sampling_types::{AssistantItem, ToolCall, rs};
        let mk_reasoning = || {
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r_123".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: "plan".to_string(),
                })],
                content: None,
                encrypted_content: Some("encrypted_sig".to_string()),
                status: None,
            })
        };
        let result = prepare_conversation_for_summarization(vec![
            ConversationItem::system("system"),
            ConversationItem::user("do stuff"),
            mk_reasoning(),
            ConversationItem::Assistant(AssistantItem {
                content: "I'll search.".into(),
                tool_calls: vec![ToolCall {
                    id: "tc1".into(),
                    name: "grep".into(),
                    arguments: "{}".into(),
                    thought_signature: None,
                }],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            ConversationItem::tool_result("tc1", "match found"),
        ]);
        assert_eq!(
            result.len(),
            3,
            "tool_result and reasoning sibling must be dropped"
        );
        assert!(
            !result
                .iter()
                .any(|m| matches!(m, ConversationItem::Reasoning(_))),
            "reasoning sibling must be dropped"
        );
        let ConversationItem::Assistant(a) = &result[2] else {
            panic!("expected assistant at index 2");
        };
        assert!(a.tool_calls.is_empty(), "tool_calls must be cleared");
        assert!(
            a.content.contains("[Called tools: grep]"),
            "tool annotation must be appended; got {:?}",
            a.content,
        );
    }
    #[test]
    fn prepare_for_summarization_drops_standalone_reasoning_sibling() {
        use xai_grok_sampling_types::{AssistantItem, rs};
        let result = prepare_conversation_for_summarization(vec![
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r_123".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: "thinking".to_string(),
                })],
                content: None,
                encrypted_content: None,
                status: None,
            }),
            ConversationItem::Assistant(AssistantItem {
                content: "plain text response".into(),
                tool_calls: vec![],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
        ]);
        assert_eq!(result.len(), 1);
        let ConversationItem::Assistant(a) = &result[0] else {
            panic!("expected assistant");
        };
        assert_eq!(a.content.as_ref(), "plain text response");
    }
    /// Multi-assistant conversation with mixed reasoning/tool_calls states.
    #[test]
    fn prepare_for_summarization_handles_multi_assistant_mixed_conversation() {
        use xai_grok_sampling_types::{AssistantItem, ToolCall, rs};
        let mk_reasoning = || {
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: "thinking".to_string(),
                })],
                content: None,
                encrypted_content: Some("sig".to_string()),
                status: None,
            })
        };
        let result = prepare_conversation_for_summarization(vec![
            ConversationItem::user("first turn"),
            mk_reasoning(),
            ConversationItem::Assistant(AssistantItem {
                content: "calling grep".into(),
                tool_calls: vec![ToolCall {
                    id: "tc1".into(),
                    name: "grep".into(),
                    arguments: "{}".into(),
                    thought_signature: None,
                }],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            ConversationItem::tool_result("tc1", "match"),
            ConversationItem::user("second turn"),
            mk_reasoning(),
            ConversationItem::Assistant(AssistantItem {
                content: "thinking only".into(),
                tool_calls: vec![],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            ConversationItem::tool_result("tc2", "stray"),
            ConversationItem::user("third turn"),
            ConversationItem::Assistant(AssistantItem {
                content: "plain reply".into(),
                tool_calls: vec![],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
        ]);
        assert_eq!(result.len(), 6);
        assert!(
            !result
                .iter()
                .any(|m| matches!(m, ConversationItem::ToolResult(_)))
        );
        assert!(
            !result
                .iter()
                .any(|m| matches!(m, ConversationItem::Reasoning(_)))
        );
        let assistants: Vec<&AssistantItem> = result
            .iter()
            .filter_map(|m| match m {
                ConversationItem::Assistant(a) => Some(a),
                _ => None,
            })
            .collect();
        assert_eq!(assistants.len(), 3);
        for a in &assistants {
            assert!(a.tool_calls.is_empty(), "tool_calls must be cleared");
        }
        assert!(
            assistants[0].content.contains("[Called tools: grep]"),
            "tool-calling assistant must get annotation; got {:?}",
            assistants[0].content
        );
        assert!(
            !assistants[1].content.contains("[Called tools:"),
            "no-tool-call assistant must not get annotation; got {:?}",
            assistants[1].content
        );
        assert!(
            !assistants[2].content.contains("[Called tools:"),
            "plain assistant must not get annotation; got {:?}",
            assistants[2].content
        );
    }
    /// Calling `prepare_conversation_for_summarization` twice must produce
    /// the same result as calling it once. Guarantees the transformation
    /// has no hidden state and is safe to apply defensively at multiple
    /// layers (e.g. memory flush + compaction both routing through it).
    #[test]
    fn prepare_for_summarization_is_idempotent() {
        use xai_grok_sampling_types::{AssistantItem, ToolCall, rs};
        let input = vec![
            ConversationItem::system("system prompt"),
            ConversationItem::user("hello"),
            ConversationItem::Reasoning(rs::ReasoningItem {
                id: "r1".to_string(),
                summary: vec![rs::SummaryPart::SummaryText(rs::SummaryTextContent {
                    text: "thought".to_string(),
                })],
                content: None,
                encrypted_content: Some("sig".to_string()),
                status: None,
            }),
            ConversationItem::Assistant(AssistantItem {
                content: "hi".into(),
                tool_calls: vec![ToolCall {
                    id: "tc1".into(),
                    name: "ls".into(),
                    arguments: "{}".into(),
                    thought_signature: None,
                }],
                model_id: None,
                model_fingerprint: None,
                reasoning_effort: None,
            }),
            ConversationItem::tool_result("tc1", "files"),
        ];
        let once = prepare_conversation_for_summarization(input.clone());
        let twice = prepare_conversation_for_summarization(once.clone());
        let once_json = serde_json::to_value(&once).unwrap();
        let twice_json = serde_json::to_value(&twice).unwrap();
        assert_eq!(once_json, twice_json, "second pass must be a no-op");
    }
    #[test]
    fn test_strip_images_replaces_with_placeholder() {
        let mut user = ConversationItem::user("describe this");
        user.add_image("data:image/png;base64,iVBORw0KGgo=");
        let input = vec![
            ConversationItem::system("sys"),
            user,
            ConversationItem::assistant("I see an image"),
        ];
        let result = strip_images(input);
        match &result[1] {
            ConversationItem::User(u) => {
                assert_eq!(u.content.len(), 2);
                match &u.content[1] {
                    ContentPart::Text { text } => assert_eq!(text.as_ref(), "[image]"),
                    ContentPart::Image { .. } | ContentPart::File { .. } => {
                        panic!("image should have been stripped")
                    }
                }
            }
            _ => panic!("expected User item"),
        }
    }
    #[test]
    fn test_strip_images_leaves_text_only_messages_unchanged() {
        let input = vec![
            ConversationItem::user("just text"),
            ConversationItem::assistant("reply"),
        ];
        let result = strip_images(input);
        assert_eq!(result[0].text_content(), "just text");
    }
    #[test]
    fn test_strip_images_resyncs_ordered_tool_result_text_mirror() {
        let input = vec![ConversationItem::tool_result_with_ordered_content(
            "wait-1",
            vec![
                CustomToolOutputContent::text("A"),
                CustomToolOutputContent::image(
                    "data:image/png;base64,AA==",
                    CustomToolOutputImageDetail::Original,
                ),
                CustomToolOutputContent::text("B"),
            ],
        )];

        let result = strip_images(input);
        let ConversationItem::ToolResult(output) = &result[0] else {
            panic!("expected ToolResult");
        };
        assert_eq!(output.content.as_ref(), "A[image]B");
        assert!(
            output
                .ordered_content
                .iter()
                .all(|part| matches!(part, CustomToolOutputContent::Text { .. }))
        );
    }
    #[test]
    fn test_prepare_for_summarization_strips_images() {
        let mut user = ConversationItem::user("look at this");
        user.add_image("data:image/jpeg;base64,/9j/4AAQ");
        let input = vec![
            ConversationItem::system("sys"),
            user,
            ConversationItem::assistant("ok"),
        ];
        let result = prepare_conversation_for_summarization(input);
        match &result[1] {
            ConversationItem::User(u) => {
                for part in &u.content {
                    assert!(
                        !matches!(part, ContentPart::Image { .. }),
                        "images should be stripped by prepare_conversation_for_summarization"
                    );
                }
            }
            _ => panic!("expected User item"),
        }
    }
    /// The segment view must KEEP verbatim tool I/O (calls + results) — that's
    /// what lets the model recover exact outputs — while the summary view drops
    /// it. Guards against anyone collapsing the two preps into one.
    #[test]
    fn prepare_conversation_for_segment_keeps_tool_io_unlike_summary() {
        use xai_grok_sampling_types::ToolCall;
        let mut user = ConversationItem::user("read a.rs");
        user.add_image("data:image/png;base64,iVBORw0KGgo=");
        let conv = vec![
            ConversationItem::system("sys"),
            user,
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "c1".into(),
                name: "read_file".to_string(),
                arguments: r#"{"target_file":"a.rs"}"#.into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("c1", "fn main() {}"),
        ];
        let has_tool_calls = |items: &[ConversationItem]| {
            items
                .iter()
                .any(|i| matches!(i, ConversationItem::Assistant(a) if !a.tool_calls.is_empty()))
        };
        let has_tool_result = |items: &[ConversationItem]| {
            items
                .iter()
                .any(|i| matches!(i, ConversationItem::ToolResult(_)))
        };
        let has_image = |items: &[ConversationItem]| {
            items.iter().any(|i| {
                matches!(i, ConversationItem::User(u)
                    if u.content.iter().any(|p| matches!(p, ContentPart::Image { .. })))
            })
        };
        let seg = prepare_conversation_for_segment(conv.clone());
        assert!(
            has_tool_calls(&seg),
            "segment view must keep structured tool calls"
        );
        assert!(has_tool_result(&seg), "segment view must keep tool results");
        assert!(!has_image(&seg), "segment view must strip base64 images");
        let summ = prepare_conversation_for_summarization(conv);
        assert!(!has_tool_calls(&summ), "summary view flattens tool calls");
        assert!(!has_tool_result(&summ), "summary view drops tool results");
    }
    /// Verbatim view keeps tool calls (with arguments) and results — no flattening, no dropped results.
    #[test]
    fn verbatim_keeps_tool_calls_args_and_results() {
        use xai_grok_sampling_types::ToolCall;
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("read a.rs"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "c1".into(),
                name: "read_file".to_string(),
                arguments: r#"{"target_file":"a.rs"}"#.into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("c1", "fn main() {}"),
        ];
        let result = prepare_conversation_for_verbatim_summarization(conv, false);
        match &result[2] {
            ConversationItem::Assistant(a) => {
                assert_eq!(a.tool_calls.len(), 1, "tool call must survive verbatim");
                assert_eq!(a.tool_calls[0].name, "read_file");
                assert!(
                    a.tool_calls[0].arguments.contains("a.rs"),
                    "arguments (the path) must be preserved, not dropped"
                );
                assert!(
                    !a.content.contains("[Called tools:"),
                    "verbatim view must NOT flatten tool calls into text"
                );
            }
            _ => panic!("expected Assistant with tool_calls"),
        }
        match &result[3] {
            ConversationItem::ToolResult(t) => {
                assert_eq!(t.content.as_ref(), "fn main() {}")
            }
            _ => panic!("expected ToolResult to survive"),
        }
    }
    /// Reasoning kept on non-Messages backends, stripped on Messages — tool I/O survives either way.
    #[test]
    fn verbatim_reasoning_kept_unless_messages_backend() {
        use xai_grok_sampling_types::{ToolCall, rs};
        let mk = || {
            vec![
                ConversationItem::system("sys"),
                ConversationItem::Reasoning(rs::ReasoningItem {
                    id: "r1".to_string(),
                    summary: vec![],
                    content: None,
                    encrypted_content: Some("sig".to_string()),
                    status: None,
                }),
                ConversationItem::assistant_tool_calls(vec![ToolCall {
                    id: "c1".into(),
                    name: "grep".to_string(),
                    arguments: "{}".into(),
                    thought_signature: None,
                }]),
                ConversationItem::tool_result("c1", "match"),
            ]
        };
        let kept = prepare_conversation_for_verbatim_summarization(mk(), false);
        assert!(
            kept.iter()
                .any(|i| matches!(i, ConversationItem::Reasoning(_))),
            "reasoning must be kept when strip_reasoning = false (Grok backends)"
        );
        let stripped = prepare_conversation_for_verbatim_summarization(mk(), true);
        assert!(
            !stripped
                .iter()
                .any(|i| matches!(i, ConversationItem::Reasoning(_))),
            "reasoning must be stripped when strip_reasoning = true (Messages backend)"
        );
        assert!(
            stripped
                .iter()
                .any(|i| matches!(i, ConversationItem::ToolResult(_))),
            "tool results must survive even when reasoning is stripped"
        );
    }
    /// A trailing incomplete `tool_calls` turn is dropped; an earlier complete run is preserved.
    #[test]
    fn verbatim_truncates_trailing_incomplete_tool_call() {
        use xai_grok_sampling_types::ToolCall;
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("go"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "c1".into(),
                name: "read_file".to_string(),
                arguments: r#"{"target_file":"a.rs"}"#.into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("c1", "fn main() {}"),
            // Trailing, no matching ToolResult — results never arrived.
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "c2".into(),
                name: "grep".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
        ];
        let result = prepare_conversation_for_verbatim_summarization(conv, false);
        assert_eq!(
            result.len(),
            4,
            "trailing incomplete tool call must be dropped"
        );
        assert!(matches!(
            result.last(),
            Some(ConversationItem::ToolResult(_))
        ));
    }
    /// A conversation ending in a complete tool run (tail = `ToolResult`) is left untouched.
    #[test]
    fn verbatim_keeps_trailing_complete_tool_run() {
        use xai_grok_sampling_types::ToolCall;
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "c1".into(),
                name: "read_file".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("c1", "ok"),
        ];
        let result = prepare_conversation_for_verbatim_summarization(conv, false);
        assert_eq!(result.len(), 3, "complete trailing run must be preserved");
    }
    /// A conversation already within budget is returned unchanged.
    #[test]
    fn fit_returns_unchanged_when_within_budget() {
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("hi"),
            ConversationItem::assistant("hello"),
        ];
        let out = fit_conversation_to_budget(conv, 1_000_000);
        assert_eq!(out.len(), 3);
    }
    /// Over budget: oldest whole turns dropped; System and most-recent turns survive.
    #[test]
    fn fit_drops_oldest_turns_keeps_system_and_recent() {
        let big = "x".repeat(800);
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::user(&big),      // old + large -> dropped
            ConversationItem::assistant(&big), // old + large -> dropped
            ConversationItem::user("recent question"),
            ConversationItem::assistant("recent answer"),
        ];
        let out = fit_conversation_to_budget(conv, 60);
        assert!(
            matches!(out.first(), Some(ConversationItem::System(_))),
            "system must be kept"
        );
        assert!(
            out.iter().any(|i| i.text_content() == "recent answer"),
            "most-recent turn must be kept"
        );
        assert!(
            !out.iter().any(|i| i.text_content().len() > 100),
            "the large old turns must be dropped"
        );
    }
    /// Trimming must not leave a leading orphan `ToolResult` whose assistant turn was dropped.
    #[test]
    fn fit_drops_leading_orphan_tool_result() {
        use xai_grok_sampling_types::ToolCall;
        let big = "y".repeat(2000);
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "c1".into(),
                name: "read_file".to_string(),
                arguments: big.into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("c1", "result-old"),
            ConversationItem::user("recent"),
        ];
        let out = fit_conversation_to_budget(conv, 5);
        assert!(
            !out.iter()
                .any(|i| matches!(i, ConversationItem::ToolResult(_))),
            "orphaned tool result (its assistant turn was trimmed) must be dropped"
        );
        assert!(matches!(out.first(), Some(ConversationItem::System(_))));
    }
    /// An oversized most-recent tool result is kept but truncated in place (with its `tool_use`), not dropped.
    #[test]
    fn fit_truncates_oversized_tail_result_in_place() {
        use xai_grok_sampling_types::ToolCall;
        let huge = "z".repeat(40_000);
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("old"),
            ConversationItem::assistant("old answer"),
            ConversationItem::assistant_tool_calls(vec![ToolCall {
                id: "c1".into(),
                name: "read_file".to_string(),
                arguments: "{}".into(),
                thought_signature: None,
            }]),
            ConversationItem::tool_result("c1", huge.as_str()), // triggering result
        ];
        let out = fit_conversation_to_budget(conv, 100);
        let tr = out
            .iter()
            .find_map(|i| match i {
                ConversationItem::ToolResult(t) => Some(t),
                _ => None,
            })
            .expect("triggering tool result must be kept (truncated), not dropped");
        assert!(
            tr.content.contains("truncated"),
            "kept result must carry a truncation marker"
        );
        assert!(
            tr.content.len() < huge.len(),
            "kept result content must be shortened"
        );
        assert!(
            out.iter()
                .any(|i| matches!(i, ConversationItem::Assistant(a) if !a.tool_calls.is_empty())),
            "owning assistant tool_use must be kept so the result is not orphaned"
        );
        let est: u64 = out.iter().map(estimate_item_tokens).sum();
        assert!(
            est <= 100 + 64,
            "truncated unit should fit budget (+ marker slack)"
        );
    }
    /// A single oversized trailing text turn is also truncated in place, not dropped.
    #[test]
    fn fit_truncates_oversized_tail_text_item() {
        let huge = "q".repeat(40_000);
        let conv = vec![
            ConversationItem::system("sys"),
            ConversationItem::user("old"),
            ConversationItem::assistant(huge.as_str()),
        ];
        let out = fit_conversation_to_budget(conv, 100);
        match out.last().expect("tail kept") {
            ConversationItem::Assistant(a) => {
                assert!(a.content.contains("truncated"));
                assert!(a.content.len() < huge.len());
            }
            other => panic!("expected truncated trailing assistant, got {other:?}"),
        }
    }
    /// Ordered function-tool output shares one aggregate budget across text and
    /// image blocks instead of granting every text block the full allowance.
    #[test]
    fn truncate_ordered_tool_result_obeys_aggregate_budget() {
        let first = "a".repeat(200);
        let last = "b".repeat(4_000);
        let item = ConversationItem::tool_result_with_ordered_content(
            "call-ordered",
            vec![
                CustomToolOutputContent::text(first.clone()),
                CustomToolOutputContent::image(
                    "data:image/png;base64,AAAA",
                    CustomToolOutputImageDetail::Original,
                ),
                CustomToolOutputContent::text(last),
                CustomToolOutputContent::image(
                    "data:image/png;base64,BBBB",
                    CustomToolOutputImageDetail::Low,
                ),
            ],
        );

        let truncated = truncate_item_to_tokens(item, 900);
        let ConversationItem::ToolResult(result) = truncated else {
            panic!("expected tool result");
        };

        assert_eq!(result.ordered_content.len(), 3);
        assert!(matches!(
            &result.ordered_content[0],
            CustomToolOutputContent::Text { text } if text.as_ref() == first
        ));
        assert!(matches!(
            &result.ordered_content[1],
            CustomToolOutputContent::Image {
                detail: CustomToolOutputImageDetail::Original,
                ..
            }
        ));
        assert!(matches!(
            &result.ordered_content[2],
            CustomToolOutputContent::Text { text }
                if text.starts_with('b') && text.contains("truncated")
        ));
        assert_eq!(
            result.content.as_ref(),
            result
                .ordered_content
                .iter()
                .filter_map(|part| match part {
                    CustomToolOutputContent::Text { text } => Some(text.as_ref()),
                    CustomToolOutputContent::Image { .. } => None,
                })
                .collect::<Vec<_>>()
                .join("")
        );
        assert!(
            estimate_item_tokens(&ConversationItem::ToolResult(result)) <= 900,
            "aggregate ordered output must respect the per-item token budget"
        );
    }
    /// Native custom-tool output uses the same aggregate accounting and keeps
    /// retained text/image blocks in their original order.
    #[test]
    fn truncate_custom_tool_output_obeys_aggregate_budget() {
        let item = ConversationItem::custom_tool_output(CustomToolOutputItem::new(
            "call-custom",
            vec![
                CustomToolOutputContent::text("a".repeat(100)),
                CustomToolOutputContent::image(
                    "data:image/png;base64,AAAA",
                    CustomToolOutputImageDetail::High,
                ),
                CustomToolOutputContent::text("b".repeat(100)),
                CustomToolOutputContent::image(
                    "data:image/png;base64,BBBB",
                    CustomToolOutputImageDetail::Auto,
                ),
                CustomToolOutputContent::text("c".repeat(2_000)),
            ],
        ));

        let truncated = truncate_item_to_tokens(item, 1_600);
        let ConversationItem::CustomToolOutput(output) = truncated else {
            panic!("expected custom tool output");
        };

        assert_eq!(output.content.len(), 5);
        assert!(matches!(
            &output.content[0],
            CustomToolOutputContent::Text { text } if text.starts_with('a')
        ));
        assert!(matches!(
            &output.content[1],
            CustomToolOutputContent::Image {
                detail: CustomToolOutputImageDetail::High,
                ..
            }
        ));
        assert!(matches!(
            &output.content[2],
            CustomToolOutputContent::Text { text } if text.starts_with('b')
        ));
        assert!(matches!(
            &output.content[3],
            CustomToolOutputContent::Image {
                detail: CustomToolOutputImageDetail::Auto,
                ..
            }
        ));
        assert!(matches!(
            &output.content[4],
            CustomToolOutputContent::Text { text }
                if text.starts_with('c') && text.contains("truncated")
        ));
        assert!(
            estimate_item_tokens(&ConversationItem::CustomToolOutput(output)) <= 1_600,
            "aggregate native output must respect the per-item token budget"
        );
    }
    /// Incompactable-state regression: `fit` must charge images (765 each), so an image-heavy old turn is trimmed.
    #[test]
    fn fit_counts_user_images_against_budget() {
        use xai_grok_sampling_types::ContentPart;
        let mut img_user = ConversationItem::user("");
        for _ in 0..50 {
            img_user.add_image("data:image/png;base64,AAAA");
        }
        let conv = vec![
            ConversationItem::system("sys"),
            img_user, // old turn, huge by image charges, ~0 by text bytes
            ConversationItem::user("recent question"),
            ConversationItem::assistant("recent answer"),
        ];
        let out = fit_conversation_to_budget(conv, 1_000);
        assert!(
            !out.iter().any(|i| matches!(
                i,
                ConversationItem::User(u)
                    if u.content.iter().any(|p| matches!(p, ContentPart::Image { .. }))
            )),
            "image-heavy old turn must be counted (765/image) and trimmed, not kept"
        );
        assert!(
            out.iter().any(|i| i.text_content() == "recent answer"),
            "recent turn must survive"
        );
    }
    /// Incompactable-state regression: `fit` must charge encrypted-reasoning bytes (enc/4), so the old turn is trimmed.
    #[test]
    fn fit_counts_encrypted_reasoning_against_budget() {
        use xai_grok_sampling_types::rs;
        let big_enc = "Z".repeat(40_000);
        let reasoning = ConversationItem::Reasoning(rs::ReasoningItem {
            id: "r1".to_string(),
            summary: vec![],
            content: None,
            encrypted_content: Some(big_enc),
            status: None,
        });
        let conv = vec![
            ConversationItem::system("sys"),
            reasoning, // old turn, huge by encrypted bytes, 0 by visible text
            ConversationItem::user("recent question"),
            ConversationItem::assistant("recent answer"),
        ];
        let out = fit_conversation_to_budget(conv, 1_000);
        assert!(
            !out.iter()
                .any(|i| matches!(i, ConversationItem::Reasoning(_))),
            "encrypted-reasoning bytes must be counted and the old turn trimmed"
        );
        assert!(
            out.iter().any(|i| i.text_content() == "recent answer"),
            "recent turn must survive"
        );
    }

    #[test]
    fn inv_stor_06_fit_preserves_owner_across_reasoning_caps_owner_and_user_images() {
        use xai_grok_sampling_types::{ToolCall, rs};

        // 1. Intervening Reasoning between Assistant(tool_calls) and oversized ToolResult
        // must never emit an orphaned ToolResult.
        let asst = ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: "tc_1".into(),
            name: "read_file".to_string(),
            arguments: r#"{"path":"a.rs"}"#.into(),
            thought_signature: None,
        }]);
        let reasoning = ConversationItem::Reasoning(rs::ReasoningItem {
            id: "r1".to_string(),
            summary: vec![],
            content: None,
            encrypted_content: None,
            status: None,
        });
        let huge_tr = ConversationItem::tool_result("tc_1", "X".repeat(20_000));
        let out = fit_conversation_to_budget(
            vec![ConversationItem::system("sys"), asst, reasoning, huge_tr],
            200,
        );
        let has_owner = out
            .iter()
            .any(|i| matches!(i, ConversationItem::Assistant(a) if a.tool_calls.iter().any(|tc| tc.id.as_ref() == "tc_1")));
        let has_result = out
            .iter()
            .any(|i| matches!(i, ConversationItem::ToolResult(tr) if tr.tool_call_id == "tc_1"));
        assert!(
            has_owner && has_result,
            "owner and result must be paired: {out:?}"
        );
        let total: u64 = out.iter().map(estimate_item_tokens).sum();
        assert!(total <= 200, "output tokens {total} exceeded budget 200");

        // 2. Oversized owning Assistant(tool_calls) must be truncated to fit budget.
        let huge_asst = ConversationItem::assistant_tool_calls(vec![ToolCall {
            id: "tc_big".into(),
            name: "write_file".to_string(),
            arguments: "A".repeat(40_000).into(),
            thought_signature: None,
        }]);
        let big_tr = ConversationItem::tool_result("tc_big", "B".repeat(40_000));
        let out = fit_conversation_to_budget(
            vec![ConversationItem::system("sys"), huge_asst, big_tr],
            200,
        );
        let total: u64 = out.iter().map(estimate_item_tokens).sum();
        assert!(total <= 200, "oversized owner exceeded budget: {total}");
        assert!(
            out.iter().any(|i| matches!(i, ConversationItem::Assistant(a) if a.tool_calls.iter().any(|tc| tc.id.as_ref() == "tc_big"))),
            "owning assistant must remain paired"
        );

        // 3. Multi-part User message with multiple text parts + inline images
        // must respect aggregate budget including image token cost.
        let mut user = ConversationItem::user("T".repeat(4_000));
        if let ConversationItem::User(ref mut u) = user {
            u.content.push(ContentPart::Text {
                text: std::sync::Arc::from("U".repeat(4_000)),
            });
        }
        user.add_image("data:image/png;base64,AAAA");
        user.add_image("data:image/png;base64,BBBB");
        let out = fit_conversation_to_budget(vec![ConversationItem::system("sys"), user], 200);
        let total: u64 = out.iter().map(estimate_item_tokens).sum();
        assert!(
            total <= 200,
            "multi-part user with images exceeded budget 200: {total}"
        );
    }
}
