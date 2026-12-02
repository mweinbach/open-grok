use crate::session::user_message::user_query;
use agent_client_protocol::{self as acp, ImageContent};
use base64::Engine as _;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use xai_grok_workspace::file_system::{
    FileReference, render_embedded_resource, render_file_reference,
};

/// Maximum raw byte size (20 MiB -> ~26.7 MiB base64) for inline audio, video,
/// PDF, and document attachments parsed from user prompts.
const MAX_PROMPT_MEDIA_BYTES: usize = 20 * 1024 * 1024;
const MAX_PROMPT_MEDIA_BASE64_LEN: usize = MAX_PROMPT_MEDIA_BYTES * 4 / 3 + 4;

/// A non-image multimodal file attachment (audio, video, PDF, or Office
/// document) extracted from an ACP prompt or `@file` reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptFileAttachment {
    pub filename: Option<String>,
    pub mime_type: String,
    pub data: String,
}

/// Whether the active `(provider, backend)` route accepts an inline binary
/// `ContentPart::File` with the given canonical MIME type.
pub(crate) fn backend_accepts_media_mime(
    provider: xai_grok_sampling_types::ModelProvider,
    backend: crate::sampling::ApiBackend,
    mime_type: &str,
) -> bool {
    match backend {
        crate::sampling::ApiBackend::GeminiInteractions
        | crate::sampling::ApiBackend::GoogleAiStudio => true,
        crate::sampling::ApiBackend::Responses => mime_type.eq_ignore_ascii_case("application/pdf"),
        crate::sampling::ApiBackend::ChatCompletions => {
            provider == xai_grok_sampling_types::ModelProvider::OpenRouter
                && mime_type.eq_ignore_ascii_case("application/pdf")
        }
        crate::sampling::ApiBackend::Messages => false,
    }
}

fn is_supported_multimodal_file_mime(mime: &str) -> bool {
    mime.starts_with("audio/")
        || mime.starts_with("video/")
        || matches!(
            mime,
            "application/pdf"
                | "text/csv"
                | "application/vnd.openxmlformats-officedocument.presentationml.presentation"
                | "application/vnd.ms-powerpoint"
                | "application/vnd.oasis.opendocument.presentation"
                | "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                | "application/msword"
                | "application/vnd.openxmlformats-officedocument.wordprocessingml.template"
                | "application/vnd.oasis.opendocument.text"
                | "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                | "application/vnd.ms-excel"
                | "application/vnd.oasis.opendocument.spreadsheet"
        )
}

fn has_binary_media_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .and_then(xai_grok_sampling_types::infer_media_mime_from_extension)
        .is_some_and(|mime| !mime.eq_ignore_ascii_case("text/csv"))
}

fn detect_prompt_media_mime(path: &Path, bytes: &[u8]) -> Option<String> {
    if let Some(ext) = path.extension().and_then(|e| e.to_str())
        && let Some(mime) = xai_grok_sampling_types::infer_media_mime_from_extension(ext)
    {
        return Some(mime.to_owned());
    }
    let inferred = infer::get(bytes)?;
    let normalized = xai_grok_sampling_types::normalize_gemini_media_mime(inferred.mime_type());
    if normalized.starts_with("image/") || is_supported_multimodal_file_mime(&normalized) {
        Some(normalized)
    } else {
        None
    }
}

async fn read_at_mention_media(
    path: &Path,
    image_parts: &mut Vec<ImageContent>,
    file_parts: &mut Vec<PromptFileAttachment>,
) -> Option<String> {
    let bytes = tokio::fs::read(path).await.ok()?;
    let mime = detect_prompt_media_mime(path, &bytes)?;
    let size = bytes.len();
    if size > MAX_PROMPT_MEDIA_BYTES {
        return Some(format!(
            r#"<file_contents type="media" path="{}" mime_type="{mime}" size="{size}" skipped="true" reason="media file exceeds 20 MB inline limit"/>"#,
            path.display(),
        ));
    }
    let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
    if mime.starts_with("image/") {
        image_parts.push(ImageContent::new(encoded, mime.clone()));
    } else {
        let filename = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
        file_parts.push(PromptFileAttachment {
            filename,
            mime_type: mime.clone(),
            data: encoded,
        });
    }
    Some(format!(
        r#"<file_contents type="media" path="{}" mime_type="{mime}" size="{size}"/>"#,
        path.display(),
    ))
}

/// Parsed prompt with context and query kept separate.
///
/// Some templates put `<user_query>` last (context first); Grok puts it first.
/// Keeping them separate lets the caller truncate context without
/// searching for the query boundary in a flat string.
#[derive(Debug, Clone)]
pub struct ParsedPrompt {
    /// Context blocks: `<attached_files>` payloads and resource-link sections.
    /// Grok mode may include editor open/focus metadata; the compat mode does not.
    /// Empty string when there is no context.
    pub context: String,
    /// The user's query, already wrapped in `<user_query>` tags
    /// (or raw when verbatim).
    pub query: String,
    /// Skill information block: `<skill_information>` envelope with expanded
    /// skill content. Empty string when no skills were invoked.
    pub skill_information: String,
    /// Extracted images from the prompt.
    pub images: Vec<ImageContent>,
    /// Extracted non-image multimodal files (audio, video, PDF, Office docs).
    pub files: Vec<PromptFileAttachment>,
    /// Whether the prompt was parsed in query-last mode.
    pub is_cursor: bool,
}
impl ParsedPrompt {
    /// Assemble into the final message string with correct ordering.
    pub fn assemble(&self) -> String {
        Self::assemble_parts_with_skills(
            &self.context,
            &self.query,
            &self.skill_information,
            self.is_cursor,
        )
    }
    /// Assemble context, query, and skill information into the final message string.
    ///
    /// Layout:
    /// - **Grok mode:** `<user_query>` + `<skill_information>` + context
    /// - **Query-last mode:** context + `<user_query>` + `<skill_information>`
    ///
    /// The `<skill_information>` block always follows `<user_query>` immediately
    /// so the model sees the user's request and skill instructions together.
    pub fn assemble_parts_with_skills(
        context: &str,
        query: &str,
        skill_information: &str,
        is_cursor: bool,
    ) -> String {
        let query_block = if skill_information.is_empty() {
            query.to_string()
        } else {
            format!("{query}\n{skill_information}")
        };
        if context.is_empty() {
            return query_block;
        }
        let _ = is_cursor;
        format!("{query_block}\n\n{context}")
    }
}
/// Parses ACP prompt content blocks into a [`ParsedPrompt`] with context
/// and query kept separate.
///
/// When `is_cursor` is true, produces query-last format output:
/// - `<attached_files>` (bare), resource links, then `<user_query>` last
/// - File references use `<code_selection>` tags
///
/// When `is_cursor` is false, produces original Grok-format output:
/// - `<user_query>` first, then `<system-reminder>` wrapped `<attached_files>` and resource links
/// - File references use `<file_contents>` tags
pub async fn parse_prompt(
    prompt: &[acp::ContentBlock],
    working_directory: PathBuf,
    _session_info: &crate::session::info::Info,
    verbatim: bool,
    is_cursor: bool,
) -> Result<ParsedPrompt, acp::Error> {
    parse_prompt_with_skills(
        prompt,
        working_directory,
        _session_info,
        verbatim,
        is_cursor,
        String::new(),
    )
    .await
}
/// Parse prompt with optional pre-built skill information block.
///
/// This is the full-featured entry point. `parse_prompt` delegates here with
/// an empty `skill_information` string for backward compatibility.
pub(crate) async fn parse_prompt_with_skills(
    prompt: &[acp::ContentBlock],
    working_directory: PathBuf,
    _session_info: &crate::session::info::Info,
    verbatim: bool,
    is_cursor: bool,
    skill_information: String,
) -> Result<ParsedPrompt, acp::Error> {
    let mut message_parts: Vec<String> = Vec::new();
    let mut image_parts = Vec::new();
    let mut file_parts: Vec<PromptFileAttachment> = Vec::new();
    let mut resource_links = Vec::new();
    let mut embedded_resources = Vec::new();
    for block in prompt {
        match block {
            acp::ContentBlock::Text(text) => message_parts.push(text.text.clone()),
            acp::ContentBlock::Image(image_content) => image_parts.push(image_content.clone()),
            acp::ContentBlock::Audio(audio_content) => {
                if audio_content.data.len() <= MAX_PROMPT_MEDIA_BASE64_LEN {
                    let mime = xai_grok_sampling_types::normalize_gemini_media_mime(
                        &audio_content.mime_type,
                    );
                    let mime_type = if mime.is_empty() {
                        "audio/wav".to_owned()
                    } else {
                        mime
                    };
                    file_parts.push(PromptFileAttachment {
                        filename: None,
                        mime_type,
                        data: audio_content.data.clone(),
                    });
                }
            }
            acp::ContentBlock::ResourceLink(link) => {
                resource_links.push(link.clone());
                if link.meta.is_none() {
                    let path = extract_path_from_uri(link);
                    message_parts.push(format!("@{path}"));
                }
            }
            acp::ContentBlock::Resource(resource) => {
                if let acp::EmbeddedResourceResource::BlobResourceContents(blob) =
                    &resource.resource
                    && blob.blob.len() <= MAX_PROMPT_MEDIA_BASE64_LEN
                {
                    let raw_name = blob.uri.strip_prefix("file://").unwrap_or(&blob.uri);
                    let path = Path::new(raw_name);
                    let filename = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned());
                    let mime = blob
                        .mime_type
                        .as_deref()
                        .map(xai_grok_sampling_types::normalize_gemini_media_mime)
                        .filter(|m| !m.is_empty())
                        .or_else(|| {
                            path.extension()
                                .and_then(|e| e.to_str())
                                .and_then(xai_grok_sampling_types::infer_media_mime_from_extension)
                                .map(str::to_owned)
                        });
                    if let Some(mime_type) = mime {
                        if mime_type.starts_with("image/") {
                            image_parts.push(ImageContent::new(blob.blob.clone(), mime_type));
                        } else if is_supported_multimodal_file_mime(&mime_type) {
                            file_parts.push(PromptFileAttachment {
                                filename,
                                mime_type,
                                data: blob.blob.clone(),
                            });
                        }
                    }
                }
                embedded_resources.push(resource.clone());
            }
            other => {
                return Err(acp::Error::invalid_params()
                    .data(format!("unsupported content block in prompt: {other:?}")));
            }
        }
    }
    let message = message_parts.join(" ");
    let file_ref_tokens = collect_file_references(&message);
    let mut file_ref_contents = Vec::new();
    for token in file_ref_tokens {
        let Some(mut file_ref) = FileReference::parse(&token) else {
            continue;
        };
        file_ref.path = working_directory.join(&file_ref.path);
        let media_path = file_ref.path.clone();
        let prefer_binary_media = file_ref.start_line.is_none()
            && file_ref.end_line.is_none()
            && has_binary_media_extension(&media_path);
        let rendered_file = if prefer_binary_media {
            read_at_mention_media(&media_path, &mut image_parts, &mut file_parts).await
        } else if let Some(rendered) = render_file_reference(file_ref, is_cursor).await {
            Some(rendered)
        } else {
            read_at_mention_media(&media_path, &mut image_parts, &mut file_parts).await
        };
        if let Some(rendered_file) = rendered_file {
            tracing::info_span!("at_mention", mention_type = "file", success = true)
                .in_scope(|| {});
            file_ref_contents.push(rendered_file);
        } else {
            tracing::info_span!("at_mention", mention_type = "file", success = false)
                .in_scope(|| {});
        }
    }
    let mut embedded_contents = Vec::new();
    for resource in &embedded_resources {
        if let Some(rendered) = render_embedded_resource(resource, is_cursor).await {
            embedded_contents.push(rendered);
        }
    }
    let parsed = render_message(
        message,
        embedded_contents,
        file_ref_contents,
        &resource_links,
        verbatim,
        is_cursor,
    );
    Ok(ParsedPrompt {
        context: parsed.0,
        query: parsed.1,
        skill_information,
        images: image_parts,
        files: file_parts,
        is_cursor,
    })
}
/// Returns `(context, query)` — the two halves of the prompt kept separate
/// so the caller can truncate context without searching for the query boundary.
fn render_message(
    message: String,
    embedded_contents: Vec<String>,
    file_ref_contents: Vec<String>,
    resource_links: &[acp::ResourceLink],
    verbatim: bool,
    is_cursor: bool,
) -> (String, String) {
    let all_attached_contents: Vec<String> = embedded_contents
        .into_iter()
        .chain(file_ref_contents)
        .collect();
    let wrap = |msg: String| -> String { if verbatim { msg } else { user_query(msg) } };
    let query = wrap(message);
    let _ = is_cursor;
    let mut context = String::new();
    if !all_attached_contents.is_empty() {
        context.push_str(&format!(
            r#"<system-reminder>
Below are some potentially helpful/relevant pieces of information for figuring out how to respond

<attached_files>

{}

</attached_files>

</system-reminder>"#,
            all_attached_contents.join("\n\n"),
        ));
    }
    if !resource_links.is_empty() {
        if !context.is_empty() {
            context.push_str("\n\n");
        }
        context.push_str(&render_resource_links_grok(resource_links));
    }
    (context, query)
}
fn collect_file_references(message: &str) -> Vec<String> {
    let mut paths = Vec::new();
    let mut i = 0;
    while i < message.len() {
        if !message.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let Some(at_symbol_offset) = message[i..].find('@') else {
            break;
        };
        let at = i + at_symbol_offset;
        if !message.is_char_boundary(at) {
            i = at.saturating_add(1);
            continue;
        }
        let start = at + '@'.len_utf8();
        if start > message.len() || !message.is_char_boundary(start) {
            break;
        }
        if let Some(ch) = message[..at].chars().next_back()
            && (ch.is_alphanumeric() || ch == '_')
        {
            i = start;
            continue;
        }
        let rest = &message[start..];
        let token = rest.split_whitespace().next().unwrap_or("");
        if !token.is_empty() {
            paths.push(token.to_string());
        }
        i = start + token.len().max(1);
        while i < message.len() && !message.is_char_boundary(i) {
            i += 1;
        }
    }
    paths
}
#[derive(Debug, Deserialize)]
struct CursorPosition {
    line: u64,
    column: u64,
}
#[derive(Debug, Deserialize)]
#[serde(tag = "fileState")]
enum FileState {
    /// The file is currently visible in the editor
    #[serde(rename = "focused")]
    Focused { cursor: CursorPosition },
    /// The file is open in a tab but not currently visible
    #[serde(rename = "open")]
    Open,
}
#[derive(Debug, Deserialize)]
struct EditorMeta {
    source: String,
    #[serde(flatten)]
    file_state: FileState,
}
fn parse_editor_meta(link: &acp::ResourceLink) -> Option<EditorMeta> {
    let meta_value = link.meta.as_ref()?;
    let editor_meta: EditorMeta =
        serde_json::from_value(serde_json::Value::Object(meta_value.clone())).ok()?;
    if editor_meta.source != "editor" {
        return None;
    }
    Some(editor_meta)
}
fn extract_path_from_uri(link: &acp::ResourceLink) -> String {
    if let Some(path) = link.uri.strip_prefix("file://") {
        path.to_string()
    } else {
        link.name.clone()
    }
}
fn render_regular_links(links: &[&acp::ResourceLink]) -> String {
    let mut s =
        String::from("Below is data for the files mentioned by the user\nReferenced resources:\n");
    for (idx, link) in links.iter().enumerate() {
        let label = link
            .title
            .as_deref()
            .or(link.description.as_deref())
            .unwrap_or(&link.name);
        if let Some(size) = link.size {
            s.push_str(&format!("{idx}. {label} -> {} (~{size} bytes)\n", link.uri));
        } else {
            s.push_str(&format!("{idx}. {label} -> {}\n", link.uri));
        }
    }
    s.trim_end_matches('\n').to_string()
}
/// Grok-format resource links: `<focused_files>` / `<open_files>` with
/// metadata inside a `<system-reminder>` wrapper.
fn render_resource_links_grok(resource_links: &[acp::ResourceLink]) -> String {
    let mut regular_links = Vec::new();
    let mut focused_files = Vec::new();
    let mut open_files = Vec::new();
    for link in resource_links {
        match parse_editor_meta(link) {
            Some(EditorMeta {
                file_state: FileState::Focused { cursor },
                ..
            }) => {
                focused_files.push((extract_path_from_uri(link), cursor));
            }
            Some(EditorMeta {
                file_state: FileState::Open,
                ..
            }) => {
                open_files.push(extract_path_from_uri(link));
            }
            None => {
                regular_links.push(link);
            }
        }
    }
    let mut sections: Vec<String> = Vec::new();
    if !regular_links.is_empty() {
        sections.push(render_regular_links(&regular_links));
    }
    if !focused_files.is_empty() {
        sections.push(render_focused_files(&focused_files));
    }
    if !open_files.is_empty() {
        sections.push(render_open_files(&open_files));
    }
    format!(
        "<system-reminder>\n{}\n</system-reminder>",
        sections.join("\n\n")
    )
}
fn render_focused_files(files: &[(String, CursorPosition)]) -> String {
    let mut s = String::from(
        "Below is data for the file(s) the user is currently actively looking at while making their query\n<focused_files>\n",
    );
    for (path, cursor) in files {
        s.push_str(&format!(
            "<file path=\"{path}\" cursor_line=\"{}\" cursor_column=\"{}\"/>\n",
            cursor.line, cursor.column
        ));
    }
    s.push_str("</focused_files>");
    s
}
fn render_open_files(paths: &[String]) -> String {
    let mut s = String::from(
        "Below is data for the file(s) the user has previously opened but are not currently visible to the user\n<open_files>\n",
    );
    for path in paths {
        s.push_str(&format!("<file path=\"{path}\"/>\n"));
    }
    s.push_str("</open_files>");
    s
}
#[cfg(test)]
mod tests {
    use super::*;
    /// Assemble a `render_message` result into a flat string for test assertions.
    fn assemble(parts: (String, String), is_cursor: bool) -> String {
        let (context, query) = parts;
        if context.is_empty() {
            return query;
        }
        if is_cursor {
            format!("{context}\n\n{query}")
        } else {
            format!("{query}\n\n{context}")
        }
    }
    /// Shorthand: render + assemble for grok mode.
    fn render_grok(
        message: &str,
        embedded: Vec<String>,
        file_refs: Vec<String>,
        links: &[acp::ResourceLink],
        verbatim: bool,
    ) -> String {
        assemble(
            render_message(message.into(), embedded, file_refs, links, verbatim, false),
            false,
        )
    }
    #[test]
    fn test_collect_single_reference() {
        let tokens = collect_file_references("look at @src/main.rs please");
        assert_eq!(tokens, vec!["src/main.rs"]);
    }
    #[test]
    fn test_collect_multiple_references() {
        let tokens = collect_file_references("check @foo.rs and @bar/baz.rs");
        assert_eq!(tokens, vec!["foo.rs", "bar/baz.rs"]);
    }

    #[test]
    fn test_collect_skips_email_addresses() {
        let tokens = collect_file_references("email foo@bar.com and also @src/main.rs");
        assert_eq!(tokens, vec!["src/main.rs"]);
    }

    #[test]
    fn test_collect_email_and_at_ref_with_multibyte() {
        let tokens = collect_file_references("連絡先 foo@bar.com と @src/main.rs を見て");
        assert_eq!(tokens, vec!["src/main.rs"]);
    }
    #[test]
    fn test_collect_reference_with_line_range() {
        let tokens = collect_file_references("see @lib.rs:10-20 for details");
        assert_eq!(tokens, vec!["lib.rs:10-20"]);
    }
    #[test]
    fn test_collect_no_references() {
        let tokens = collect_file_references("no file references here");
        assert!(tokens.is_empty());
    }
    #[test]
    fn test_collect_at_end_of_message() {
        let tokens = collect_file_references("check @README.md");
        assert_eq!(tokens, vec!["README.md"]);
    }
    #[test]
    fn test_collect_trailing_at_ignored() {
        let tokens = collect_file_references("trailing @");
        assert!(tokens.is_empty());
    }
    #[test]
    fn test_collect_at_with_space() {
        let tokens = collect_file_references("email me @ work");
        assert_eq!(tokens, vec!["work"]);
    }
    #[test]
    fn test_collect_adjacent_references() {
        let tokens = collect_file_references("@a.rs @b.rs");
        assert_eq!(tokens, vec!["a.rs", "b.rs"]);
    }
    fn make_link(meta: Option<serde_json::Value>) -> acp::ResourceLink {
        let mut link = acp::ResourceLink::new("test.rs", "file:///project/test.rs");
        if let Some(m) = meta.and_then(|v| v.as_object().cloned()) {
            link = link.meta(m);
        }
        link
    }
    #[test]
    fn test_parse_editor_meta_focused_with_cursor() {
        let link = make_link(Some(serde_json::json!({
            "source": "editor",
            "fileState": "focused",
            "cursor": { "line": 10, "column": 3 }
        })));
        let meta = parse_editor_meta(&link).expect("should parse");
        assert!(matches!(
            meta.file_state,
            FileState::Focused {
                cursor: CursorPosition {
                    line: 10,
                    column: 3
                }
            }
        ));
    }
    #[test]
    fn test_parse_editor_meta_focused_without_cursor_fails() {
        let link = make_link(Some(serde_json::json!({
            "source": "editor",
            "fileState": "focused"
        })));
        assert!(parse_editor_meta(&link).is_none());
    }
    #[test]
    fn test_parse_editor_meta_open() {
        let link = make_link(Some(serde_json::json!({
            "source": "editor",
            "fileState": "open"
        })));
        let meta = parse_editor_meta(&link).expect("should parse");
        assert!(matches!(meta.file_state, FileState::Open));
    }
    #[test]
    fn test_parse_editor_meta_non_editor_source_returns_none() {
        let link = make_link(Some(serde_json::json!({
            "source": "something_else",
            "fileState": "focused"
        })));
        assert!(parse_editor_meta(&link).is_none());
    }
    #[test]
    fn test_parse_editor_meta_no_meta_returns_none() {
        let link = make_link(None);
        assert!(parse_editor_meta(&link).is_none());
    }
    #[test]
    fn test_parse_editor_meta_unknown_file_state_returns_none() {
        let link = make_link(Some(serde_json::json!({
            "source": "editor",
            "fileState": "minimized"
        })));
        assert!(parse_editor_meta(&link).is_none());
    }
    #[test]
    fn test_grok_render_plain_message() {
        let result = render_grok("hello", vec![], vec![], &[], false);
        assert_eq!(result, "<user_query>\nhello\n</user_query>");
    }
    #[test]
    fn test_grok_render_with_attachments_uses_system_reminder_wrapper() {
        let result = render_grok(
            "check this",
            vec!["embedded content".into()],
            vec![],
            &[],
            false,
        );
        assert!(
            result.contains("<system-reminder>"),
            "expected system-reminder wrapper, got: {result}"
        );
        assert!(result.contains("<attached_files>"));
        assert!(result.contains("embedded content"));
        assert!(
            result.starts_with("<user_query>"),
            "Grok should start with <user_query>, got: {result}"
        );
    }
    #[test]
    fn test_grok_render_user_query_first() {
        let link = acp::ResourceLink::new("doc.md", "file:///doc.md")
            .title(Some("My Doc".into()))
            .size(Some(1024));
        let result = render_grok("hello", vec![], vec![], &[link], false);
        let uq_pos = result.find("<user_query>").unwrap();
        let rr_pos = result.find("Referenced resources:").unwrap();
        assert!(
            uq_pos < rr_pos,
            "Grok: <user_query> ({uq_pos}) should come before resource links ({rr_pos})\ngot: {result}"
        );
        assert!(result.contains("<system-reminder>"));
    }
    #[test]
    fn test_grok_render_resource_links_use_focused_files_format() {
        let links = vec![
            acp::ResourceLink::new("main.rs", "file:///project/src/main.rs").meta(
                serde_json::json!({ "source" : "editor", "fileState" : "focused",
            "cursor" : { "line" : 42, "column" : 10 } })
                .as_object()
                .cloned(),
            ),
            acp::ResourceLink::new("Cargo.toml", "file:///project/Cargo.toml").meta(
                serde_json::json!({ "source" : "editor", "fileState" : "open" })
                    .as_object()
                    .cloned(),
            ),
        ];
        let result = render_grok("hello", vec![], vec![], &links, false);
        assert!(result.contains("<system-reminder>"), "got: {result}");
        assert!(result.contains("<focused_files>"), "got: {result}");
        assert!(result.contains("<open_files>"), "got: {result}");
        assert!(
            !result.contains("<open_and_recently_viewed_files>"),
            "got: {result}"
        );
    }

    #[tokio::test]
    async fn test_parse_prompt_accepts_audio_and_embedded_media_blobs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let info = crate::session::info::Info {
            id: acp::SessionId::new("test-media-blobs"),
            cwd: dir.path().to_string_lossy().into_owned(),
        };
        let prompt = vec![
            acp::ContentBlock::Text(acp::TextContent::new("Analyze all attachments")),
            acp::ContentBlock::Audio(acp::AudioContent::new("AAAA", "audio/x-wav")),
            acp::ContentBlock::Resource(acp::EmbeddedResource::new(
                acp::EmbeddedResourceResource::BlobResourceContents(
                    acp::BlobResourceContents::new("BBBB", "file:///tmp/demo.mov")
                        .mime_type(Some("video/quicktime".to_owned())),
                ),
            )),
            acp::ContentBlock::Resource(acp::EmbeddedResource::new(
                acp::EmbeddedResourceResource::BlobResourceContents(
                    acp::BlobResourceContents::new("CCCC", "file:///tmp/spec.pdf"),
                ),
            )),
            acp::ContentBlock::Resource(acp::EmbeddedResource::new(
                acp::EmbeddedResourceResource::BlobResourceContents(
                    acp::BlobResourceContents::new("DDDD", "file:///tmp/pic.png")
                        .mime_type(Some("image/png".to_owned())),
                ),
            )),
        ];

        let parsed = parse_prompt(&prompt, dir.path().to_path_buf(), &info, false, false)
            .await
            .expect("audio and embedded media blobs should parse");

        assert_eq!(parsed.images.len(), 1);
        assert_eq!(parsed.images[0].mime_type, "image/png");
        assert_eq!(parsed.images[0].data, "DDDD");

        assert_eq!(
            parsed.files,
            vec![
                PromptFileAttachment {
                    filename: None,
                    mime_type: "audio/wav".to_owned(),
                    data: "AAAA".to_owned(),
                },
                PromptFileAttachment {
                    filename: Some("demo.mov".to_owned()),
                    mime_type: "video/mov".to_owned(),
                    data: "BBBB".to_owned(),
                },
                PromptFileAttachment {
                    filename: Some("spec.pdf".to_owned()),
                    mime_type: "application/pdf".to_owned(),
                    data: "CCCC".to_owned(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn test_parse_prompt_at_mentions_load_multimodal_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("clip.mp4"),
            [0x00, 0x00, 0x00, 0x18, b'f', b't', b'y', b'p', b'm', b'p', b'4', b'2'],
        )
        .expect("write mp4");
        std::fs::write(dir.path().join("memo.wav"), b"RIFF\x24\x00\x00\x00WAVEfmt ")
            .expect("write wav");
        std::fs::write(dir.path().join("spec.pdf"), b"%PDF-1.4\n%%EOF").expect("write pdf");
        std::fs::write(dir.path().join("report.docx"), b"PK\x03\x04fake-docx")
            .expect("write docx");
        std::fs::write(dir.path().join("table.csv"), "a,b\n1,2\n").expect("write csv");
        std::fs::write(
            dir.path().join("archive.zip"),
            [0x50, 0x4b, 0x03, 0x04, 0xff, 0x00, 0x00, 0x00],
        )
        .expect("write zip");

        let info = crate::session::info::Info {
            id: acp::SessionId::new("test-at-mentions"),
            cwd: dir.path().to_string_lossy().into_owned(),
        };
        let prompt = vec![acp::ContentBlock::Text(acp::TextContent::new(
            "Check @clip.mp4 @memo.wav @spec.pdf @report.docx @table.csv @archive.zip",
        ))];

        let parsed = parse_prompt(&prompt, dir.path().to_path_buf(), &info, false, false)
            .await
            .expect("at-mentions should parse");

        assert!(parsed.images.is_empty());
        let mime_pairs: Vec<(Option<&str>, &str)> = parsed
            .files
            .iter()
            .map(|f| (f.filename.as_deref(), f.mime_type.as_str()))
            .collect();
        assert_eq!(
            mime_pairs,
            vec![
                (Some("clip.mp4"), "video/mp4"),
                (Some("memo.wav"), "audio/wav"),
                (Some("spec.pdf"), "application/pdf"),
                (
                    Some("report.docx"),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            ]
        );
        assert!(parsed.context.contains(r#"type="media""#));
        assert!(parsed.context.contains("1→a,b"));
        assert!(!parsed.context.contains("archive.zip"));
    }

    #[test]
    fn test_backend_accepts_media_mime_isolates_providers() {
        use crate::sampling::ApiBackend;
        use xai_grok_sampling_types::ModelProvider;

        for backend in [ApiBackend::GeminiInteractions, ApiBackend::GoogleAiStudio] {
            assert!(backend_accepts_media_mime(
                ModelProvider::Gemini,
                backend,
                "video/mp4"
            ));
            assert!(backend_accepts_media_mime(
                ModelProvider::Gemini,
                backend,
                "audio/wav"
            ));
            assert!(backend_accepts_media_mime(
                ModelProvider::Gemini,
                backend,
                "application/pdf"
            ));
            assert!(backend_accepts_media_mime(
                ModelProvider::Gemini,
                backend,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            ));
        }

        assert!(backend_accepts_media_mime(
            ModelProvider::Codex,
            ApiBackend::Responses,
            "application/pdf"
        ));
        assert!(!backend_accepts_media_mime(
            ModelProvider::Codex,
            ApiBackend::Responses,
            "video/mp4"
        ));

        assert!(backend_accepts_media_mime(
            ModelProvider::OpenRouter,
            ApiBackend::ChatCompletions,
            "application/pdf"
        ));
        assert!(!backend_accepts_media_mime(
            ModelProvider::OpenRouter,
            ApiBackend::ChatCompletions,
            "audio/mpeg"
        ));

        assert!(!backend_accepts_media_mime(
            ModelProvider::Xai,
            ApiBackend::ChatCompletions,
            "application/pdf"
        ));
        assert!(!backend_accepts_media_mime(
            ModelProvider::Xai,
            ApiBackend::Messages,
            "application/pdf"
        ));
    }
}
