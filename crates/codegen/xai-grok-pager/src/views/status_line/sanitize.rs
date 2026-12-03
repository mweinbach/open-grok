use std::borrow::Cow;
use std::sync::Arc;

use ansi_to_tui::IntoText;
use ratatui::text::{Line, Span};

use super::painted_width;

pub const MAX_STATUS_LINE_LINES: u16 = 5;

#[derive(Debug, Clone, PartialEq)]
pub struct SanitizedText {
    pub(super) lines: Vec<Line<'static>>,
    pub(super) links: Vec<CommandLink>,
}

const MAX_SANITIZED_CHARS: usize = 1024;

impl SanitizedText {
    #[must_use]
    pub fn new(text: &str) -> Self {
        let expanded = xai_grok_pager_render::appearance::expand_tabs(text);
        let (clean, mut links) = extract_osc8_links(&clamp_lines(&expanded));
        let mut lines = match clean.as_str().into_text() {
            Ok(parsed) if !parsed.lines.is_empty() => parsed.lines,
            _ => vec![Line::from(Span::raw(strip_unsafe_chars(&clean)))],
        };
        for line in &mut lines {
            for span in &mut line.spans {
                if span.content.chars().any(is_disallowed_cell_char) {
                    span.content = Cow::Owned(strip_unsafe_chars(span.content.as_ref()));
                }
            }
        }
        lines.truncate(MAX_STATUS_LINE_LINES as usize);
        links.retain(|link| usize::from(link.line) < lines.len());
        Self { lines, links }
    }

    pub(super) fn line_count(&self) -> u16 {
        self.lines.len().max(1) as u16
    }
}

/// Bidi directional override, embedding, and isolate format characters that can
/// visually spoof terminal status text.
pub(super) fn is_disallowed_bidi(c: char) -> bool {
    matches!(
        c,
        '\u{061C}' // ARABIC LETTER MARK
            | '\u{200E}'..='\u{200F}' // LRM, RLM
            | '\u{202A}'..='\u{202E}' // LRE, RLE, PDF, LRO, RLO
            | '\u{2066}'..='\u{2069}' // LRI, RLI, FSI, PDI
    )
}

/// Characters that must never reach a rendered status-line buffer cell: C0/C1
/// controls (including `\x1b`, `\r`, `\x07`, `\u{009B}`, `\u{009D}`), DEL, and
/// Unicode Bidi overrides/isolates.
pub(super) fn is_disallowed_cell_char(c: char) -> bool {
    c.is_control() || is_disallowed_bidi(c)
}

pub(super) fn strip_unsafe_chars(text: &str) -> String {
    text.chars()
        .filter(|&c| !is_disallowed_cell_char(c))
        .collect()
}

fn clamp_lines(text: &str) -> Cow<'_, str> {
    if text.len() <= MAX_SANITIZED_CHARS {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len().min(MAX_SANITIZED_CHARS * 8));
    for (index, line) in text
        .split('\n')
        .take(MAX_STATUS_LINE_LINES as usize)
        .enumerate()
    {
        if index > 0 {
            out.push('\n');
        }
        match line.char_indices().nth(MAX_SANITIZED_CHARS) {
            Some((cut, _)) => out.push_str(&line[..cut]),
            None => out.push_str(line),
        }
    }
    Cow::Owned(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CommandLink {
    pub(super) line: u16,
    pub(super) col_start: u16,
    pub(super) col_end: u16,
    pub(super) url: Arc<str>,
}

struct OpenLink {
    line: u16,
    byte_start: usize,
    url: Arc<str>,
}

fn extract_osc8_links(text: &str) -> (String, Vec<CommandLink>) {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut visible = String::with_capacity(text.len());
    let mut links: Vec<CommandLink> = Vec::new();
    let mut open: Option<OpenLink> = None;
    let mut line: u16 = 0;
    let mut line_start = 0usize;
    let mut i = 0;

    let close_link = |visible: &str,
                      links: &mut Vec<CommandLink>,
                      open: &mut Option<OpenLink>,
                      line_start: usize,
                      line: u16| {
        let Some(link) = open.take() else { return };
        debug_assert_eq!(link.line, line, "a link outlived the line it opened on");
        let columns = |text: &str| u16::try_from(painted_width(text)).unwrap_or(u16::MAX);
        let col_start = columns(&visible[line_start..link.byte_start]);
        let col_end = columns(&visible[line_start..]);
        if col_end > col_start {
            links.push(CommandLink {
                line: link.line,
                col_start,
                col_end,
                url: link.url,
            });
        }
    };

    while i < chars.len() {
        let c = chars[i];
        if c == '\x1b' {
            match chars.get(i + 1).copied() {
                Some(']') => {
                    let (body_end, next_i) = string_sequence(&chars, i + 2);
                    let body: String = chars[i + 2..body_end].iter().collect();
                    if let Some(rest) = body.strip_prefix("8;") {
                        let uri = rest.split_once(';').map(|(_, u)| u).unwrap_or("");
                        close_link(&visible, &mut links, &mut open, line_start, line);
                        if let Some(url) = safe_link_target(uri) {
                            open = Some(OpenLink {
                                line,
                                byte_start: visible.len(),
                                url,
                            });
                        }
                    }
                    i = next_i;
                }
                Some('[') => {
                    let mut j = i + 2;
                    let mut final_byte = None;
                    let mut valid_sgr_params = true;
                    while j < chars.len() {
                        let cc = chars[j];
                        if cc == '\n' {
                            break;
                        }
                        if cc == '\x1b' {
                            // Embedded ESC aborts this malformed CSI; leave `j`
                            // pointing at ESC so the next loop iteration parses
                            // it rather than smuggling it into SGR output.
                            valid_sgr_params = false;
                            break;
                        }
                        j += 1;
                        if matches!(cc, '\u{40}'..='\u{7e}') {
                            final_byte = Some(cc);
                            break;
                        }
                        // Valid SGR parameter bytes are strictly ASCII digits,
                        // `;`, and `:` (colon subparameters for truecolor/underline).
                        if !matches!(cc, '0'..='9' | ';' | ':') {
                            valid_sgr_params = false;
                        }
                    }
                    if final_byte == Some('m') && valid_sgr_params {
                        out.extend(&chars[i..j]);
                    }
                    i = j;
                }
                Some('P' | 'X' | '^' | '_') => i = string_sequence(&chars, i + 2).1,
                _ => {
                    let mut j = i + 1;
                    while j < chars.len() && matches!(chars[j], '\u{20}'..='\u{2f}') {
                        j += 1;
                    }
                    if j < chars.len() && matches!(chars[j], '\u{30}'..='\u{7e}') {
                        j += 1;
                    }
                    i = j;
                }
            }
            continue;
        }
        // 8-bit C1 CSI (`U+009B`): consume and drop the entire CSI sequence so
        // it cannot smuggle terminal commands or leave stray parameter bytes.
        if c == '\u{009b}' {
            let mut j = i + 1;
            while j < chars.len() {
                let cc = chars[j];
                if cc == '\n' || cc == '\x1b' {
                    break;
                }
                j += 1;
                if matches!(cc, '\u{40}'..='\u{7e}') {
                    break;
                }
            }
            i = j;
            continue;
        }
        // 8-bit C1 string sequences: DCS (`U+0090`), SOS (`U+0098`),
        // OSC (`U+009D`), PM (`U+009E`), APC (`U+009F`).
        if matches!(
            c,
            '\u{0090}' | '\u{0098}' | '\u{009d}' | '\u{009e}' | '\u{009f}'
        ) {
            i = string_sequence(&chars, i + 1).1;
            continue;
        }
        if c == '\n' {
            close_link(&visible, &mut links, &mut open, line_start, line);
            out.push('\n');
            visible.push('\n');
            line = line.saturating_add(1);
            line_start = visible.len();
            i += 1;
            continue;
        }
        if is_disallowed_cell_char(c) {
            i += 1;
            continue;
        }
        out.push(c);
        visible.push(c);
        i += 1;
    }
    close_link(&visible, &mut links, &mut open, line_start, line);
    (out, links)
}

fn safe_link_target(uri: &str) -> Option<Arc<str>> {
    let uri = uri.trim();
    if uri.is_empty() || uri.contains(char::is_whitespace) || uri.contains(char::is_control) {
        return None;
    }
    if !crate::app::link_opener::is_safe_to_open(
        uri,
        crate::terminal::hyperlinks::SchemeFilter::Standard,
    ) {
        return None;
    }
    let web = uri.split_once("://").is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    });
    if web && !url::Url::parse(uri).is_ok_and(|parsed| parsed.host_str().is_some()) {
        return None;
    }
    Some(Arc::from(uri))
}

fn string_sequence(chars: &[char], start: usize) -> (usize, usize) {
    let mut i = start;
    while i < chars.len() {
        match chars[i] {
            '\x07' | '\u{009c}' => return (i, i + 1),
            '\x1b' if chars.get(i + 1) == Some(&'\\') => return (i, i + 2),
            '\n' => return (i, i),
            _ => i += 1,
        }
    }
    (chars.len(), chars.len())
}

#[cfg(test)]
#[path = "sanitize_tests.rs"]
mod tests;
