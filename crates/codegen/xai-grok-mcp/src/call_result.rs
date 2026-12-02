//! Model-visible text for an MCP `tools/call` result.

use xai_grok_tools::types::output::MCPOutput;
use xai_tool_runtime::render_structured_content;

/// Hard upper bound on assembled MCP `tools/call` output in bytes so an
/// adversarial or buggy server cannot exhaust client memory before downstream
/// inline-truncation / spill-to-disk runs.
pub const MAX_MCP_CALL_RESULT_BYTES: usize = 16 * 1024 * 1024;

/// Error results keep only their text blocks; both branches get [`render_structured_content`].
pub(crate) fn mcp_output_from_call_result(
    tool: String,
    server: String,
    call_result: rmcp::model::CallToolResult,
    expose_base64: bool,
) -> MCPOutput {
    mcp_output_from_call_result_with_cap(
        tool,
        server,
        call_result,
        expose_base64,
        MAX_MCP_CALL_RESULT_BYTES,
    )
}

fn push_capped(out: &mut String, part: &str, max_bytes: usize) -> bool {
    if !out.is_empty() {
        if out.len() >= max_bytes {
            return false;
        }
        out.push('\n');
    }
    let remaining = max_bytes.saturating_sub(out.len());
    if part.len() <= remaining {
        out.push_str(part);
        true
    } else {
        let mut end = remaining;
        while end > 0 && !part.is_char_boundary(end) {
            end -= 1;
        }
        out.push_str(&part[..end]);
        false
    }
}

pub(crate) fn mcp_output_from_call_result_with_cap(
    tool: String,
    server: String,
    call_result: rmcp::model::CallToolResult,
    expose_base64: bool,
    max_bytes: usize,
) -> MCPOutput {
    let is_error = call_result.is_error.unwrap_or(false);
    let mut parts: Vec<String> = Vec::new();
    let mut text = String::new();
    let mut truncated = false;

    for block in call_result.content {
        let rendered = match block {
            rmcp::model::ContentBlock::Text(t) => Some(t.text),
            _ if is_error => None,
            rmcp::model::ContentBlock::Image(img) => {
                Some(format_mcp_image(&img.mime_type, &img.data, expose_base64))
            }
            rmcp::model::ContentBlock::Resource(r) => match &r.resource {
                rmcp::model::ResourceContents::BlobResourceContents {
                    mime_type: Some(mime),
                    blob,
                    ..
                } if mime.starts_with("image/") => {
                    Some(format_mcp_image(mime, blob, expose_base64))
                }
                _ => serde_json::to_string(&r).ok(),
            },
            _ => None,
        };
        if let Some(part) = rendered {
            let fits = push_capped(&mut text, &part, max_bytes);
            if fits {
                parts.push(part);
            } else {
                truncated = true;
                break;
            }
        }
    }

    if !truncated {
        for extra in render_structured_content(
            call_result.structured_content.as_ref(),
            parts.iter().map(String::as_str),
        ) {
            if !push_capped(&mut text, &extra, max_bytes) {
                truncated = true;
                break;
            }
        }
    }

    if truncated {
        text.push_str(&format!(
            "\n[... MCP tool result truncated at {max_bytes} bytes ...]"
        ));
    }

    if is_error {
        MCPOutput::errored(tool, server, text)
    } else {
        MCPOutput::okay_output(tool, server, text)
    }
}

/// The wrapper has no `data:image/` prefix, so the image-extraction regex skips it.
pub(crate) fn format_mcp_image(mime: &str, base64_data: &str, expose_base64: bool) -> String {
    if expose_base64 {
        format!(
            "data:{mime};base64,{base64_data}\n\
             <mcp_image_base64 mime=\"{mime}\">\n\
             {base64_data}\n\
             </mcp_image_base64>"
        )
    } else {
        format!("data:{mime};base64,{base64_data}")
    }
}

#[cfg(test)]
#[path = "call_result_tests.rs"]
mod tests;
