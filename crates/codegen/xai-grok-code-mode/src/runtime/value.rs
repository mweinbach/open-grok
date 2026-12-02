use psychoscript::HostValue;
use serde_json::Value as JsonValue;

use xai_grok_code_mode_protocol::DEFAULT_IMAGE_DETAIL;
use xai_grok_code_mode_protocol::FunctionCallOutputContentItem;
use xai_grok_code_mode_protocol::ImageDetail;

const IMAGE_HELPER_EXPECTS_MESSAGE: &str = "image expects a non-empty image URL string, an object with image_url and optional detail, or a raw MCP image block";
const REMOTE_IMAGE_URL_ERROR: &str = "Tool call failed: remote image URLs are not supported in tool outputs. Pass a base64 data URI instead";
/// Ported from codex-rs code-mode: non-data schemes (file paths, bare strings)
/// must fail at the JS helper so they never reach the Responses wire as
/// `input_image.image_url`.
const INVALID_IMAGE_URL_ERROR: &str =
    "Tool call failed: invalid image output. Pass a base64 data URI instead";
const CODEX_IMAGE_DETAIL_META_KEY: &str = "codex/imageDetail";

pub(super) fn normalize_output_image(
    value: &HostValue,
    detail_override: Option<String>,
) -> Result<FunctionCallOutputContentItem, String> {
    let (image_url, detail) = match value {
        HostValue::String(url) => (url.to_string_lossy().into_owned(), None),
        HostValue::Object(_) => {
            if let Some(image) = parse_non_mcp_output_image(value)? {
                image
            } else {
                parse_mcp_output_image(value)?
            }
        }
        _ => return Err(IMAGE_HELPER_EXPECTS_MESSAGE.to_string()),
    };

    if image_url.is_empty() {
        return Err(IMAGE_HELPER_EXPECTS_MESSAGE.to_string());
    }
    // Match codex-rs: only `data:` URLs are valid tool-output images.
    // Remote http(s) get a specific error; everything else (file paths,
    // bare strings, other schemes) is rejected as invalid image output.
    let Some((scheme, _)) = image_url.split_once(':') else {
        return Err(INVALID_IMAGE_URL_ERROR.to_string());
    };
    if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
        return Err(REMOTE_IMAGE_URL_ERROR.to_string());
    }
    if !scheme.eq_ignore_ascii_case("data") {
        return Err(INVALID_IMAGE_URL_ERROR.to_string());
    }

    let detail = detail_override.or(detail);
    let detail = match detail {
        Some(detail) => {
            let normalized = detail.to_ascii_lowercase();
            Some(match normalized.as_str() {
                "auto" => ImageDetail::Auto,
                "low" => ImageDetail::Low,
                "high" => ImageDetail::High,
                "original" => ImageDetail::Original,
                _ => {
                    return Err(
                        "image detail must be one of: auto, low, high, original".to_string()
                    );
                }
            })
        }
        None => Some(DEFAULT_IMAGE_DETAIL),
    };

    Ok(FunctionCallOutputContentItem::InputImage { image_url, detail })
}

pub(super) fn generated_image_output_hint(value: &HostValue) -> Result<Option<String>, String> {
    if !matches!(value, HostValue::Object(_)) {
        return Err("generatedImage expects an image generation result object".to_string());
    }
    match value.get("output_hint") {
        None | Some(HostValue::Undefined) => Ok(None),
        Some(HostValue::String(text)) => Ok(Some(text.to_string_lossy().into_owned())),
        Some(_) => Err("generatedImage output_hint must be a string when provided".to_string()),
    }
}

pub(super) fn parse_image_detail_arg(value: Option<&HostValue>) -> Result<Option<String>, String> {
    match value {
        None | Some(HostValue::Null) | Some(HostValue::Undefined) => Ok(None),
        Some(HostValue::String(detail)) => Ok(Some(detail.to_string_lossy().into_owned())),
        Some(_) => Err("image detail must be a string when provided".to_string()),
    }
}

fn parse_non_mcp_output_image(
    value: &HostValue,
) -> Result<Option<(String, Option<String>)>, String> {
    let Some(image_url) = value.get("image_url") else {
        return Ok(None);
    };
    if matches!(image_url, HostValue::Undefined) {
        return Ok(None);
    }
    let HostValue::String(url) = image_url else {
        return Err(IMAGE_HELPER_EXPECTS_MESSAGE.to_string());
    };
    let detail = parse_image_detail_arg(value.get("detail"))?;
    Ok(Some((url.to_string_lossy().into_owned(), detail)))
}

fn parse_mcp_output_image(value: &HostValue) -> Result<(String, Option<String>), String> {
    let Some(JsonValue::Object(result)) = value.to_json() else {
        return Err(IMAGE_HELPER_EXPECTS_MESSAGE.to_string());
    };
    let Some(item_type) = result.get("type").and_then(JsonValue::as_str) else {
        return Err(IMAGE_HELPER_EXPECTS_MESSAGE.to_string());
    };
    if item_type != "image" {
        return Err(format!(
            "image only accepts MCP image blocks, got \"{item_type}\""
        ));
    }
    let data = result
        .get("data")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "image expected MCP image data".to_string())?;
    if data.is_empty() {
        return Err("image expected MCP image data".to_string());
    }

    let image_url = if data.to_ascii_lowercase().starts_with("data:") {
        data.to_string()
    } else {
        let mime_type = result
            .get("mimeType")
            .or_else(|| result.get("mime_type"))
            .and_then(JsonValue::as_str)
            .filter(|mime_type| !mime_type.is_empty())
            .unwrap_or("application/octet-stream");
        format!("data:{mime_type};base64,{data}")
    };
    let detail = result
        .get("_meta")
        .and_then(JsonValue::as_object)
        .and_then(|meta| meta.get(CODEX_IMAGE_DETAIL_META_KEY))
        .and_then(JsonValue::as_str)
        .filter(|detail| matches!(*detail, "auto" | "low" | "high" | "original"))
        .map(str::to_string);
    Ok((image_url, detail))
}
