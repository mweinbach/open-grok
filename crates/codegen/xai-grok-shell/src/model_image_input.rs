//! Per-model image-input capability fallback.
//!
//! Live provider catalogs should advertise `input_modalities` / `accepts_images`
//! directly on [`crate::agent::config::ModelInfo`]. This module is the
//! slug-based fallback for offline/embedded catalogs and raw wire slugs:
//! - GLM-5 / 5.1 / 5.2 / 5.3 (non-flash, non-vision) are text-only; vision
//!   lives on `glm-5v*`, `glm-5.*v*`, `glm-5.*-vl*`, `glm-5.3-flash*`, and
//!   `glm-5.4*`.
//! - `deepseek-v4-pro` (direct & Fireworks), `deepseek-chat`, and
//!   `deepseek-reasoner` are text-only; `deepseek-flash` / `deepseek-v4-flash` /
//!   `deepseek-v4p1-flash*` are multimodal.

/// Model-facing error when a text-only model is given image input or tries
/// to read an image file.
pub(crate) const TEXT_ONLY_MODEL_IMAGE_ERROR: &str =
    "Error: this model is text-only and cannot accept image input.";

/// Whether `model` (catalog key or wire slug) accepts image / vision input.
///
/// Defaults to `true` for unknown slugs so existing vision-capable Grok and
/// Codex routes stay unchanged. Returns `false` for known text-only families
/// when catalog `input_modalities` / `accepts_images` metadata is absent.
pub(crate) fn model_accepts_images(model: &str) -> bool {
    !is_text_only_glm5_model(model) && !is_text_only_deepseek_model(model)
}

/// `true` for glm-5, glm-5.1, glm-5.2, glm-5.3 and their non-vision suffixes
/// (`-fast`, `-preview`, Fireworks `glm-5p2`, catalog keys such as
/// `zai:glm-5.2`). Vision variants (`glm-5v`, `glm-5.2v`, `glm-5.3-flash`,
/// `glm-5p3-flash`, `glm-5.4`) stay multimodal.
pub(crate) fn is_text_only_glm5_model(model: &str) -> bool {
    let slug = normalize_model_slug(model);
    !is_glm5_vision(&slug) && is_glm5_text_family(&slug)
}

/// `true` for text-only DeepSeek slugs (`deepseek-v4-pro`, `deepseek-chat`,
/// `deepseek-reasoner`). Multimodal Flash variants (`deepseek-flash`,
/// `deepseek-v4-flash`, `deepseek-v4p1-flash*`) return `false`.
pub(crate) fn is_text_only_deepseek_model(model: &str) -> bool {
    let slug = normalize_model_slug(model);
    slug == "deepseek-v4-pro"
        || slug.starts_with("deepseek-v4-pro-")
        || slug == "deepseek-chat"
        || slug.starts_with("deepseek-chat-")
        || slug == "deepseek-reasoner"
        || slug.starts_with("deepseek-reasoner-")
}

fn normalize_model_slug(model: &str) -> String {
    let lower = model.trim().to_ascii_lowercase();
    let slug = lower.rsplit(['/', ':']).next().unwrap_or(lower.as_str());
    // Fireworks routes glm-5.2 / 5.3 as `glm-5p2` / `glm-5p3-flash`.
    if let Some(rest) = slug.strip_prefix("glm-5p")
        && rest.starts_with(|c: char| c.is_ascii_digit())
    {
        return format!("glm-5.{rest}");
    }
    // Some aggregators spell `glm-5.3-flash` as `glm-5-3-flash`.
    if let Some(rest) = slug.strip_prefix("glm-5-")
        && let Some(digit) = rest.chars().next()
        && matches!(digit, '1' | '2' | '3' | '4')
        && rest
            .as_bytes()
            .get(1)
            .is_none_or(|b| matches!(b, b'-' | b'_' | b'v'))
    {
        return format!("glm-5.{rest}");
    }
    slug.to_owned()
}

fn is_glm5_vision(slug: &str) -> bool {
    let Some(rest) = slug.strip_prefix("glm-5") else {
        return false;
    };
    // GLM-5.3 Flash / FlashX variants are natively multimodal on Z AI and Fireworks.
    if let Some(after_53) = rest.strip_prefix(".3")
        && let Some(suffix) = after_53.strip_prefix(['-', '_'])
        && suffix.starts_with("flash")
    {
        return true;
    }
    let rest = rest
        .strip_prefix(['.', '-', '_'])
        .unwrap_or(rest)
        .trim_start_matches(|c: char| c.is_ascii_digit())
        .trim_start_matches(['.', '-', '_']);
    rest.starts_with('v') || rest.starts_with("vl") || rest.contains("vision")
}

fn is_glm5_text_family(slug: &str) -> bool {
    let Some(rest) = slug.strip_prefix("glm-5") else {
        return false;
    };
    if rest.is_empty() || rest.starts_with('-') || rest.starts_with('_') {
        return true;
    }
    let Some(after_dot) = rest.strip_prefix('.') else {
        return false;
    };
    after_dot.starts_with('1') || after_dot.starts_with('2') || after_dot.starts_with('3')
}

/// ACP `meta.acceptsImages` / `meta.inputModalities` for a catalog entry.
pub(crate) fn acp_accepts_images(catalog_key: &str, wire_model: &str) -> bool {
    model_accepts_images(catalog_key) && model_accepts_images(wire_model)
}

/// Tool-result text when a text-only model reads an image (or PDF-as-images).
pub(crate) fn text_only_image_read_error(path: &str) -> String {
    format!("{TEXT_ONLY_MODEL_IMAGE_ERROR} Image `{path}` was not attached.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_glm5_family_is_text_only() {
        for id in [
            "glm-5",
            "GLM-5",
            "glm-5-turbo",
            "glm-5.1",
            "glm-5.1-preview",
            "glm-5.2",
            "glm-5.2-fast",
            "glm-5.3",
            "glm-5.3-preview",
            "zai:glm-5.2",
            "zai:glm-5.3",
            "accounts/fireworks/models/glm-5p2",
            "accounts/fireworks/routers/glm-5p2-fast",
            "accounts/fireworks/models/glm-5p3",
            "accounts/fireworks/routers/glm-5p3-fast",
        ] {
            assert!(is_text_only_glm5_model(id), "{id} should be text-only");
            assert!(!model_accepts_images(id), "{id} must reject image input");
        }
    }

    #[test]
    fn named_deepseek_text_only_models_reject_images() {
        for id in [
            "deepseek-v4-pro",
            "deepseek:deepseek-v4-pro",
            "accounts/fireworks/models/deepseek-v4-pro",
            "deepseek-chat",
            "deepseek-reasoner",
        ] {
            assert!(
                is_text_only_deepseek_model(id),
                "{id} should be text-only DeepSeek"
            );
            assert!(!model_accepts_images(id), "{id} must reject image input");
        }
    }

    #[test]
    fn glm53_flash_glm54_deepseek_flash_and_vision_models_accept_images() {
        for id in [
            "glm-5v",
            "glm-5v-turbo",
            "glm-5.2v",
            "glm-5.2-vl",
            "glm-5.3-flash",
            "zai:glm-5.3-flash",
            "glm-5.3-flashx",
            "glm-5.3-flashx-legal",
            "glm-5-3-flash",
            "accounts/fireworks/models/glm-5p3-flash",
            "glm-5.4",
            "zai:glm-5.4",
            "glm-4.6",
            "glm-4.5v",
            "deepseek-flash",
            "deepseek:deepseek-flash",
            "deepseek-v4-flash",
            "accounts/fireworks/models/deepseek-v4p1-flash-1017",
            "grok-4.6",
            "gpt-5.4",
            "unknown",
        ] {
            assert!(
                !is_text_only_glm5_model(id),
                "{id} should not match the text-only GLM-5 family"
            );
            assert!(
                !is_text_only_deepseek_model(id),
                "{id} should not match text-only DeepSeek"
            );
            assert!(model_accepts_images(id), "{id} should accept images");
        }
    }

    #[test]
    fn acp_accepts_images_is_false_when_either_id_is_text_only() {
        assert!(!acp_accepts_images("zai:glm-5.2", "glm-5.2"));
        assert!(!acp_accepts_images(
            "glm-5.2",
            "accounts/fireworks/models/glm-5p2"
        ));
        assert!(!acp_accepts_images(
            "deepseek:deepseek-v4-pro",
            "deepseek-v4-pro"
        ));
        assert!(acp_accepts_images("zai:glm-5.3-flash", "glm-5.3-flash"));
        assert!(acp_accepts_images("grok-4.6", "grok-4.6"));
    }

    #[test]
    fn image_read_error_names_the_path() {
        let err = text_only_image_read_error("shot.png");
        assert!(err.contains("text-only"));
        assert!(err.contains("shot.png"));
    }
}
