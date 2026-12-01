//! Provider-isolated Z AI model discovery.
//!
//! Z AI exposes an OpenAI-compatible Chat Completions API (GLM models). The
//! default base URL targets the GLM Coding Plan endpoint; a standard API
//! endpoint and any other host may be selected via the
//! `OPENGROK_ZAI_API_BASE_URL` environment variable.
//!
//! The `/models` response is authoritative when available, so a successful
//! query replaces the catalog with only the ids Z AI returned. When `/models`
//! is unreachable or returns nothing, a curated static fallback list bound to
//! the active credential keeps the model picker populated.

use crate::agent::config::{EnvKeys, ModelEntry, ModelInfo};
use anyhow::{Context, anyhow};
use indexmap::IndexMap;
use serde::Deserialize;
use std::num::NonZeroU64;
use std::time::Duration;
use url::Url;
use xai_grok_sampling_types::{
    ApiBackend, ModelProvider, ReasoningEffort, ReasoningEffortOption, ToolMode,
};

/// Default base URL: the GLM Coding Plan OpenAI-compatible endpoint.
pub const ZAI_API_BASE_URL: &str = "https://api.z.ai/api/coding/paas/v4";
pub const ZAI_API_BASE_URL_ENV: &str = "OPENGROK_ZAI_API_BASE_URL";
pub const ZAI_API_KEY_ENV: &str = "ZAI_API_KEY";
const ZAI_MODELS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Curated fallback model ids used when `/models` fails or returns nothing.
/// Kept current with Z AI's published GLM model lineup; the dynamic catalog
/// overrides this once a query succeeds.
const FALLBACK_MODEL_IDS: &[&str] = &[
    "glm-5.4",
    "glm-5.3",
    "glm-5.3-flash",
    "glm-5.3-flashx",
    "glm-5.2",
    "glm-5v-turbo",
    "glm-5-turbo",
    "glm-5.1",
    "glm-5",
    "glm-4.7",
    "glm-4.6",
    "glm-4.5",
    "glm-4-32b-0414-128k",
];

/// Distinct Z AI thinking / `reasoning_effort` profiles by GLM model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZaiReasoningProfile {
    /// GLM-5.3, GLM-5.3-Flash/FlashX, GLM-5.4 (and future GLM-5.5+/GLM-6+):
    /// forced thinking (`disabled` returns HTTP 400); Standard API accepts
    /// strictly `low`, `high`, `max` (never `medium`), default `max`.
    ForcedThreeTier,
    /// GLM-5.2: toggleable thinking + `reasoning_effort` (`none` disables
    /// thinking; `high` / `max` drive effort), default `high`.
    ToggleableWithEffort,
    /// Pre-GLM-5.2 thinking models (`glm-5.1`, `glm-5`, `glm-5-turbo`,
    /// `glm-5v-turbo`, `glm-4.7*`, `glm-4.6*`, `glm-4.5*`): binary thinking
    /// toggle (`none` → `thinking.type: "disabled"`, `high` → `thinking.type:
    /// "enabled"` with `clear_thinking: false`; `reasoning_effort` omitted).
    ToggleableBinary,
    /// Non-thinking models (`glm-4-32b*`, `glm-ocr`, unknown non-GLM).
    None,
}

pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    // The Coding Plan (`/api/coding/paas/v4`), standard API (`/api/paas/v4`),
    // Responses (`/api/v1`), and Anthropic-compatible (`/api/anthropic`)
    // endpoints all live on api.z.ai; reject embedded credentials and foreign hosts.
    url.scheme() == "https"
        && url.username().is_empty()
        && url.password().is_none()
        && url.host_str() == Some("api.z.ai")
}

pub fn api_base_url() -> String {
    std::env::var(ZAI_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| ZAI_API_BASE_URL.to_owned())
}

fn environment_api_key() -> Option<String> {
    std::env::var(ZAI_API_KEY_ENV)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

pub fn environment_api_key_is_configured() -> bool {
    environment_api_key().is_some()
}

fn stored_api_key() -> Option<String> {
    crate::auth::read_provider_api_key(&crate::util::grok_home::grok_home(), ModelProvider::Zai)
}

fn select_api_key(
    base_url: &str,
    environment_key: Option<String>,
    stored_key: Option<String>,
) -> Option<String> {
    environment_key.or_else(|| {
        is_trusted_api_base_url(base_url)
            .then_some(stored_key)
            .flatten()
    })
}

fn api_key_for_base_url(base_url: &str) -> Option<String> {
    select_api_key(base_url, environment_api_key(), stored_api_key())
}

fn credential_fingerprint(api_key: &str) -> String {
    blake3::hash(api_key.as_bytes()).to_hex().to_string()
}

fn normalize_glm_slug(model_id: &str) -> String {
    let lower = model_id.trim().to_ascii_lowercase();
    let slug = lower.rsplit(['/', ':']).next().unwrap_or(lower.as_str());
    if let Some(rest) = slug.strip_prefix("glm-5p")
        && rest.starts_with(|c: char| c.is_ascii_digit())
    {
        return format!("glm-5.{rest}");
    }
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

fn parse_glm5_minor(slug: &str) -> Option<u32> {
    let after_dot = slug.strip_prefix("glm-5.")?;
    let digits_len = after_dot
        .bytes()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if digits_len == 0 {
        return None;
    }
    after_dot[..digits_len].parse::<u32>().ok()
}

fn is_glm6_plus(slug: &str) -> bool {
    let Some(rest) = slug.strip_prefix("glm-") else {
        return false;
    };
    let digits_len = rest
        .bytes()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if digits_len == 0 {
        return false;
    }
    rest[..digits_len]
        .parse::<u32>()
        .is_ok_and(|major| major >= 6)
}

fn reasoning_profile_for_model(model_id: &str) -> ZaiReasoningProfile {
    let slug = normalize_glm_slug(model_id);
    if is_glm6_plus(&slug) {
        return ZaiReasoningProfile::ForcedThreeTier;
    }
    if let Some(minor) = parse_glm5_minor(&slug) {
        return if minor >= 3 {
            ZaiReasoningProfile::ForcedThreeTier
        } else if minor == 2 {
            ZaiReasoningProfile::ToggleableWithEffort
        } else {
            ZaiReasoningProfile::ToggleableBinary
        };
    }
    if slug == "glm-5"
        || slug.starts_with("glm-5-")
        || slug.starts_with("glm-5_")
        || slug.starts_with("glm-5v")
        || slug.starts_with("glm-4.7")
        || slug.starts_with("glm-4.6")
        || slug.starts_with("glm-4.5")
    {
        return ZaiReasoningProfile::ToggleableBinary;
    }
    ZaiReasoningProfile::None
}

/// Curated context window and optional max output. Prefix-matched
/// (case-insensitive), most-specific first. `/models` does not currently
/// return limits; these values come from Z.AI's published GLM docs.
fn curated_limits(model_id: &str) -> (u64, Option<u32>) {
    let slug = normalize_glm_slug(model_id);
    if is_glm6_plus(&slug) || parse_glm5_minor(&slug).is_some_and(|minor| minor >= 2) {
        return (1_000_000, Some(131_072));
    }
    if slug == "glm-5"
        || slug.starts_with("glm-5-")
        || slug.starts_with("glm-5_")
        || slug.starts_with("glm-5v")
        || slug.starts_with("glm-5.")
        || slug.starts_with("glm-4.7")
    {
        return (200_000, Some(131_072));
    }
    if slug.starts_with("glm-4.6v") {
        return (128_000, None);
    }
    if slug.starts_with("glm-4.6") {
        return (200_000, Some(131_072));
    }
    if slug.starts_with("glm-4.5v") {
        return (64_000, Some(16_384));
    }
    if slug.starts_with("glm-4.5") {
        return (128_000, Some(98_304));
    }
    if slug.starts_with("glm-4-32b") {
        return (128_000, Some(16_384));
    }
    if slug.contains("128k") {
        return (128_000, None);
    }
    (200_000, None)
}

fn is_known_multimodal_glm(slug: &str) -> bool {
    if !slug.starts_with("glm-") {
        return false;
    }
    if slug == "glm-5.4" || slug.starts_with("glm-5.4-") || slug.starts_with("glm-5.4_") {
        return true;
    }
    if let Some(after_53) = slug.strip_prefix("glm-5.3")
        && let Some(suffix) = after_53.strip_prefix(['-', '_'])
        && suffix.starts_with("flash")
    {
        return true;
    }
    if let Some(rest) = slug.strip_prefix("glm-5") {
        let rest = rest
            .strip_prefix(['.', '-', '_'])
            .unwrap_or(rest)
            .trim_start_matches(|c: char| c.is_ascii_digit())
            .trim_start_matches(['.', '-', '_']);
        if rest.starts_with('v') || rest.starts_with("vl") || rest.contains("vision") {
            return true;
        }
    }
    slug.starts_with("glm-4.6v")
        || slug.starts_with("glm-4.5v")
        || slug.starts_with("glm-4.7v")
        || slug.starts_with("glm-4v")
        || slug == "glm-ocr"
        || slug.starts_with("glm-ocr-")
        || slug.contains("-vl")
        || slug.contains("vision")
}

fn is_known_text_only_glm(slug: &str) -> bool {
    if is_known_multimodal_glm(slug) {
        return false;
    }
    if slug == "glm-5" || slug.starts_with("glm-5-") || slug.starts_with("glm-5_") {
        return true;
    }
    if let Some(minor) = parse_glm5_minor(slug)
        && matches!(minor, 1..=3)
    {
        return true;
    }
    slug.starts_with("glm-4.7")
        || slug.starts_with("glm-4.6")
        || slug.starts_with("glm-4.5")
        || slug.starts_with("glm-4-32b")
}

fn resolve_input_modalities(
    model_id: &str,
    wire_modalities: Option<&[String]>,
) -> (Vec<String>, Option<bool>) {
    if let Some(raw) = wire_modalities {
        let mut normalized = Vec::new();
        for item in raw {
            let modality = item.trim().to_ascii_lowercase();
            if !modality.is_empty() && !normalized.contains(&modality) {
                normalized.push(modality);
            }
        }
        if !normalized.is_empty() {
            let accepts_images = normalized.iter().any(|m| m == "image");
            return (normalized, Some(accepts_images));
        }
    }

    let slug = normalize_glm_slug(model_id);
    if is_known_multimodal_glm(&slug) {
        (vec!["text".to_owned(), "image".to_owned()], Some(true))
    } else if is_known_text_only_glm(&slug) {
        (vec!["text".to_owned()], Some(false))
    } else {
        (Vec::new(), None)
    }
}

fn first_positive_context(
    window: Option<u64>,
    length: Option<u64>,
    max_len: Option<u64>,
) -> Option<u64> {
    [window, length, max_len]
        .into_iter()
        .flatten()
        .find(|&value| value > 0)
}

fn assigned_context_window(model_id: &str, wire_context: Option<u64>) -> NonZeroU64 {
    let (curated, _) = curated_limits(model_id);
    NonZeroU64::new(wire_context.filter(|&value| value > 0).unwrap_or(curated))
        .unwrap_or_else(|| NonZeroU64::new(200_000).expect("non-zero Z AI fallback"))
}

fn log_catalog_refreshed(
    entries: &IndexMap<String, ModelEntry>,
    authoritative: bool,
    wire_context_present: bool,
) {
    let models: Vec<serde_json::Value> = entries
        .values()
        .map(|entry| {
            serde_json::json!({
                "id": entry.info.model,
                "context_window": entry.info.context_window.get(),
            })
        })
        .collect();
    crate::unified_log::info(
        "Z AI model catalog refreshed",
        None,
        Some(serde_json::json!({
            "count": entries.len(),
            "authoritative": authoritative,
            "wire_context_present": wire_context_present,
            "models": models,
        })),
    );
}

/// Authoritative effort menu for a GLM reasoning profile.
fn zai_reasoning_efforts(
    profile: ZaiReasoningProfile,
) -> (Vec<ReasoningEffortOption>, Option<ReasoningEffort>) {
    let (entries, default_effort): (&[(ReasoningEffort, &str, &str)], Option<ReasoningEffort>) =
        match profile {
            ZaiReasoningProfile::ForcedThreeTier => (
                &[
                    (
                        ReasoningEffort::Low,
                        "Low",
                        "Faster responses with lighter reasoning",
                    ),
                    (
                        ReasoningEffort::High,
                        "High",
                        "Balanced reasoning for everyday coding",
                    ),
                    (
                        ReasoningEffort::Max,
                        "Max",
                        "Maximum thinking depth for coding (Z AI default)",
                    ),
                ],
                Some(ReasoningEffort::Max),
            ),
            ZaiReasoningProfile::ToggleableWithEffort => (
                &[
                    (ReasoningEffort::None, "Off", "Disable extended thinking"),
                    (
                        ReasoningEffort::High,
                        "High",
                        "Balanced reasoning for everyday coding",
                    ),
                    (
                        ReasoningEffort::Max,
                        "Max",
                        "Maximum thinking depth for difficult tasks",
                    ),
                ],
                Some(ReasoningEffort::High),
            ),
            ZaiReasoningProfile::ToggleableBinary => (
                &[
                    (ReasoningEffort::None, "Off", "Disable extended thinking"),
                    (ReasoningEffort::High, "On", "Enable extended thinking"),
                ],
                Some(ReasoningEffort::High),
            ),
            ZaiReasoningProfile::None => (&[], None),
        };

    let options = entries
        .iter()
        .map(|&(value, label, description)| ReasoningEffortOption {
            id: value.as_str().to_owned(),
            value,
            label: label.to_owned(),
            description: Some(description.to_owned()),
            default: default_effort == Some(value),
        })
        .collect();
    (options, default_effort)
}

fn model_entry(model_id: &str, base_url: &str) -> ModelEntry {
    model_entry_with_wire(model_id, base_url, None, None, None)
}

fn model_entry_with_wire(
    model_id: &str,
    base_url: &str,
    wire_context: Option<u64>,
    wire_max_output: Option<u32>,
    wire_modalities: Option<&[String]>,
) -> ModelEntry {
    let key = format!("zai:{model_id}");
    let mut info = ModelInfo::fallback(&key);
    info.id = Some(key);
    info.model = model_id.to_owned();
    info.base_url = base_url.trim_end_matches('/').to_owned();
    info.name = Some(model_id.to_owned());
    info.api_backend = ApiBackend::ChatCompletions;
    info.provider = ModelProvider::Zai;
    info.tool_mode = Some(ToolMode::Direct);
    info.context_window = assigned_context_window(model_id, wire_context);
    let (_, curated_max_output) = curated_limits(model_id);
    info.max_completion_tokens = wire_max_output.or(curated_max_output);

    let (input_modalities, accepts_images) = resolve_input_modalities(model_id, wire_modalities);
    info.input_modalities = input_modalities.clone();
    info.accepts_images = accepts_images;
    info.supports_temperature = Some(true);
    info.wire_capabilities.supports_stream_options = Some(true);
    info.wire_capabilities.supports_temperature = Some(true);
    info.wire_capabilities.supports_structured_outputs = Some(false);
    info.wire_capabilities.input_modalities = input_modalities;

    let profile = reasoning_profile_for_model(model_id);
    let (efforts, default_effort) = zai_reasoning_efforts(profile);
    if !efforts.is_empty() {
        info.reasoning_efforts = efforts;
        info.supports_reasoning_effort = true;
        info.reasoning_effort = default_effort;
    } else {
        info.supports_reasoning_effort = false;
        info.reasoning_effort = None;
        info.reasoning_efforts.clear();
    }

    info.supports_backend_search = false;
    info.supports_standalone_web_search = Some(false);
    info.supported_in_api = true;
    ModelEntry {
        info,
        api_key: None,
        env_key: Some(EnvKeys::single(ZAI_API_KEY_ENV)),
        auth_provider: None,
        api_base_url: None,
    }
}

/// Curated fallback catalog used when `/models` is unavailable. Keeps the
/// picker populated with the published GLM lineup so users can select a model
/// before the first successful (or any) dynamic query.
fn fallback_entries(base_url: &str) -> IndexMap<String, ModelEntry> {
    FALLBACK_MODEL_IDS
        .iter()
        .map(|id| {
            let key = format!("zai:{id}");
            (key, model_entry(id, base_url))
        })
        .collect()
}

#[derive(Clone, Debug)]
pub(crate) struct ZaiModelsCatalog {
    entries: IndexMap<String, ModelEntry>,
    credential_fingerprint: String,
    authoritative: bool,
    /// True when at least one `/models` row carried a positive context field.
    wire_context_present: bool,
}

impl ZaiModelsCatalog {
    fn dynamic(entries: IndexMap<String, ModelEntry>, api_key: &str) -> Self {
        Self {
            entries,
            credential_fingerprint: credential_fingerprint(api_key),
            authoritative: true,
            wire_context_present: false,
        }
    }

    fn fallback_for_credential(base_url: &str, api_key: &str) -> Self {
        Self {
            entries: fallback_entries(base_url),
            credential_fingerprint: credential_fingerprint(api_key),
            authoritative: false,
            wire_context_present: false,
        }
    }

    #[cfg(test)]
    fn fallback(base_url: &str) -> Self {
        Self::fallback_for_credential(base_url, "test-fallback-key")
    }

    pub(crate) fn entries(&self) -> IndexMap<String, ModelEntry> {
        self.entries.clone()
    }

    pub(crate) fn is_authoritative(&self) -> bool {
        self.authoritative
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ZaiModelsClient {
    http: crate::lazy_http::LazyHttpClient,
    base_url: String,
}

impl ZaiModelsClient {
    pub(crate) fn new() -> Self {
        Self {
            http: crate::lazy_http::LazyHttpClient::new(),
            base_url: api_base_url(),
        }
    }

    #[cfg(test)]
    fn with_base_url(base_url: impl Into<String>) -> Self {
        Self {
            http: crate::lazy_http::LazyHttpClient::new(),
            base_url: base_url.into(),
        }
    }

    /// Query the dynamic `/models` endpoint. Returns `Ok(None)` when no API
    /// key is available. On a fetch/parse failure, falls back to the curated
    /// catalog bound to the active credential so the picker is never empty.
    pub(crate) async fn query(&self) -> anyhow::Result<Option<ZaiModelsCatalog>> {
        let Some(api_key) = api_key_for_base_url(&self.base_url) else {
            return Ok(None);
        };
        Ok(Some(self.query_with_fallback(&api_key).await))
    }

    /// Fetch the dynamic catalog with `api_key`, falling back to the curated
    /// catalog on any error so the model picker is never empty.
    async fn query_with_fallback(&self, api_key: &str) -> ZaiModelsCatalog {
        match self.query_with_key(api_key).await {
            Ok(catalog) => catalog,
            Err(error) => {
                tracing::warn!(
                    %error,
                    "Z AI models request failed; using curated fallback catalog"
                );
                crate::unified_log::warn(
                    "Z AI models request failed; using curated fallback catalog",
                    None,
                    Some(serde_json::json!({
                        "reason": "request_failed",
                        "error": error.to_string(),
                    })),
                );
                let catalog = ZaiModelsCatalog::fallback_for_credential(&self.base_url, api_key);
                log_catalog_refreshed(&catalog.entries, false, false);
                catalog
            }
        }
    }

    pub(crate) fn has_usable_api_key(&self) -> bool {
        api_key_for_base_url(&self.base_url).is_some()
    }

    fn catalog_matches_api_key(catalog: &ZaiModelsCatalog, api_key: Option<&str>) -> bool {
        api_key
            .map(credential_fingerprint)
            .is_some_and(|current| current == catalog.credential_fingerprint)
    }

    pub(crate) fn catalog_matches_current_credential(&self, catalog: &ZaiModelsCatalog) -> bool {
        let current = api_key_for_base_url(&self.base_url);
        Self::catalog_matches_api_key(catalog, current.as_deref())
    }

    async fn query_with_key(&self, api_key: &str) -> anyhow::Result<ZaiModelsCatalog> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let response = self
            .http
            .client()
            .get(&url)
            .timeout(ZAI_MODELS_REQUEST_TIMEOUT)
            .bearer_auth(api_key)
            .send()
            .await
            .with_context(|| format!("Z AI models request to {url} failed"))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "Z AI models request returned {status}: {}",
                safe_error_excerpt(&body, api_key)
            ));
        }
        let wire: ZaiModelsResponse = response
            .json()
            .await
            .context("Z AI models response was invalid")?;
        let catalog = self.catalog_from_wire(wire, api_key);
        if catalog.is_authoritative() {
            log_catalog_refreshed(&catalog.entries, true, catalog.wire_context_present);
        } else {
            crate::unified_log::info(
                "Z AI model catalog using curated fallback",
                None,
                Some(serde_json::json!({
                    "reason": "empty_wire_response",
                })),
            );
            log_catalog_refreshed(&catalog.entries, false, false);
        }
        Ok(catalog)
    }

    fn catalog_from_wire(&self, wire: ZaiModelsResponse, api_key: &str) -> ZaiModelsCatalog {
        let mut wire_context_present = false;
        let entries: IndexMap<String, ModelEntry> = wire
            .data
            .into_iter()
            .filter_map(|model| {
                let id = model.id.trim().to_owned();
                if id.is_empty() {
                    return None;
                }
                let wire_context = model.wire_context_window();
                if wire_context.is_some() {
                    wire_context_present = true;
                }
                let wire_max_output = model.wire_max_output_tokens();
                let key = format!("zai:{id}");
                Some((
                    key,
                    model_entry_with_wire(
                        &id,
                        &self.base_url,
                        wire_context,
                        wire_max_output,
                        model.input_modalities.as_deref(),
                    ),
                ))
            })
            .collect();
        if entries.is_empty() {
            // Treat an empty but well-formed response as "no listing"; bind
            // the curated fallback to `api_key` so refresh retains it.
            ZaiModelsCatalog::fallback_for_credential(&self.base_url, api_key)
        } else {
            let mut catalog = ZaiModelsCatalog::dynamic(entries, api_key);
            catalog.wire_context_present = wire_context_present;
            catalog
        }
    }
}

fn safe_error_excerpt(body: &str, api_key: &str) -> String {
    let sanitized = body
        .replace(api_key, "[REDACTED]")
        .replace(['\r', '\n'], " ");
    sanitized.chars().take(512).collect()
}

#[derive(Debug, Deserialize)]
struct ZaiModelsResponse {
    #[serde(default)]
    data: Vec<ZaiWireModel>,
}

#[derive(Debug, Deserialize)]
struct ZaiWireModel {
    id: String,
    #[serde(default)]
    context_window: Option<u64>,
    #[serde(default)]
    context_length: Option<u64>,
    #[serde(default)]
    max_model_len: Option<u64>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    input_modalities: Option<Vec<String>>,
}

impl ZaiWireModel {
    #[cfg(test)]
    fn from_id(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            context_window: None,
            context_length: None,
            max_model_len: None,
            max_output_tokens: None,
            max_completion_tokens: None,
            input_modalities: None,
        }
    }

    fn wire_context_window(&self) -> Option<u64> {
        first_positive_context(self.context_window, self.context_length, self.max_model_len)
    }

    fn wire_max_output_tokens(&self) -> Option<u32> {
        [self.max_output_tokens, self.max_completion_tokens]
            .into_iter()
            .flatten()
            .find(|&value| value > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::State, http::HeaderMap, routing::get};
    use std::sync::{Arc, Mutex};

    #[test]
    fn trusted_hosts_are_provider_scoped() {
        assert!(is_trusted_api_base_url(ZAI_API_BASE_URL));
        assert!(is_trusted_api_base_url(
            "https://api.z.ai/api/coding/paas/v4"
        ));
        assert!(is_trusted_api_base_url("https://api.z.ai/api/paas/v4"));
        assert!(is_trusted_api_base_url("https://api.z.ai/api/anthropic"));
        assert!(is_trusted_api_base_url(
            "https://api.z.ai/api/paas/v4/models"
        ));
        assert!(!is_trusted_api_base_url("http://api.z.ai/api/paas/v4"));
        assert!(!is_trusted_api_base_url(
            "https://user:pass@api.z.ai/api/paas/v4"
        ));
        assert!(!is_trusted_api_base_url("https://api.z.ai.example/v1"));
        assert!(!is_trusted_api_base_url("https://api.x.ai/v1"));
        assert!(!is_trusted_api_base_url("https://proxy.example/v1"));
    }

    #[test]
    fn stored_keys_never_leave_owned_hosts() {
        let stored = Some("zai-stored-secret".to_owned());
        assert_eq!(
            select_api_key(ZAI_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("zai-stored-secret")
        );
        assert_eq!(
            select_api_key("https://proxy.example/v1", None, stored).as_deref(),
            None
        );
        assert_eq!(
            select_api_key(
                "https://proxy.example/v1",
                Some("explicit-environment-secret".to_owned()),
                None,
            )
            .as_deref(),
            Some("explicit-environment-secret")
        );
    }

    #[test]
    fn wire_catalog_uses_only_returned_ids_and_chat_completions() {
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            ZaiModelsResponse {
                data: vec![
                    ZaiWireModel::from_id(" glm-5.4 "),
                    ZaiWireModel::from_id(""),
                    ZaiWireModel::from_id("glm-4.6"),
                ],
            },
            "catalog-key",
        );
        let entries = catalog.entries();
        assert_eq!(entries.len(), 2);
        assert!(catalog.is_authoritative());
        assert!(ZaiModelsClient::catalog_matches_api_key(
            &catalog,
            Some("catalog-key")
        ));
        for (key, entry) in entries {
            assert!(key.starts_with("zai:"));
            assert_eq!(entry.info.provider, ModelProvider::Zai);
            assert_eq!(entry.info.api_backend, ApiBackend::ChatCompletions);
            assert_eq!(entry.info.tool_mode, Some(ToolMode::Direct));
            assert_eq!(entry.info.supports_temperature, Some(true));
            assert_eq!(
                entry.info.wire_capabilities.supports_stream_options,
                Some(true)
            );
            assert_eq!(
                entry.info.wire_capabilities.supports_structured_outputs,
                Some(false)
            );
            assert!(!entry.info.supports_backend_search);
            assert_eq!(entry.info.supports_standalone_web_search, Some(false));
            assert_eq!(
                entry.env_key.as_ref().and_then(EnvKeys::primary),
                Some(ZAI_API_KEY_ENV)
            );
        }
    }

    #[test]
    fn curated_modalities_distinguish_multimodal_and_text_only_glm_models() {
        let catalog = ZaiModelsCatalog::fallback(ZAI_API_BASE_URL);
        let entries = catalog.entries();

        for text_only in [
            "zai:glm-5.3",
            "zai:glm-5.2",
            "zai:glm-5-turbo",
            "zai:glm-5.1",
            "zai:glm-5",
            "zai:glm-4.7",
            "zai:glm-4.6",
            "zai:glm-4.5",
            "zai:glm-4-32b-0414-128k",
        ] {
            let entry = &entries[text_only];
            assert_eq!(
                entry.info.accepts_images,
                Some(false),
                "{text_only} must advertise accepts_images = Some(false)"
            );
            assert_eq!(entry.info.input_modalities, vec!["text"], "{text_only}");
            assert_eq!(
                entry.info.wire_capabilities.input_modalities,
                vec!["text"],
                "{text_only}"
            );
            assert!(
                !entry.info.accepts_images(text_only),
                "{text_only} must reject images via ModelInfo::accepts_images"
            );
        }

        for multimodal in [
            "zai:glm-5.4",
            "zai:glm-5.3-flash",
            "zai:glm-5.3-flashx",
            "zai:glm-5v-turbo",
        ] {
            let entry = &entries[multimodal];
            assert_eq!(
                entry.info.accepts_images,
                Some(true),
                "{multimodal} must advertise accepts_images = Some(true)"
            );
            assert_eq!(
                entry.info.input_modalities,
                vec!["text", "image"],
                "{multimodal}"
            );
            assert!(
                entry.info.accepts_images(multimodal),
                "{multimodal} must accept images via ModelInfo::accepts_images"
            );
        }

        // Vision 4.x variants and legal flashx discovered dynamically via `/models`.
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let dynamic = client.catalog_from_wire(
            ZaiModelsResponse {
                data: vec![
                    ZaiWireModel::from_id("glm-5.3-flashx-legal"),
                    ZaiWireModel::from_id("glm-4.7-flash"),
                    ZaiWireModel::from_id("glm-4.6v"),
                    ZaiWireModel::from_id("glm-4.6v-flashx"),
                    ZaiWireModel::from_id("glm-4.5-air"),
                    ZaiWireModel::from_id("glm-4.5v"),
                    ZaiWireModel::from_id("glm-ocr"),
                    ZaiWireModel::from_id("mystery-model"),
                ],
            },
            "key",
        );
        let dyn_entries = dynamic.entries();
        for multimodal in [
            "zai:glm-5.3-flashx-legal",
            "zai:glm-4.6v",
            "zai:glm-4.6v-flashx",
            "zai:glm-4.5v",
            "zai:glm-ocr",
        ] {
            assert_eq!(
                dyn_entries[multimodal].info.accepts_images,
                Some(true),
                "{multimodal}"
            );
            assert_eq!(
                dyn_entries[multimodal].info.input_modalities,
                vec!["text", "image"],
                "{multimodal}"
            );
        }
        for text_only in ["zai:glm-4.7-flash", "zai:glm-4.5-air"] {
            assert_eq!(
                dyn_entries[text_only].info.accepts_images,
                Some(false),
                "{text_only}"
            );
            assert_eq!(
                dyn_entries[text_only].info.input_modalities,
                vec!["text"],
                "{text_only}"
            );
        }
        assert_eq!(dyn_entries["zai:mystery-model"].info.accepts_images, None);
        assert!(
            dyn_entries["zai:mystery-model"]
                .info
                .input_modalities
                .is_empty()
        );
    }

    #[test]
    fn per_family_reasoning_effort_menus_match_official_zai_contract() {
        let catalog = ZaiModelsCatalog::fallback(ZAI_API_BASE_URL);
        let entries = catalog.entries();

        // Forced-thinking GLM-5.4 / GLM-5.3 / GLM-5.3-Flash*: strictly
        // [Low, High, Max] (NO Medium, NO None), default Max.
        for key in [
            "zai:glm-5.4",
            "zai:glm-5.3",
            "zai:glm-5.3-flash",
            "zai:glm-5.3-flashx",
        ] {
            let entry = &entries[key];
            let efforts: Vec<ReasoningEffort> = entry
                .info
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect();
            assert_eq!(
                efforts,
                [
                    ReasoningEffort::Low,
                    ReasoningEffort::High,
                    ReasoningEffort::Max,
                ],
                "{key} must expose only low/high/max (never medium or none)"
            );
            assert_eq!(entry.info.reasoning_effort, Some(ReasoningEffort::Max));
            assert!(entry.info.supports_reasoning_effort);
        }

        // GLM-5.2: toggleable thinking + effort [None, High, Max], default High.
        let glm_5_2 = &entries["zai:glm-5.2"];
        let efforts_5_2: Vec<ReasoningEffort> = glm_5_2
            .info
            .reasoning_efforts
            .iter()
            .map(|option| option.value)
            .collect();
        assert_eq!(
            efforts_5_2,
            [
                ReasoningEffort::None,
                ReasoningEffort::High,
                ReasoningEffort::Max,
            ]
        );
        assert_eq!(glm_5_2.info.reasoning_effort, Some(ReasoningEffort::High));
        assert!(glm_5_2.info.supports_reasoning_effort);

        // Pre-GLM-5.2 thinking models: binary thinking toggle [None, High], default High.
        for key in [
            "zai:glm-5v-turbo",
            "zai:glm-5-turbo",
            "zai:glm-5.1",
            "zai:glm-5",
            "zai:glm-4.7",
            "zai:glm-4.6",
            "zai:glm-4.5",
        ] {
            let entry = &entries[key];
            let efforts: Vec<ReasoningEffort> = entry
                .info
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect();
            assert_eq!(
                efforts,
                [ReasoningEffort::None, ReasoningEffort::High],
                "{key} should expose binary off/on thinking toggle"
            );
            assert_eq!(entry.info.reasoning_effort, Some(ReasoningEffort::High));
            assert!(entry.info.supports_reasoning_effort);
        }

        // Non-thinking models (glm-4-32b-0414-128k) keep the gate off.
        let glm_4_32b = &entries["zai:glm-4-32b-0414-128k"];
        assert!(!glm_4_32b.info.supports_reasoning_effort);
        assert!(glm_4_32b.info.reasoning_efforts.is_empty());
        assert_eq!(glm_4_32b.info.reasoning_effort, None);
    }

    #[test]
    fn wire_catalog_marks_reasoning_for_known_models() {
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            ZaiModelsResponse {
                data: vec![
                    ZaiWireModel::from_id("glm-5.4"),
                    ZaiWireModel::from_id("glm-5.2"),
                    ZaiWireModel::from_id("glm-4.6"),
                    ZaiWireModel::from_id("glm-4-32b-0414-128k"),
                    ZaiWireModel::from_id("glm-ocr"),
                ],
            },
            "catalog-key",
        );
        let entries = catalog.entries();
        assert!(entries["zai:glm-5.4"].info.supports_reasoning_effort);
        assert!(entries["zai:glm-5.2"].info.supports_reasoning_effort);
        assert!(entries["zai:glm-4.6"].info.supports_reasoning_effort);
        for non_reasoning in ["zai:glm-4-32b-0414-128k", "zai:glm-ocr"] {
            let entry = &entries[non_reasoning];
            assert!(!entry.info.supports_reasoning_effort, "{non_reasoning}");
            assert!(entry.info.reasoning_efforts.is_empty(), "{non_reasoning}");
            assert_eq!(entry.info.reasoning_effort, None, "{non_reasoning}");
        }
    }

    #[test]
    fn empty_wire_response_falls_back_with_bound_credential_fingerprint() {
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog =
            client.catalog_from_wire(ZaiModelsResponse { data: Vec::new() }, "catalog-key");
        // Fallback is non-authoritative, populated, and bound to `catalog-key`
        // so `refresh_zai_models` retains it until a live query succeeds.
        assert!(!catalog.is_authoritative());
        assert!(!catalog.entries().is_empty());
        assert!(catalog.entries().contains_key("zai:glm-5.4"));
        assert!(catalog.entries().contains_key("zai:glm-5.3-flash"));
        assert!(ZaiModelsClient::catalog_matches_api_key(
            &catalog,
            Some("catalog-key")
        ));
        assert!(!ZaiModelsClient::catalog_matches_api_key(
            &catalog,
            Some("rotated-key")
        ));
        assert!(!ZaiModelsClient::catalog_matches_api_key(&catalog, None));
    }

    #[test]
    fn errors_redact_credentials() {
        assert_eq!(
            safe_error_excerpt("invalid zai-secret\nretry", "zai-secret"),
            "invalid [REDACTED] retry"
        );
    }

    #[test]
    fn curated_windows_and_max_output_match_published_glm_docs() {
        let catalog = ZaiModelsCatalog::fallback(ZAI_API_BASE_URL);
        let entries = catalog.entries();

        for (key, expected_ctx, expected_out) in [
            ("zai:glm-5.4", 1_000_000, Some(131_072)),
            ("zai:glm-5.3", 1_000_000, Some(131_072)),
            ("zai:glm-5.3-flash", 1_000_000, Some(131_072)),
            ("zai:glm-5.3-flashx", 1_000_000, Some(131_072)),
            ("zai:glm-5.2", 1_000_000, Some(131_072)),
            ("zai:glm-5v-turbo", 200_000, Some(131_072)),
            ("zai:glm-5-turbo", 200_000, Some(131_072)),
            ("zai:glm-5.1", 200_000, Some(131_072)),
            ("zai:glm-5", 200_000, Some(131_072)),
            ("zai:glm-4.7", 200_000, Some(131_072)),
            ("zai:glm-4.6", 200_000, Some(131_072)),
            ("zai:glm-4.5", 128_000, Some(98_304)),
            ("zai:glm-4-32b-0414-128k", 128_000, Some(16_384)),
        ] {
            let entry = &entries[key];
            assert_eq!(entry.info.context_window.get(), expected_ctx, "{key}");
            assert_eq!(entry.info.max_completion_tokens, expected_out, "{key}");
        }

        // Vision 4.x curated limits when discovered via `/models`.
        assert_eq!(curated_limits("glm-4.6v"), (128_000, None));
        assert_eq!(curated_limits("glm-4.6v-flashx"), (128_000, None));
        assert_eq!(curated_limits("glm-4.5v"), (64_000, Some(16_384)));
    }

    #[test]
    fn wire_metadata_wins_over_curated_when_present() {
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            ZaiModelsResponse {
                data: vec![
                    ZaiWireModel {
                        id: "glm-5.1".to_owned(),
                        context_window: None,
                        context_length: Some(400_000),
                        max_model_len: None,
                        max_output_tokens: Some(65_536),
                        max_completion_tokens: None,
                        input_modalities: Some(vec![
                            "Text".to_owned(),
                            "IMAGE".to_owned(),
                            "image".to_owned(),
                        ]),
                    },
                    ZaiWireModel {
                        id: "glm-5.2".to_owned(),
                        context_window: Some(0),
                        context_length: None,
                        max_model_len: Some(750_000),
                        max_output_tokens: None,
                        max_completion_tokens: None,
                        input_modalities: None,
                    },
                    ZaiWireModel {
                        id: "glm-4.6".to_owned(),
                        context_window: Some(333_000),
                        context_length: Some(111_000),
                        max_model_len: Some(222_000),
                        max_output_tokens: None,
                        max_completion_tokens: None,
                        input_modalities: None,
                    },
                ],
            },
            "catalog-key",
        );
        let entries = catalog.entries();
        assert_eq!(entries["zai:glm-5.1"].info.context_window.get(), 400_000);
        assert_eq!(
            entries["zai:glm-5.1"].info.max_completion_tokens,
            Some(65_536)
        );
        assert_eq!(
            entries["zai:glm-5.1"].info.input_modalities,
            vec!["text", "image"]
        );
        assert_eq!(entries["zai:glm-5.1"].info.accepts_images, Some(true));
        assert_eq!(entries["zai:glm-5.2"].info.context_window.get(), 750_000);
        assert_eq!(entries["zai:glm-4.6"].info.context_window.get(), 333_000);
        // Wire overrides the window only; curated max output still applies.
        assert_eq!(
            entries["zai:glm-5.2"].info.max_completion_tokens,
            Some(131_072)
        );
    }

    #[test]
    fn live_models_payload_without_context_fields_uses_curated() {
        let wire: ZaiModelsResponse = serde_json::from_value(serde_json::json!({
            "object": "list",
            "data": [{
                "id": "glm-5.4",
                "object": "model",
                "created": 0,
                "owned_by": "zhipu"
            }]
        }))
        .expect("live Z AI /models shape");
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog = client.catalog_from_wire(wire, "catalog-key");
        let glm_5_4 = &catalog.entries()["zai:glm-5.4"];
        assert_eq!(glm_5_4.info.context_window.get(), 1_000_000);
        assert_eq!(glm_5_4.info.max_completion_tokens, Some(131_072));
        assert_eq!(glm_5_4.info.accepts_images, Some(true));
    }

    #[test]
    fn unknown_and_zero_wire_context_stay_at_200k() {
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            ZaiModelsResponse {
                data: vec![
                    ZaiWireModel::from_id("mystery-model"),
                    ZaiWireModel {
                        id: "also-unknown".to_owned(),
                        context_window: Some(0),
                        context_length: Some(0),
                        max_model_len: Some(0),
                        max_output_tokens: Some(0),
                        max_completion_tokens: Some(0),
                        input_modalities: None,
                    },
                ],
            },
            "catalog-key",
        );
        let entries = catalog.entries();
        assert_eq!(
            entries["zai:mystery-model"].info.context_window.get(),
            200_000
        );
        assert_eq!(
            entries["zai:also-unknown"].info.context_window.get(),
            200_000
        );
        assert_eq!(
            entries["zai:mystery-model"].info.max_completion_tokens,
            None
        );
        assert_eq!(entries["zai:also-unknown"].info.max_completion_tokens, None);
    }

    #[test]
    fn curated_prefix_match_is_case_insensitive_and_most_specific() {
        assert_eq!(curated_limits("GLM-5.4"), (1_000_000, Some(131_072)));
        assert_eq!(
            curated_limits("GLM-5.2-preview"),
            (1_000_000, Some(131_072))
        );
        assert_eq!(curated_limits("GLM-5.3-FLASH"), (1_000_000, Some(131_072)));
        assert_eq!(
            curated_limits("GLM-4-32B-0414-128K"),
            (128_000, Some(16_384))
        );
        assert_eq!(curated_limits("custom-128k-local"), (128_000, None));
        assert_eq!(curated_limits("glm-5.1"), (200_000, Some(131_072)));
        assert_eq!(curated_limits("glm-4.5-air"), (128_000, Some(98_304)));
        assert_eq!(curated_limits("glm-4.5v"), (64_000, Some(16_384)));
        assert_eq!(curated_limits("glm-4.6v"), (128_000, None));
        assert_eq!(curated_limits("glm-ocr"), (200_000, None));
    }

    #[tokio::test]
    async fn model_query_uses_bearer_auth() {
        #[derive(Clone, Default)]
        struct RequestCapture(Arc<Mutex<Option<String>>>);

        async fn models(
            State(capture): State<RequestCapture>,
            headers: HeaderMap,
        ) -> Json<serde_json::Value> {
            *capture.0.lock().expect("capture lock") = headers
                .get(reqwest::header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            Json(serde_json::json!({
                "object": "list",
                "data": [{"id": "glm-5.4"}]
            }))
        }

        let capture = RequestCapture::default();
        let app = Router::new()
            .route("/v4/models", get(models))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = ZaiModelsClient::with_base_url(format!("http://{address}/v4"));
        let catalog = client
            .query_with_key("test-zai-key")
            .await
            .expect("model query");
        assert_eq!(
            capture.0.lock().expect("capture lock").as_deref(),
            Some("Bearer test-zai-key")
        );
        assert!(catalog.entries().contains_key("zai:glm-5.4"));
        assert!(catalog.is_authoritative());
        assert!(ZaiModelsClient::catalog_matches_api_key(
            &catalog,
            Some("test-zai-key")
        ));
    }

    #[tokio::test]
    async fn query_falls_back_with_bound_credential_when_models_endpoint_unavailable() {
        let client = ZaiModelsClient::with_base_url("http://127.0.0.1:1/v4");
        let catalog = client.query_with_fallback("test-key").await;
        // Unreachable endpoint → curated fallback, non-authoritative, but
        // bound to `test-key` so `refresh_zai_models` does not discard it.
        assert!(!catalog.is_authoritative());
        assert!(catalog.entries().contains_key("zai:glm-5.4"));
        assert!(catalog.entries().contains_key("zai:glm-5.3-flash"));
        assert!(catalog.entries().contains_key("zai:glm-5.2"));
        assert!(ZaiModelsClient::catalog_matches_api_key(
            &catalog,
            Some("test-key")
        ));
        assert!(!ZaiModelsClient::catalog_matches_api_key(
            &catalog,
            Some("different-key")
        ));
        assert!(!ZaiModelsClient::catalog_matches_api_key(&catalog, None));
    }
}
