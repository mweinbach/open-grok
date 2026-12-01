//! Provider-isolated Wafer AI model discovery.
//!
//! Wafer exposes an OpenAI-compatible Chat Completions API at
//! `https://pass.wafer.ai/v1` (and regional `https://us.pass.wafer.ai/v1`). Its
//! `/models` response is authoritative, so the catalog contains only model ids
//! returned by Wafer and never invents a static model list. When `/models`
//! carries full Wafer capability metadata (`context_length`/`max_model_len`,
//! `max_output_tokens`, `capabilities.vision`/`supports_vision`,
//! `reasoning_effort`, `display_name`, `wafer.description`, `zdr_supported`),
//! those live values win; minimal id-only payloads fall back to curated active
//! Wafer specs.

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

pub const WAFER_API_BASE_URL: &str = "https://pass.wafer.ai/v1";
pub const WAFER_US_API_BASE_URL: &str = "https://us.pass.wafer.ai/v1";
pub const WAFER_API_BASE_URL_ENV: &str = "OPENGROK_WAFER_API_BASE_URL";
pub const WAFER_API_KEY_ENV: &str = "WAFER_API_KEY";
const WAFER_MODELS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

const GLM53_EFFORTS: &[ReasoningEffort] = &[
    ReasoningEffort::Low,
    ReasoningEffort::High,
    ReasoningEffort::Max,
];
const KIMI_K3_EFFORTS: &[ReasoningEffort] = &[
    ReasoningEffort::None,
    ReasoningEffort::High,
    ReasoningEffort::Max,
];
const STANDARD_FOUR_EFFORTS: &[ReasoningEffort] = &[
    ReasoningEffort::None,
    ReasoningEffort::Low,
    ReasoningEffort::High,
    ReasoningEffort::Max,
];
const QWEN38_EFFORTS: &[ReasoningEffort] = &[
    ReasoningEffort::None,
    ReasoningEffort::Low,
    ReasoningEffort::Medium,
    ReasoningEffort::High,
    ReasoningEffort::Xhigh,
    ReasoningEffort::Max,
];

#[derive(Clone, Copy, Debug)]
struct CuratedWaferModel {
    context_window: u64,
    max_output_tokens: Option<u32>,
    accepts_images: Option<bool>,
    reasoning_efforts: &'static [ReasoningEffort],
    default_reasoning_effort: Option<ReasoningEffort>,
    supports_temperature: Option<bool>,
}

/// Only Wafer's official global and US HTTPS hosts may receive the
/// application-stored Wafer API key. Non-HTTPS URLs, URLs carrying userinfo,
/// arbitrary subdomains, and third-party hosts are rejected fail-closed.
pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    url.scheme() == "https"
        && url.username().is_empty()
        && url.password().is_none()
        && matches!(url.host_str(), Some("pass.wafer.ai" | "us.pass.wafer.ai"))
}

pub fn api_base_url() -> String {
    std::env::var(WAFER_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| WAFER_API_BASE_URL.to_owned())
}

fn environment_api_key() -> Option<String> {
    std::env::var(WAFER_API_KEY_ENV)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

pub fn environment_api_key_is_configured() -> bool {
    environment_api_key().is_some()
}

fn stored_api_key() -> Option<String> {
    crate::auth::read_provider_api_key(&crate::util::grok_home::grok_home(), ModelProvider::Wafer)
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

fn normalized_model_id(model_id: &str) -> String {
    model_id
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .flat_map(|ch| ch.to_lowercase())
        .collect()
}

/// `GLM-5.3` and `GLM-5.3-Flash` accept `reasoning_effort = "none"`
/// syntactically on Wafer, but Wafer documents that hidden reasoning still
/// consumes output tokens — omit `none` from their advertised effort menus.
fn is_glm53_model(model_id: &str) -> bool {
    normalized_model_id(model_id).starts_with("glm53")
}

/// Curated fallback metadata for active Wafer Serverless models when a
/// `/v1/models` entry omits optional capability fields. Live wire metadata
/// always takes precedence over these fallbacks; retired models (`Kimi-K2.6`,
/// `GLM-5.1`, `MiniMax-M3`) are intentionally omitted.
fn curated_wafer_model(model_id: &str) -> Option<CuratedWaferModel> {
    let id = normalized_model_id(model_id);
    if id.starts_with("glm53flash") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: Some(196_608),
            accepts_images: Some(true),
            reasoning_efforts: GLM53_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::Low),
            supports_temperature: None,
        });
    }
    if id.starts_with("glm53") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: None,
            accepts_images: Some(false),
            reasoning_efforts: GLM53_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::Low),
            supports_temperature: None,
        });
    }
    if id.starts_with("glm52") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: None,
            accepts_images: Some(false),
            reasoning_efforts: STANDARD_FOUR_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::Low),
            supports_temperature: Some(false),
        });
    }
    if id.starts_with("kimik31") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: None,
            accepts_images: Some(true),
            reasoning_efforts: KIMI_K3_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::None),
            supports_temperature: Some(true),
        });
    }
    if id.starts_with("kimik3") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: Some(131_072),
            accepts_images: Some(true),
            reasoning_efforts: KIMI_K3_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::None),
            supports_temperature: Some(true),
        });
    }
    if id.starts_with("deepseekv41flash") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: None,
            accepts_images: Some(true),
            reasoning_efforts: STANDARD_FOUR_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::None),
            supports_temperature: None,
        });
    }
    if id.starts_with("deepseekv4pro") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: None,
            accepts_images: Some(false),
            reasoning_efforts: STANDARD_FOUR_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::None),
            supports_temperature: None,
        });
    }
    if id.starts_with("deepseekv4flash0731") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: None,
            accepts_images: Some(false),
            reasoning_efforts: STANDARD_FOUR_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::Low),
            supports_temperature: None,
        });
    }
    if id.starts_with("deepseekv4flash0423") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: None,
            accepts_images: Some(false),
            reasoning_efforts: STANDARD_FOUR_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::None),
            supports_temperature: None,
        });
    }
    if id.starts_with("deepseekv4") {
        return Some(CuratedWaferModel {
            context_window: 1_048_576,
            max_output_tokens: None,
            accepts_images: None,
            reasoning_efforts: STANDARD_FOUR_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::None),
            supports_temperature: None,
        });
    }
    if id.starts_with("qwen3827b") {
        return Some(CuratedWaferModel {
            context_window: 262_144,
            max_output_tokens: None,
            accepts_images: Some(true),
            reasoning_efforts: QWEN38_EFFORTS,
            default_reasoning_effort: Some(ReasoningEffort::High),
            supports_temperature: None,
        });
    }
    None
}

fn non_empty_trimmed(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

fn parse_wafer_effort_str(raw: &str) -> Option<ReasoningEffort> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" => Some(ReasoningEffort::None),
        "minimal" | "low" => Some(ReasoningEffort::Low),
        "medium" => Some(ReasoningEffort::Medium),
        "high" => Some(ReasoningEffort::High),
        "xhigh" => Some(ReasoningEffort::Xhigh),
        "max" | "ultra" => Some(ReasoningEffort::Max),
        _ => None,
    }
}

fn wafer_effort_option(value: ReasoningEffort, default: bool) -> ReasoningEffortOption {
    let (label, description) = match value {
        ReasoningEffort::None => ("None", "Disable reasoning for faster responses"),
        ReasoningEffort::Low => ("Low", "Faster responses with lighter reasoning"),
        ReasoningEffort::Medium => ("Medium", "Balanced reasoning depth"),
        ReasoningEffort::High => ("High", "Deep reasoning for coding and analysis"),
        ReasoningEffort::Xhigh => ("Xhigh", "Extended high reasoning depth"),
        ReasoningEffort::Max => ("Max", "Maximum reasoning depth for difficult tasks"),
        _ => unreachable!("Wafer exposes only none/low/medium/high/xhigh/max"),
    };
    ReasoningEffortOption {
        id: value.as_str().to_owned(),
        value,
        label: label.to_owned(),
        description: Some(description.to_owned()),
        default,
    }
}

fn resolve_context_window(
    wire: &WaferWireModel,
    curated: Option<CuratedWaferModel>,
) -> Option<NonZeroU64> {
    [wire.max_model_len, wire.context_length, wire.context_window]
        .into_iter()
        .flatten()
        .find_map(NonZeroU64::new)
        .or_else(|| curated.and_then(|spec| NonZeroU64::new(spec.context_window)))
}

fn resolve_max_completion_tokens(
    wire: &WaferWireModel,
    curated: Option<CuratedWaferModel>,
) -> Option<u32> {
    [wire.max_output_tokens, wire.max_completion_tokens]
        .into_iter()
        .flatten()
        .filter(|&value| value > 0)
        .find_map(|value| u32::try_from(value).ok())
        .or_else(|| curated.and_then(|spec| spec.max_output_tokens))
}

fn resolve_modalities(
    wire: &WaferWireModel,
    curated: Option<CuratedWaferModel>,
) -> (Vec<String>, Option<bool>) {
    let wire_vision = wire
        .capabilities
        .as_ref()
        .and_then(|caps| caps.vision)
        .or(wire.supports_vision);

    let mut modalities = Vec::new();
    if let Some(raw_modalities) = wire.input_modalities.as_deref() {
        for raw in raw_modalities {
            let token = raw.trim().to_ascii_lowercase();
            if !token.is_empty() && !modalities.contains(&token) {
                modalities.push(token);
            }
        }
    }

    if !modalities.is_empty() {
        let has_image = modalities.iter().any(|modality| modality == "image");
        let accepts_images = match wire_vision {
            Some(true) => {
                if !has_image {
                    modalities.push("image".to_owned());
                }
                true
            }
            Some(false) => {
                modalities.retain(|modality| modality != "image");
                if modalities.is_empty() {
                    modalities.push("text".to_owned());
                }
                false
            }
            None => has_image,
        };
        return (modalities, Some(accepts_images));
    }

    let accepts_images = wire_vision.or_else(|| curated.and_then(|spec| spec.accepts_images));
    let modalities = match accepts_images {
        Some(true) => vec!["text".to_owned(), "image".to_owned()],
        Some(false) => vec!["text".to_owned()],
        None => Vec::new(),
    };
    (modalities, accepts_images)
}

fn resolve_reasoning_efforts(
    model_id: &str,
    wire: &WaferWireModel,
    curated: Option<CuratedWaferModel>,
) -> (
    bool,
    Vec<ReasoningEffortOption>,
    Option<ReasoningEffort>,
    bool,
) {
    let glm53 = is_glm53_model(model_id);
    let wire_efforts_raw = wire
        .reasoning_effort
        .as_ref()
        .and_then(|effort| effort.efforts.as_deref())
        .filter(|efforts| !efforts.is_empty())
        .or_else(|| {
            wire.supported_reasoning_efforts
                .as_deref()
                .filter(|efforts| !efforts.is_empty())
        });
    let mut wire_default = wire
        .reasoning_effort
        .as_ref()
        .and_then(|effort| effort.default.as_deref())
        .and_then(parse_wafer_effort_str);
    if glm53 && wire_default == Some(ReasoningEffort::None) {
        wire_default = Some(ReasoningEffort::Low);
    }

    if let Some(raw_efforts) = wire_efforts_raw {
        let mut levels = Vec::new();
        for raw in raw_efforts {
            if let Some(level) = parse_wafer_effort_str(raw) {
                if glm53 && level == ReasoningEffort::None {
                    continue;
                }
                if !levels.contains(&level) {
                    levels.push(level);
                }
            }
        }
        if !levels.is_empty() {
            let default_effort = wire_default.filter(|effort| levels.contains(effort));
            let server_default = default_effort.is_none();
            let options = levels
                .into_iter()
                .map(|value| wafer_effort_option(value, default_effort == Some(value)))
                .collect();
            return (true, options, default_effort, server_default);
        }
    }

    if wire.reasoning == Some(false) {
        return (false, Vec::new(), None, false);
    }

    if let Some(spec) = curated
        && !spec.reasoning_efforts.is_empty()
    {
        let levels = spec.reasoning_efforts;
        let default_effort = wire_default
            .filter(|effort| levels.contains(effort))
            .or(spec.default_reasoning_effort);
        let server_default = default_effort.is_none();
        let options = levels
            .iter()
            .copied()
            .map(|value| wafer_effort_option(value, default_effort == Some(value)))
            .collect();
        return (true, options, default_effort, server_default);
    }

    if wire.reasoning == Some(true) {
        return (true, Vec::new(), wire_default, wire_default.is_none());
    }

    (false, Vec::new(), None, false)
}

fn model_entry_from_wire(wire: &WaferWireModel, base_url: &str) -> Option<ModelEntry> {
    let id = wire.id.trim();
    if id.is_empty() {
        return None;
    }
    if wire.zdr_supported == Some(false) {
        return None;
    }
    if wire
        .chat_completions
        .as_ref()
        .and_then(|caps| caps.supported)
        == Some(false)
    {
        return None;
    }

    let curated = curated_wafer_model(id);
    let key = format!("wafer:{id}");
    let mut info = ModelInfo::fallback(&key);
    info.id = Some(key);
    info.model = id.to_owned();
    info.base_url = base_url.trim_end_matches('/').to_owned();
    info.name = non_empty_trimmed(wire.display_name.as_deref())
        .or_else(|| non_empty_trimmed(wire.name.as_deref()))
        .or_else(|| Some(id.to_owned()));
    info.description = non_empty_trimmed(
        wire.wafer
            .as_ref()
            .and_then(|meta| meta.description.as_deref()),
    )
    .or_else(|| non_empty_trimmed(wire.description.as_deref()))
    .or_else(|| Some(format!("Wafer AI serverless model ({id})")));
    info.api_backend = ApiBackend::ChatCompletions;
    info.provider = ModelProvider::Wafer;
    info.tool_mode = Some(ToolMode::Direct);

    if let Some(window) = resolve_context_window(wire, curated) {
        info.context_window = window;
    }
    info.max_completion_tokens = resolve_max_completion_tokens(wire, curated);

    let (input_modalities, accepts_images) = resolve_modalities(wire, curated);
    info.input_modalities = input_modalities.clone();
    info.accepts_images = accepts_images;
    info.supports_temperature = curated.and_then(|spec| spec.supports_temperature);

    let (supports_reasoning_effort, reasoning_efforts, reasoning_effort, server_default) =
        resolve_reasoning_efforts(id, wire, curated);
    info.supports_reasoning_effort = supports_reasoning_effort;
    info.reasoning_efforts = reasoning_efforts;
    info.reasoning_effort = reasoning_effort;
    info.reasoning_effort_server_default = server_default;

    info.wire_capabilities.input_modalities = input_modalities;
    info.wire_capabilities.supports_temperature = info.supports_temperature;
    info.wire_capabilities.supports_stream_options = Some(true);
    info.wire_capabilities.supports_structured_outputs = wire
        .chat_completions
        .as_ref()
        .and_then(|caps| caps.json_schema);

    info.supports_backend_search = false;
    info.supports_standalone_web_search = Some(false);
    info.supported_in_api = true;

    Some(ModelEntry {
        info,
        api_key: None,
        env_key: Some(EnvKeys::single(WAFER_API_KEY_ENV)),
        auth_provider: None,
        api_base_url: None,
    })
}

#[cfg(test)]
fn model_entry(model_id: &str, base_url: &str) -> ModelEntry {
    model_entry_from_wire(
        &WaferWireModel {
            id: model_id.to_owned(),
            ..Default::default()
        },
        base_url,
    )
    .expect("non-empty test model id")
}

#[derive(Clone, Debug)]
pub(crate) struct WaferModelsCatalog {
    entries: IndexMap<String, ModelEntry>,
    credential_fingerprint: String,
}

impl WaferModelsCatalog {
    pub(crate) fn entries(&self) -> IndexMap<String, ModelEntry> {
        self.entries.clone()
    }

    pub(crate) fn is_authoritative(&self) -> bool {
        true
    }

    fn matches_api_key(&self, api_key: Option<&str>) -> bool {
        api_key
            .map(credential_fingerprint)
            .is_some_and(|fingerprint| fingerprint == self.credential_fingerprint)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct WaferModelsClient {
    http: crate::lazy_http::LazyHttpClient,
    base_url: String,
}

impl WaferModelsClient {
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

    pub(crate) async fn query(&self) -> anyhow::Result<Option<WaferModelsCatalog>> {
        let Some(api_key) = api_key_for_base_url(&self.base_url) else {
            return Ok(None);
        };
        self.query_with_key(&api_key).await.map(Some)
    }

    pub(crate) fn has_usable_api_key(&self) -> bool {
        api_key_for_base_url(&self.base_url).is_some()
    }

    pub(crate) fn catalog_matches_current_credential(&self, catalog: &WaferModelsCatalog) -> bool {
        catalog.matches_api_key(api_key_for_base_url(&self.base_url).as_deref())
    }

    async fn query_with_key(&self, api_key: &str) -> anyhow::Result<WaferModelsCatalog> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let response = self
            .http
            .client()
            .get(&url)
            .timeout(WAFER_MODELS_REQUEST_TIMEOUT)
            .bearer_auth(api_key)
            .send()
            .await
            .with_context(|| format!("Wafer models request to {url} failed"))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "Wafer models request returned {status}: {}",
                safe_error_excerpt(&body, api_key)
            ));
        }
        let wire: WaferModelsResponse = response
            .json()
            .await
            .context("Wafer models response was invalid")?;
        Ok(self.catalog_from_wire(wire, api_key))
    }

    fn catalog_from_wire(&self, wire: WaferModelsResponse, api_key: &str) -> WaferModelsCatalog {
        let entries = wire
            .data
            .into_iter()
            .filter_map(|model| model_entry_from_wire(&model, &self.base_url))
            .map(|entry| {
                let key = entry
                    .info
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("wafer:{}", entry.info.model));
                (key, entry)
            })
            .collect();
        WaferModelsCatalog {
            entries,
            credential_fingerprint: credential_fingerprint(api_key),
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
struct WaferModelsResponse {
    #[serde(default)]
    data: Vec<WaferWireModel>,
}

#[derive(Debug, Default, Deserialize)]
struct WaferWireModel {
    id: String,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    context_length: Option<u64>,
    #[serde(default)]
    max_model_len: Option<u64>,
    #[serde(default)]
    context_window: Option<u64>,
    #[serde(default)]
    max_output_tokens: Option<u64>,
    #[serde(default)]
    max_completion_tokens: Option<u64>,
    #[serde(default)]
    zdr_supported: Option<bool>,
    #[serde(default)]
    supports_vision: Option<bool>,
    #[serde(default)]
    input_modalities: Option<Vec<String>>,
    #[serde(default)]
    capabilities: Option<WaferWireCapabilities>,
    #[serde(default)]
    reasoning: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<WaferWireReasoningEffort>,
    #[serde(default)]
    supported_reasoning_efforts: Option<Vec<String>>,
    #[serde(default)]
    chat_completions: Option<WaferWireChatCapabilities>,
    #[serde(default)]
    wafer: Option<WaferWireMetadata>,
}

#[derive(Debug, Default, Deserialize)]
struct WaferWireCapabilities {
    #[serde(default)]
    vision: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct WaferWireReasoningEffort {
    #[serde(default)]
    #[allow(dead_code)]
    control: Option<String>,
    #[serde(default)]
    efforts: Option<Vec<String>>,
    #[serde(default)]
    default: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct WaferWireChatCapabilities {
    #[serde(default)]
    supported: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    streaming: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    tools: Option<bool>,
    #[serde(default)]
    json_schema: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct WaferWireMetadata {
    #[serde(default)]
    description: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::State, http::HeaderMap, routing::get};
    use std::sync::{Arc, Mutex};

    #[test]
    fn trusted_hosts_are_provider_scoped() {
        assert!(is_trusted_api_base_url(WAFER_API_BASE_URL));
        assert!(is_trusted_api_base_url(WAFER_US_API_BASE_URL));
        assert!(is_trusted_api_base_url("https://pass.wafer.ai/v1/models"));
        assert!(is_trusted_api_base_url(
            "https://us.pass.wafer.ai/v1/models"
        ));

        for untrusted in [
            "http://pass.wafer.ai/v1",
            "http://us.pass.wafer.ai/v1",
            "https://user:pass@pass.wafer.ai/v1",
            "https://user@us.pass.wafer.ai/v1",
            "https://:secret@pass.wafer.ai/v1",
            "https://evil.pass.wafer.ai/v1",
            "https://eu.pass.wafer.ai/v1",
            "https://pass.wafer.ai.example/v1",
            "https://api.x.ai/v1",
            "not-a-url",
        ] {
            assert!(
                !is_trusted_api_base_url(untrusted),
                "{untrusted} must not be trusted"
            );
        }
    }

    #[test]
    fn stored_keys_never_leave_owned_hosts() {
        let stored = Some("wafer-stored-secret".to_owned());
        assert_eq!(
            select_api_key(WAFER_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("wafer-stored-secret")
        );
        assert_eq!(
            select_api_key(WAFER_US_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("wafer-stored-secret")
        );
        assert_eq!(
            select_api_key("https://proxy.example/v1", None, stored.clone()),
            None
        );
        assert_eq!(
            select_api_key("https://evil.pass.wafer.ai/v1", None, stored.clone()),
            None
        );
        assert_eq!(
            select_api_key("https://user:pass@pass.wafer.ai/v1", None, stored),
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
    fn wire_catalog_uses_only_returned_ids_and_binds_credential_fingerprint() {
        let client = WaferModelsClient::with_base_url(WAFER_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            WaferModelsResponse {
                data: vec![
                    WaferWireModel {
                        id: " wafer-model ".to_owned(),
                        ..Default::default()
                    },
                    WaferWireModel {
                        id: "   ".to_owned(),
                        ..Default::default()
                    },
                    WaferWireModel {
                        id: "future-model".to_owned(),
                        ..Default::default()
                    },
                ],
            },
            "catalog-key",
        );
        assert!(catalog.is_authoritative());
        assert!(catalog.matches_api_key(Some("catalog-key")));
        assert!(!catalog.matches_api_key(Some("rotated-key")));
        assert!(!catalog.matches_api_key(None));

        let entries = catalog.entries();
        assert_eq!(entries.len(), 2);
        for (key, entry) in entries {
            assert!(key.starts_with("wafer:"));
            assert_eq!(entry.info.provider, ModelProvider::Wafer);
            assert_eq!(entry.info.api_backend, ApiBackend::ChatCompletions);
            assert_eq!(entry.info.tool_mode, Some(ToolMode::Direct));
            assert!(!entry.info.supports_backend_search);
            assert_eq!(entry.info.supports_standalone_web_search, Some(false));
            assert!(!entry.info.supports_reasoning_effort);
            assert!(entry.info.reasoning_efforts.is_empty());
            assert_eq!(entry.info.reasoning_effort, None);
            assert_eq!(entry.info.accepts_images, None);
            assert!(entry.info.input_modalities.is_empty());
            assert_eq!(entry.info.context_window.get(), 200_000);
            assert_eq!(
                entry.env_key.as_ref().and_then(EnvKeys::primary),
                Some(WAFER_API_KEY_ENV)
            );
        }
    }

    #[test]
    fn curated_fallbacks_match_active_wafer_lineup_for_id_only_payloads() {
        let cases: &[(
            &str,
            u64,
            Option<u32>,
            Option<bool>,
            Option<ReasoningEffort>,
        )] = &[
            (
                "GLM-5.3",
                1_048_576,
                None,
                Some(false),
                Some(ReasoningEffort::Low),
            ),
            (
                "GLM-5.3-Flash",
                1_048_576,
                Some(196_608),
                Some(true),
                Some(ReasoningEffort::Low),
            ),
            (
                "GLM-5.2",
                1_048_576,
                None,
                Some(false),
                Some(ReasoningEffort::Low),
            ),
            (
                "Kimi-K3",
                1_048_576,
                Some(131_072),
                Some(true),
                Some(ReasoningEffort::None),
            ),
            (
                "Kimi-K3.1-Pro",
                1_048_576,
                None,
                Some(true),
                Some(ReasoningEffort::None),
            ),
            (
                "Kimi-K3.1-Pro-US",
                1_048_576,
                None,
                Some(true),
                Some(ReasoningEffort::None),
            ),
            (
                "DeepSeek-V4-Pro",
                1_048_576,
                None,
                Some(false),
                Some(ReasoningEffort::None),
            ),
            (
                "DeepSeek-V4.1-Flash",
                1_048_576,
                None,
                Some(true),
                Some(ReasoningEffort::None),
            ),
            (
                "DeepSeek-V4.1-Flash-1017",
                1_048_576,
                None,
                Some(true),
                Some(ReasoningEffort::None),
            ),
            (
                "DeepSeek-V4-Flash-0731-Fast",
                1_048_576,
                None,
                Some(false),
                Some(ReasoningEffort::Low),
            ),
            (
                "DeepSeek-V4-Flash-0423",
                1_048_576,
                None,
                Some(false),
                Some(ReasoningEffort::None),
            ),
            (
                "Qwen3.8-27B",
                262_144,
                None,
                Some(true),
                Some(ReasoningEffort::High),
            ),
            ("Kimi-K2.6", 200_000, None, None, None),
            ("GLM-5.1", 200_000, None, None, None),
            ("MiniMax-M3", 200_000, None, None, None),
            ("future-model", 200_000, None, None, None),
        ];

        for &(id, window, max_out, accepts_images, default_effort) in cases {
            let entry = model_entry(id, WAFER_API_BASE_URL);
            let key = format!("wafer:{id}");
            assert_eq!(entry.info.context_window.get(), window, "{id}");
            assert_eq!(entry.info.max_completion_tokens, max_out, "{id}");
            assert_eq!(entry.info.accepts_images, accepts_images, "{id}");
            assert_eq!(entry.info.reasoning_effort, default_effort, "{id}");
            if let Some(expected_vision) = accepts_images {
                assert_eq!(entry.info.accepts_images(&key), expected_vision, "{id}");
                if expected_vision {
                    assert_eq!(entry.info.input_modalities, vec!["text", "image"], "{id}");
                } else {
                    assert_eq!(entry.info.input_modalities, vec!["text"], "{id}");
                }
            }
            if default_effort.is_some() {
                assert!(entry.info.supports_reasoning_effort, "{id}");
                assert!(!entry.info.reasoning_efforts.is_empty(), "{id}");
            }
        }

        // GLM-5.3 and GLM-5.3-Flash omit `none` from their advertised menus.
        for id in ["GLM-5.3", "GLM-5.3-Flash"] {
            let entry = model_entry(id, WAFER_API_BASE_URL);
            let values: Vec<ReasoningEffort> = entry
                .info
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect();
            assert_eq!(
                values,
                vec![
                    ReasoningEffort::Low,
                    ReasoningEffort::High,
                    ReasoningEffort::Max
                ],
                "{id}"
            );
        }

        // GLM-5.2 ignores temperature/top_p on Wafer.
        let glm52 = model_entry("GLM-5.2", WAFER_API_BASE_URL);
        assert_eq!(glm52.info.supports_temperature, Some(false));
        assert_eq!(
            glm52.info.wire_capabilities.supports_temperature,
            Some(false)
        );
    }

    #[test]
    fn wire_metadata_overrides_curated_fallbacks_and_handles_nulls() {
        let payload = serde_json::json!({
            "object": "list",
            "data": [
                {
                    "id": "DeepSeek-V4-Pro",
                    "display_name": "DeepSeek V4 Pro Vision",
                    "max_model_len": 0,
                    "context_length": 2097152,
                    "max_output_tokens": 65536,
                    "capabilities": {"vision": true},
                    "reasoning": false,
                    "input_modalities": null,
                    "supported_reasoning_efforts": null,
                    "wafer": {"description": "Overridden live card"}
                },
                {
                    "id": "GLM-5.3",
                    "context_window": 1048576,
                    "max_completion_tokens": 131072,
                    "name": "GLM 5.3 Alias",
                    "description": "Top-level description fallback",
                    "input_modalities": ["Text"],
                    "reasoning_effort": {
                        "control": "system_prompt",
                        "efforts": ["none", "low", "high", "max"],
                        "default": "none"
                    }
                },
                {
                    "id": "custom-future",
                    "context_window": 524288,
                    "input_modalities": ["text", "Image", "text"],
                    "supported_reasoning_efforts": ["low", "high", "ultra"],
                    "reasoning_effort": null
                }
            ]
        });
        let wire: WaferModelsResponse =
            serde_json::from_value(payload).expect("deserializes with null optional arrays");
        let client = WaferModelsClient::with_base_url(WAFER_US_API_BASE_URL);
        let catalog = client.catalog_from_wire(wire, "live-key");
        let entries = catalog.entries();

        let ds = &entries["wafer:DeepSeek-V4-Pro"].info;
        assert_eq!(ds.name.as_deref(), Some("DeepSeek V4 Pro Vision"));
        assert_eq!(ds.description.as_deref(), Some("Overridden live card"));
        assert_eq!(ds.context_window.get(), 2_097_152);
        assert_eq!(ds.max_completion_tokens, Some(65_536));
        assert_eq!(ds.accepts_images, Some(true));
        assert_eq!(ds.input_modalities, vec!["text", "image"]);
        assert!(!ds.supports_reasoning_effort);
        assert!(ds.reasoning_efforts.is_empty());

        let glm53 = &entries["wafer:GLM-5.3"].info;
        assert_eq!(glm53.name.as_deref(), Some("GLM 5.3 Alias"));
        assert_eq!(
            glm53.description.as_deref(),
            Some("Top-level description fallback")
        );
        assert_eq!(glm53.max_completion_tokens, Some(131_072));
        assert_eq!(glm53.accepts_images, Some(false));
        assert_eq!(glm53.input_modalities, vec!["text"]);
        // GLM-5.3 strips `none` and remaps `default: "none"` to `Low`.
        assert_eq!(glm53.reasoning_effort, Some(ReasoningEffort::Low));
        assert!(!glm53.reasoning_effort_server_default);
        let glm53_values: Vec<ReasoningEffort> = glm53
            .reasoning_efforts
            .iter()
            .map(|opt| opt.value)
            .collect();
        assert_eq!(
            glm53_values,
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Max
            ]
        );

        let future = &entries["wafer:custom-future"].info;
        assert_eq!(future.context_window.get(), 524_288);
        assert_eq!(future.accepts_images, Some(true));
        assert_eq!(future.input_modalities, vec!["text", "image"]);
        assert!(future.supports_reasoning_effort);
        assert_eq!(future.reasoning_effort, None);
        assert!(future.reasoning_effort_server_default);
        let future_values: Vec<ReasoningEffort> = future
            .reasoning_efforts
            .iter()
            .map(|opt| opt.value)
            .collect();
        assert_eq!(
            future_values,
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Max
            ]
        );
    }

    #[test]
    fn errors_redact_credentials() {
        assert_eq!(
            safe_error_excerpt("invalid wafer-secret\nretry", "wafer-secret"),
            "invalid [REDACTED] retry"
        );
    }

    #[tokio::test]
    async fn wafer_models_parses_full_live_catalog_metadata() {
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
                "data": [
                    {
                        "id": "GLM-5.3",
                        "display_name": "GLM 5.3",
                        "context_length": 1048576,
                        "max_model_len": 1048576,
                        "max_output_tokens": null,
                        "zdr_supported": true,
                        "supports_vision": false,
                        "capabilities": {"vision": false},
                        "reasoning": true,
                        "reasoning_effort": {"control": "system_prompt", "efforts": ["none", "low", "high", "max"], "default": "low"},
                        "chat_completions": {"streaming": true, "tools": true, "json_schema": true},
                        "wafer": {"description": "GLM-5.3 on Wafer"}
                    },
                    {
                        "id": "GLM-5.3-Flash",
                        "display_name": "GLM 5.3 Flash",
                        "context_length": 1048576,
                        "max_output_tokens": 196608,
                        "zdr_supported": true,
                        "supports_vision": true,
                        "capabilities": {"vision": true},
                        "reasoning": true,
                        "reasoning_effort": {"control": "system_prompt", "efforts": ["low", "high", "max"], "default": "low"},
                        "chat_completions": {"streaming": true, "tools": true, "json_schema": true}
                    },
                    {
                        "id": "GLM-5.2",
                        "context_length": 1048576,
                        "zdr_supported": true,
                        "capabilities": {"vision": false},
                        "reasoning": true,
                        "reasoning_effort": {"efforts": ["none", "low", "high", "max"], "default": "low"}
                    },
                    {
                        "id": "Kimi-K3",
                        "context_length": 1048576,
                        "max_output_tokens": 131072,
                        "zdr_supported": true,
                        "capabilities": {"vision": true},
                        "reasoning": true,
                        "reasoning_effort": {"efforts": ["none", "high", "max"], "default": "none"}
                    },
                    {
                        "id": "Kimi-K3.1-Pro",
                        "display_name": "Kimi K3.1 Pro",
                        "context_length": 1048576,
                        "max_model_len": 1048576,
                        "max_output_tokens": null,
                        "zdr_supported": true,
                        "supports_vision": true,
                        "capabilities": {"vision": true},
                        "reasoning": true,
                        "reasoning_effort": {"control": "native_effort", "efforts": ["none", "high", "max"], "default": "none"},
                        "wafer": {"description": "Kimi K3.1 Pro self-hosted on the Wafer fleet"}
                    },
                    {
                        "id": "DeepSeek-V4-Pro",
                        "context_length": 1048576,
                        "zdr_supported": true,
                        "supports_vision": false,
                        "capabilities": {"vision": false},
                        "reasoning": true,
                        "reasoning_effort": {"efforts": ["none", "low", "high", "max"], "default": "none"}
                    },
                    {
                        "id": "DeepSeek-V4.1-Flash",
                        "context_length": 1048576,
                        "zdr_supported": true,
                        "capabilities": {"vision": true},
                        "reasoning": true,
                        "reasoning_effort": {"efforts": ["none", "low", "high", "max"], "default": "none"}
                    },
                    {
                        "id": "DeepSeek-V4.1-Flash-1017",
                        "context_length": 1048576,
                        "zdr_supported": true,
                        "capabilities": {"vision": true},
                        "reasoning": true,
                        "reasoning_effort": {"efforts": ["none", "low", "high", "max"], "default": "none"}
                    },
                    {
                        "id": "DeepSeek-V4-Flash-0731-Fast",
                        "context_length": 1048576,
                        "zdr_supported": true,
                        "capabilities": {"vision": false},
                        "reasoning": true,
                        "reasoning_effort": {"efforts": ["none", "low", "high", "max"], "default": "low"}
                    },
                    {
                        "id": "DeepSeek-V4-Flash-0423",
                        "context_length": 1048576,
                        "zdr_supported": true,
                        "capabilities": {"vision": false},
                        "reasoning": true,
                        "reasoning_effort": {"efforts": ["none", "low", "high", "max"], "default": "none"}
                    },
                    {
                        "id": "Qwen3.8-27B",
                        "context_length": 262144,
                        "zdr_supported": true,
                        "capabilities": {"vision": true},
                        "reasoning": true,
                        "reasoning_effort": {"efforts": ["none", "low", "medium", "high", "xhigh", "max"], "default": "xhigh"}
                    },
                    {
                        "id": "Non-ZDR-Model",
                        "context_length": 131072,
                        "zdr_supported": false
                    },
                    {
                        "id": "Embeddings-Only-Model",
                        "context_length": 8192,
                        "zdr_supported": true,
                        "chat_completions": {"supported": false}
                    }
                ]
            }))
        }

        let capture = RequestCapture::default();
        let app = Router::new()
            .route("/v1/models", get(models))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = WaferModelsClient::with_base_url(format!("http://{address}/v1"));
        let catalog = client
            .query_with_key("test-wafer-key")
            .await
            .expect("model query");
        assert_eq!(
            capture.0.lock().expect("capture lock").as_deref(),
            Some("Bearer test-wafer-key")
        );
        assert!(catalog.matches_api_key(Some("test-wafer-key")));

        let entries = catalog.entries();
        assert_eq!(entries.len(), 11);
        assert!(!entries.contains_key("wafer:Non-ZDR-Model"));
        assert!(!entries.contains_key("wafer:Embeddings-Only-Model"));

        let glm53 = &entries["wafer:GLM-5.3"].info;
        assert_eq!(glm53.name.as_deref(), Some("GLM 5.3"));
        assert_eq!(glm53.description.as_deref(), Some("GLM-5.3 on Wafer"));
        assert_eq!(glm53.context_window.get(), 1_048_576);
        assert_eq!(glm53.max_completion_tokens, None);
        assert_eq!(glm53.accepts_images, Some(false));
        assert!(!glm53.accepts_images("wafer:GLM-5.3"));
        assert!(glm53.supports_reasoning_effort);
        assert_eq!(glm53.reasoning_effort, Some(ReasoningEffort::Low));
        assert!(
            glm53
                .reasoning_efforts
                .iter()
                .all(|opt| opt.value != ReasoningEffort::None)
        );
        assert_eq!(
            glm53.wire_capabilities.supports_structured_outputs,
            Some(true)
        );

        let glm53_flash = &entries["wafer:GLM-5.3-Flash"].info;
        assert_eq!(glm53_flash.context_window.get(), 1_048_576);
        assert_eq!(glm53_flash.max_completion_tokens, Some(196_608));
        assert_eq!(glm53_flash.accepts_images, Some(true));
        assert!(glm53_flash.accepts_images("wafer:GLM-5.3-Flash"));
        assert_eq!(glm53_flash.input_modalities, vec!["text", "image"]);

        let kimi_k3 = &entries["wafer:Kimi-K3"].info;
        assert_eq!(kimi_k3.max_completion_tokens, Some(131_072));
        assert_eq!(kimi_k3.accepts_images, Some(true));
        assert_eq!(kimi_k3.reasoning_effort, Some(ReasoningEffort::None));

        let kimi_pro = &entries["wafer:Kimi-K3.1-Pro"].info;
        assert_eq!(kimi_pro.name.as_deref(), Some("Kimi K3.1 Pro"));
        assert_eq!(
            kimi_pro.description.as_deref(),
            Some("Kimi K3.1 Pro self-hosted on the Wafer fleet")
        );
        assert_eq!(kimi_pro.max_completion_tokens, None);
        assert_eq!(kimi_pro.accepts_images, Some(true));
        assert_eq!(kimi_pro.reasoning_effort, Some(ReasoningEffort::None));

        for text_only_ds in [
            "wafer:DeepSeek-V4-Pro",
            "wafer:DeepSeek-V4-Flash-0731-Fast",
            "wafer:DeepSeek-V4-Flash-0423",
        ] {
            let info = &entries[text_only_ds].info;
            assert_eq!(info.context_window.get(), 1_048_576, "{text_only_ds}");
            assert_eq!(info.accepts_images, Some(false), "{text_only_ds}");
            assert!(!info.accepts_images(text_only_ds), "{text_only_ds}");
            assert_eq!(info.input_modalities, vec!["text"], "{text_only_ds}");
            assert!(info.supports_reasoning_effort, "{text_only_ds}");
        }

        for vision_ds in [
            "wafer:DeepSeek-V4.1-Flash",
            "wafer:DeepSeek-V4.1-Flash-1017",
        ] {
            let info = &entries[vision_ds].info;
            assert_eq!(info.context_window.get(), 1_048_576, "{vision_ds}");
            assert_eq!(info.accepts_images, Some(true), "{vision_ds}");
            assert!(info.accepts_images(vision_ds), "{vision_ds}");
            assert_eq!(info.input_modalities, vec!["text", "image"], "{vision_ds}");
        }

        let qwen = &entries["wafer:Qwen3.8-27B"].info;
        assert_eq!(qwen.context_window.get(), 262_144);
        assert_eq!(qwen.accepts_images, Some(true));
        assert_eq!(qwen.reasoning_effort, Some(ReasoningEffort::Xhigh));
        assert!(
            qwen.reasoning_efforts
                .iter()
                .any(|opt| opt.value == ReasoningEffort::Xhigh && opt.default)
        );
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
                "data": [{"id": "wafer-model"}]
            }))
        }

        let capture = RequestCapture::default();
        let app = Router::new()
            .route("/v1/models", get(models))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = WaferModelsClient::with_base_url(format!("http://{address}/v1"));
        let catalog = client
            .query_with_key("test-wafer-key")
            .await
            .expect("model query");
        assert_eq!(
            capture.0.lock().expect("capture lock").as_deref(),
            Some("Bearer test-wafer-key")
        );
        assert!(catalog.matches_api_key(Some("test-wafer-key")));
        assert!(catalog.entries().contains_key("wafer:wafer-model"));
    }
}
