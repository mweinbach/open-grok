//! Provider-isolated Meta Model API discovery.
//!
//! Meta serves Muse Wonder, Muse Spark, and Muse Ember models at
//! `https://api.meta.ai/v1`. Live `/models` responses are authoritative when
//! they return supported Muse chat models (and dynamically admit future
//! `muse-wonder-*`, `muse-spark-*`, and `muse-ember-*` chat models while
//! filtering out non-chat media/segmentation endpoints). When `/models` is
//! transiently unavailable, a credential-bound non-authoritative curated
//! fallback keeps the model picker populated without dropping auth isolation.

use crate::agent::config::{EnvKeys, ModelEntry, ModelInfo};
use anyhow::{Context, anyhow};
use indexmap::IndexMap;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::time::Duration;
use url::Url;
use xai_grok_sampling_types::{
    ApiBackend, ModelProvider, ModelWireCapabilities, ReasoningEffort, ReasoningEffortOption,
    ReasoningSummary, ToolMode, ToolSearchCapability,
};

pub const META_API_BASE_URL: &str = "https://api.meta.ai/v1";
pub const META_API_BASE_URL_ENV: &str = "OPENGROK_META_API_BASE_URL";
/// Open Grok primary environment variable for Meta Model API credentials.
pub const META_API_KEY_ENV: &str = "META_API_KEY";
/// Official Meta Model API (`dev.meta.ai`) environment variable alias.
pub const MODEL_API_KEY_ENV: &str = "MODEL_API_KEY";
const META_MODELS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_META_CONTEXT_WINDOW: u64 = 1_048_576;
const DEFAULT_META_INPUT_MODALITIES: [&str; 5] = ["text", "image", "audio", "video", "pdf"];

#[derive(Clone, Copy, Debug)]
pub struct CuratedMetaModel {
    pub key: &'static str,
    pub slug: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub context_window: u64,
    pub supports_max_effort: bool,
    pub default_effort: ReasoningEffort,
}

pub const CURATED_META_MODELS: [CuratedMetaModel; 7] = [
    CuratedMetaModel {
        key: "meta:muse-wonder-1.0",
        slug: "muse-wonder-1.0",
        name: "Muse Wonder 1.0",
        description: "Meta's flagship long-horizon coding and agentic reasoning model",
        context_window: DEFAULT_META_CONTEXT_WINDOW,
        supports_max_effort: true,
        default_effort: ReasoningEffort::Max,
    },
    CuratedMetaModel {
        key: "meta:muse-spark-1.3",
        slug: "muse-spark-1.3",
        name: "Muse Spark 1.3",
        description: "Meta's recommended Muse Spark 1.3 multimodal reasoning model",
        context_window: DEFAULT_META_CONTEXT_WINDOW,
        supports_max_effort: true,
        default_effort: ReasoningEffort::High,
    },
    CuratedMetaModel {
        key: "meta:muse-spark-1.3-contributor",
        slug: "muse-spark-1.3-contributor",
        name: "Muse Spark 1.3 Contributor",
        description: "Meta's discounted contributor variant of Muse Spark 1.3",
        context_window: DEFAULT_META_CONTEXT_WINDOW,
        supports_max_effort: false,
        default_effort: ReasoningEffort::High,
    },
    CuratedMetaModel {
        key: "meta:muse-ember-1.0",
        slug: "muse-ember-1.0",
        name: "Muse Ember 1.0",
        description: "Meta's efficient execution model for subagents and background routing",
        context_window: DEFAULT_META_CONTEXT_WINDOW,
        supports_max_effort: true,
        default_effort: ReasoningEffort::Max,
    },
    CuratedMetaModel {
        key: "meta:muse-spark-1.2",
        slug: "muse-spark-1.2",
        name: "Muse Spark 1.2",
        description: "Meta's Muse Spark 1.2 agentic reasoning model",
        context_window: DEFAULT_META_CONTEXT_WINDOW,
        supports_max_effort: false,
        default_effort: ReasoningEffort::High,
    },
    CuratedMetaModel {
        key: "meta:muse-spark-1.2-contributor",
        slug: "muse-spark-1.2-contributor",
        name: "Muse Spark 1.2 Contributor",
        description: "Meta's contributor-tuned Muse Spark 1.2 model",
        context_window: DEFAULT_META_CONTEXT_WINDOW,
        supports_max_effort: false,
        default_effort: ReasoningEffort::High,
    },
    CuratedMetaModel {
        key: "meta:muse-spark-1.1",
        slug: "muse-spark-1.1",
        name: "Muse Spark 1.1",
        description: "Meta's Muse Spark 1.1 multimodal reasoning model",
        context_window: DEFAULT_META_CONTEXT_WINDOW,
        supports_max_effort: false,
        default_effort: ReasoningEffort::High,
    },
];

pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    url.scheme() == "https" && url.host_str() == Some("api.meta.ai")
}

pub fn api_base_url() -> String {
    std::env::var(META_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| META_API_BASE_URL.to_owned())
}

pub fn env_keys() -> EnvKeys {
    EnvKeys::new([META_API_KEY_ENV, MODEL_API_KEY_ENV])
}

fn environment_api_key_with(mut getenv: impl FnMut(&str) -> Option<String>) -> Option<String> {
    for name in [META_API_KEY_ENV, MODEL_API_KEY_ENV] {
        if let Some(value) = getenv(name)
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
        {
            return Some(value);
        }
    }
    None
}

fn environment_api_key() -> Option<String> {
    environment_api_key_with(|name| std::env::var(name).ok())
}

pub fn environment_api_key_is_configured() -> bool {
    environment_api_key().is_some()
}

fn stored_api_key() -> Option<String> {
    crate::auth::read_provider_api_key(&crate::util::grok_home::grok_home(), ModelProvider::Meta)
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

fn catalog_matches_key(catalog: &MetaModelsCatalog, current_key: Option<&str>) -> bool {
    current_key
        .map(credential_fingerprint)
        .is_some_and(|fingerprint| fingerprint == catalog.credential_fingerprint)
}

fn parse_major_minor(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.split('.');
    let major_digits: String = parts
        .next()?
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    if major_digits.is_empty() {
        return None;
    }
    let major: u32 = major_digits.parse().ok()?;
    let minor = match parts.next() {
        Some(minor_raw) => {
            let minor_digits: String = minor_raw.chars().take_while(char::is_ascii_digit).collect();
            if minor_digits.is_empty() {
                0
            } else {
                minor_digits.parse().ok()?
            }
        }
        None => 0,
    };
    Some((major, minor))
}

fn is_supported_meta_chat_model(slug: &str) -> bool {
    let lower = slug.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    // Filter out non-chat media, voice transcription, segmentation, and
    // embedding endpoints returned alongside chat models by `/v1/models`.
    if lower.starts_with("muse-image")
        || lower.starts_with("muse-voice")
        || lower.starts_with("sam-")
        || lower == "sam"
        || lower.contains("transcribe")
        || lower.contains("embedding")
        || lower.contains("tts")
        || lower.contains("image-gen")
    {
        return false;
    }
    CURATED_META_MODELS
        .iter()
        .any(|curated| curated.slug.eq_ignore_ascii_case(&lower))
        || lower.starts_with("muse-wonder-")
        || lower.starts_with("muse-spark-")
        || lower.starts_with("muse-ember-")
}

fn dynamic_model_supports_max_effort(slug: &str) -> bool {
    let lower = slug.trim().to_ascii_lowercase();
    if lower.contains("contributor") {
        return false;
    }
    if lower.starts_with("muse-wonder-") || lower.starts_with("muse-ember-") {
        return true;
    }
    if let Some(version) = lower.strip_prefix("muse-spark-") {
        return parse_major_minor(version)
            .is_some_and(|(major, minor)| major > 1 || (major == 1 && minor >= 3));
    }
    false
}

fn dynamic_model_default_effort(slug: &str) -> ReasoningEffort {
    let lower = slug.trim().to_ascii_lowercase();
    if !lower.contains("contributor")
        && (lower.starts_with("muse-wonder-") || lower.starts_with("muse-ember-"))
    {
        ReasoningEffort::Max
    } else {
        ReasoningEffort::High
    }
}

fn humanize_meta_model_name(slug: &str) -> String {
    slug.split('-')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) if first.is_ascii_alphabetic() => {
                    let mut word = first.to_ascii_uppercase().to_string();
                    word.push_str(chars.as_str());
                    word
                }
                _ => part.to_owned(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn resolved_modalities(wire: Option<&MetaWireModel>) -> Vec<String> {
    if let Some(raw) = wire.and_then(|model| model.input_modalities.as_ref()) {
        let mut seen = HashSet::new();
        let parsed: Vec<String> = raw
            .iter()
            .map(|modality| modality.trim().to_ascii_lowercase())
            .filter(|modality| !modality.is_empty() && seen.insert(modality.clone()))
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    DEFAULT_META_INPUT_MODALITIES
        .iter()
        .map(|modality| (*modality).to_owned())
        .collect()
}

fn build_meta_model_entry(
    key: &str,
    slug: &str,
    name: String,
    description: Option<String>,
    base_url: &str,
    default_context_window: u64,
    supports_max_effort: bool,
    default_effort: ReasoningEffort,
    wire: Option<&MetaWireModel>,
) -> ModelEntry {
    let mut info = ModelInfo::fallback(key);
    info.id = Some(key.to_owned());
    info.model = slug.to_owned();
    info.base_url = base_url.trim_end_matches('/').to_owned();
    info.name = Some(name);
    info.description = description;
    info.api_backend = ApiBackend::Responses;
    info.provider = ModelProvider::Meta;
    info.tool_mode = Some(ToolMode::Direct);

    let context_window = wire
        .and_then(MetaWireModel::context_window)
        .unwrap_or(default_context_window);
    info.context_window = NonZeroU64::new(context_window)
        .unwrap_or_else(|| NonZeroU64::new(DEFAULT_META_CONTEXT_WINDOW).expect("non-zero Meta"));
    info.max_completion_tokens = wire.and_then(MetaWireModel::max_output_tokens);
    info.temperature = None;
    info.top_p = None;

    let modalities = resolved_modalities(wire);
    let accepts_images = modalities
        .iter()
        .any(|modality| modality.eq_ignore_ascii_case("image"));
    info.input_modalities = modalities.clone();
    info.accepts_images = Some(accepts_images);
    info.apply_patch_tool_type = Some("freeform".to_owned());
    info.wire_capabilities = ModelWireCapabilities {
        supports_encrypted_reasoning: Some(true),
        supports_structured_outputs: Some(true),
        supports_prompt_cache_key: Some(true),
        prompt_cache_ttl: Some("24h".to_owned()),
        tool_search: Some(ToolSearchCapability::OpenAiResponsesToolSearch),
        input_modalities: modalities,
        ..Default::default()
    };

    info.supports_reasoning_effort = true;
    info.reasoning_efforts = meta_reasoning_efforts(supports_max_effort, default_effort);
    info.reasoning_effort = Some(default_effort);
    info.supports_reasoning_summary_parameter = true;
    info.default_reasoning_summary = ReasoningSummary::Auto;
    info.supports_backend_search = true;
    info.supported_in_api = true;

    ModelEntry {
        info,
        api_key: None,
        env_key: Some(env_keys()),
        auth_provider: None,
        api_base_url: None,
    }
}

fn curated_model_entry(
    curated: &CuratedMetaModel,
    base_url: &str,
    wire: Option<&MetaWireModel>,
) -> ModelEntry {
    let name = wire
        .and_then(MetaWireModel::display_name)
        .unwrap_or_else(|| curated.name.to_owned());
    let description = wire
        .and_then(MetaWireModel::non_empty_description)
        .or_else(|| Some(curated.description.to_owned()));
    build_meta_model_entry(
        curated.key,
        curated.slug,
        name,
        description,
        base_url,
        curated.context_window,
        curated.supports_max_effort,
        curated.default_effort,
        wire,
    )
}

fn dynamic_model_entry(wire: &MetaWireModel, base_url: &str) -> ModelEntry {
    let slug = wire.id.trim();
    let key = format!("meta:{slug}");
    let name = wire
        .display_name()
        .unwrap_or_else(|| humanize_meta_model_name(slug));
    let description = wire
        .non_empty_description()
        .or_else(|| Some(format!("Meta's {name} multimodal reasoning model")));
    build_meta_model_entry(
        &key,
        slug,
        name,
        description,
        base_url,
        DEFAULT_META_CONTEXT_WINDOW,
        dynamic_model_supports_max_effort(slug),
        dynamic_model_default_effort(slug),
        Some(wire),
    )
}

#[derive(Clone, Debug)]
pub(crate) struct MetaModelsCatalog {
    entries: IndexMap<String, ModelEntry>,
    credential_fingerprint: String,
    authoritative: bool,
}

impl MetaModelsCatalog {
    fn fallback(base_url: &str, api_key: &str) -> Self {
        let entries = CURATED_META_MODELS
            .iter()
            .map(|curated| {
                (
                    curated.key.to_owned(),
                    curated_model_entry(curated, base_url, None),
                )
            })
            .collect();
        Self {
            entries,
            credential_fingerprint: credential_fingerprint(api_key),
            authoritative: false,
        }
    }

    pub(crate) fn entries(&self) -> IndexMap<String, ModelEntry> {
        self.entries.clone()
    }

    pub(crate) fn is_authoritative(&self) -> bool {
        self.authoritative && !self.entries.is_empty()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MetaModelsClient {
    http: crate::lazy_http::LazyHttpClient,
    base_url: String,
}

impl MetaModelsClient {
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

    pub(crate) async fn query(&self) -> anyhow::Result<Option<MetaModelsCatalog>> {
        let Some(api_key) = api_key_for_base_url(&self.base_url) else {
            return Ok(None);
        };
        Ok(Some(self.query_with_fallback(&api_key).await))
    }

    async fn query_with_fallback(&self, api_key: &str) -> MetaModelsCatalog {
        match self.query_with_key(api_key).await {
            Ok(catalog) if !catalog.entries.is_empty() => catalog,
            Ok(_) => {
                tracing::warn!(
                    "Meta models response contained no supported chat models; using curated fallback catalog"
                );
                MetaModelsCatalog::fallback(&self.base_url, api_key)
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    "Meta models request failed; using curated fallback catalog"
                );
                MetaModelsCatalog::fallback(&self.base_url, api_key)
            }
        }
    }

    pub(crate) fn has_usable_api_key(&self) -> bool {
        api_key_for_base_url(&self.base_url).is_some()
    }

    pub(crate) fn catalog_matches_current_credential(&self, catalog: &MetaModelsCatalog) -> bool {
        catalog_matches_key(catalog, api_key_for_base_url(&self.base_url).as_deref())
    }

    async fn query_with_key(&self, api_key: &str) -> anyhow::Result<MetaModelsCatalog> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let response = self
            .http
            .client()
            .get(&url)
            .timeout(META_MODELS_REQUEST_TIMEOUT)
            .bearer_auth(api_key)
            .send()
            .await
            .with_context(|| format!("Meta models request to {url} failed"))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "Meta models request returned {status}: {}",
                safe_error_excerpt(&body, api_key)
            ));
        }
        let wire: MetaModelsResponse = response
            .json()
            .await
            .context("Meta models response was invalid")?;
        Ok(self.catalog_from_wire(wire, api_key))
    }

    fn catalog_from_wire(&self, wire: MetaModelsResponse, api_key: &str) -> MetaModelsCatalog {
        let mut by_slug: HashMap<String, &MetaWireModel> = HashMap::new();
        let mut ordered_slugs: Vec<String> = Vec::new();
        for model in &wire.data {
            let slug = model.id.trim();
            if slug.is_empty() || !is_supported_meta_chat_model(slug) {
                continue;
            }
            let lower = slug.to_ascii_lowercase();
            if by_slug.insert(lower.clone(), model).is_none() {
                ordered_slugs.push(lower);
            }
        }

        let mut entries = IndexMap::new();
        let mut emitted = HashSet::new();
        for curated in &CURATED_META_MODELS {
            let lower = curated.slug.to_ascii_lowercase();
            if let Some(wire_model) = by_slug.get(&lower).copied() {
                entries.insert(
                    curated.key.to_owned(),
                    curated_model_entry(curated, &self.base_url, Some(wire_model)),
                );
                emitted.insert(lower);
            }
        }
        for lower in ordered_slugs {
            if emitted.contains(&lower) {
                continue;
            }
            if let Some(wire_model) = by_slug.get(&lower).copied() {
                let entry = dynamic_model_entry(wire_model, &self.base_url);
                let key = entry
                    .info
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("meta:{}", wire_model.id.trim()));
                entries.insert(key, entry);
                emitted.insert(lower);
            }
        }

        MetaModelsCatalog {
            entries,
            credential_fingerprint: credential_fingerprint(api_key),
            authoritative: true,
        }
    }
}

fn effort_option(
    value: ReasoningEffort,
    description: &str,
    default: bool,
) -> ReasoningEffortOption {
    ReasoningEffortOption {
        id: value.as_str().to_owned(),
        value,
        label: match value {
            ReasoningEffort::Minimal => "Minimal",
            ReasoningEffort::Low => "Low",
            ReasoningEffort::Medium => "Medium",
            ReasoningEffort::High => "High",
            ReasoningEffort::Xhigh => "XHigh",
            ReasoningEffort::Max => "Max",
            _ => unreachable!("Meta exposes only minimal/low/medium/high/xhigh/max"),
        }
        .to_owned(),
        description: Some(description.to_owned()),
        default,
    }
}

fn meta_reasoning_efforts(
    supports_max_effort: bool,
    default_effort: ReasoningEffort,
) -> Vec<ReasoningEffortOption> {
    let mut options = vec![
        effort_option(
            ReasoningEffort::Minimal,
            "Minimal reasoning effort for fast responses",
            default_effort == ReasoningEffort::Minimal,
        ),
        effort_option(
            ReasoningEffort::Low,
            "Faster responses with lighter reasoning",
            default_effort == ReasoningEffort::Low,
        ),
        effort_option(
            ReasoningEffort::Medium,
            "Balanced reasoning depth for everyday tasks",
            default_effort == ReasoningEffort::Medium,
        ),
        effort_option(
            ReasoningEffort::High,
            "Greater reasoning depth for complex problems",
            default_effort == ReasoningEffort::High,
        ),
        effort_option(
            ReasoningEffort::Xhigh,
            "Extra-high reasoning depth for difficult tasks",
            default_effort == ReasoningEffort::Xhigh,
        ),
    ];
    if supports_max_effort {
        options.push(effort_option(
            ReasoningEffort::Max,
            "Maximum reasoning depth for long-horizon tasks",
            default_effort == ReasoningEffort::Max,
        ));
    }
    options
}

fn safe_error_excerpt(body: &str, api_key: &str) -> String {
    let sanitized = body
        .replace(api_key, "[REDACTED]")
        .replace(['\r', '\n'], " ");
    sanitized.chars().take(512).collect()
}

#[derive(Debug, Deserialize)]
struct MetaModelsResponse {
    #[serde(default)]
    data: Vec<MetaWireModel>,
}

#[derive(Debug, Default, Deserialize)]
struct MetaWireModel {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    context_window: Option<u64>,
    #[serde(default)]
    context_length: Option<u64>,
    #[serde(default)]
    max_context_length: Option<u64>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    input_modalities: Option<Vec<String>>,
}

impl MetaWireModel {
    fn display_name(&self) -> Option<String> {
        self.display_name
            .as_deref()
            .or(self.name.as_deref())
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    }

    fn non_empty_description(&self) -> Option<String> {
        self.description
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    }

    fn context_window(&self) -> Option<u64> {
        [
            self.context_window,
            self.context_length,
            self.max_context_length,
        ]
        .into_iter()
        .flatten()
        .find(|&value| value > 0)
    }

    fn max_output_tokens(&self) -> Option<u32> {
        [self.max_output_tokens, self.max_completion_tokens]
            .into_iter()
            .flatten()
            .find(|&value| value > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Json, Router,
        extract::State,
        http::{HeaderMap, StatusCode},
        routing::get,
    };
    use std::sync::{Arc, Mutex};

    fn wire_id(id: &str) -> MetaWireModel {
        MetaWireModel {
            id: id.to_owned(),
            ..Default::default()
        }
    }

    #[test]
    fn trusted_hosts_are_provider_scoped() {
        assert!(is_trusted_api_base_url(META_API_BASE_URL));
        assert!(is_trusted_api_base_url("https://api.meta.ai/v1"));
        assert!(!is_trusted_api_base_url("http://api.meta.ai/v1"));
        assert!(!is_trusted_api_base_url("https://api.x.ai/v1"));
        assert!(!is_trusted_api_base_url("https://meta.example/v1"));
    }

    #[test]
    fn stored_keys_never_leave_owned_hosts() {
        let stored = Some("meta-stored-secret".to_owned());
        assert_eq!(
            select_api_key(META_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("meta-stored-secret")
        );
        assert_eq!(
            select_api_key("https://proxy.example/v1", None, stored),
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
    fn environment_api_key_supports_meta_and_model_api_key_alias() {
        assert_eq!(
            env_keys().names(),
            vec![META_API_KEY_ENV, MODEL_API_KEY_ENV]
        );
        assert_eq!(env_keys().primary(), Some(META_API_KEY_ENV));

        assert_eq!(
            environment_api_key_with(|name| match name {
                "META_API_KEY" => Some("meta-primary".to_owned()),
                "MODEL_API_KEY" => Some("meta-alias".to_owned()),
                _ => None,
            })
            .as_deref(),
            Some("meta-primary")
        );
        assert_eq!(
            environment_api_key_with(|name| match name {
                "META_API_KEY" => Some("   ".to_owned()),
                "MODEL_API_KEY" => Some("  meta-alias  ".to_owned()),
                _ => None,
            })
            .as_deref(),
            Some("meta-alias")
        );
        assert_eq!(environment_api_key_with(|_| None), None);
    }

    #[test]
    fn wire_catalog_preserves_curated_capabilities_and_filters_non_chat_models() {
        let client = MetaModelsClient::with_base_url(META_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            MetaModelsResponse {
                data: vec![
                    wire_id("muse-wonder-1.0"),
                    wire_id("muse-spark-1.3"),
                    wire_id("muse-spark-1.3-contributor"),
                    wire_id("muse-ember-1.0"),
                    wire_id("muse-spark-1.2"),
                    wire_id("muse-spark-1.2-contributor"),
                    wire_id("muse-spark-1.1"),
                    wire_id("muse-spark-1.4"),
                    wire_id("muse-image-1.0"),
                    wire_id("muse-voice-transcribe-1.0"),
                    wire_id("sam-3.1"),
                    wire_id("future-unknown"),
                ],
            },
            "catalog-key",
        );
        assert!(catalog.is_authoritative());
        let entries = catalog.entries();
        assert_eq!(entries.len(), 8);
        assert!(!entries.contains_key("meta:muse-image-1.0"));
        assert!(!entries.contains_key("meta:muse-voice-transcribe-1.0"));
        assert!(!entries.contains_key("meta:sam-3.1"));
        assert!(!entries.contains_key("meta:future-unknown"));

        let wonder = &entries["meta:muse-wonder-1.0"];
        assert_eq!(wonder.info.provider, ModelProvider::Meta);
        assert_eq!(wonder.info.api_backend, ApiBackend::Responses);
        assert_eq!(wonder.info.context_window.get(), 1_048_576);
        assert!(wonder.info.supports_backend_search);
        assert_eq!(
            wonder.info.apply_patch_tool_type.as_deref(),
            Some("freeform")
        );
        assert_eq!(wonder.info.accepts_images, Some(true));
        assert_eq!(
            wonder.info.input_modalities,
            vec!["text", "image", "audio", "video", "pdf"]
        );
        assert_eq!(wonder.info.reasoning_effort, Some(ReasoningEffort::Max));
        assert_eq!(
            wonder
                .info
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::Minimal,
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
                ReasoningEffort::Xhigh,
                ReasoningEffort::Max,
            ]
        );
        assert_eq!(
            wonder.env_key.as_ref().map(EnvKeys::names),
            Some(vec![META_API_KEY_ENV, MODEL_API_KEY_ENV])
        );

        let spark_13 = &entries["meta:muse-spark-1.3"];
        assert_eq!(spark_13.info.reasoning_effort, Some(ReasoningEffort::High));
        assert!(
            spark_13
                .info
                .reasoning_efforts
                .iter()
                .any(|option| option.value == ReasoningEffort::Max)
        );

        let ember = &entries["meta:muse-ember-1.0"];
        assert_eq!(ember.info.reasoning_effort, Some(ReasoningEffort::Max));
        assert!(
            ember
                .info
                .reasoning_efforts
                .iter()
                .any(|option| option.value == ReasoningEffort::Max)
        );

        for capped_key in [
            "meta:muse-spark-1.3-contributor",
            "meta:muse-spark-1.2",
            "meta:muse-spark-1.2-contributor",
            "meta:muse-spark-1.1",
        ] {
            let model = &entries[capped_key];
            assert_eq!(model.info.context_window.get(), 1_048_576);
            assert_eq!(model.info.reasoning_effort, Some(ReasoningEffort::High));
            assert_eq!(
                model
                    .info
                    .reasoning_efforts
                    .iter()
                    .map(|option| option.value)
                    .collect::<Vec<_>>(),
                vec![
                    ReasoningEffort::Minimal,
                    ReasoningEffort::Low,
                    ReasoningEffort::Medium,
                    ReasoningEffort::High,
                    ReasoningEffort::Xhigh,
                ],
                "capped efforts for {capped_key}"
            );
        }

        let future_spark = &entries["meta:muse-spark-1.4"];
        assert_eq!(future_spark.info.name.as_deref(), Some("Muse Spark 1.4"));
        assert_eq!(
            future_spark.info.reasoning_effort,
            Some(ReasoningEffort::High)
        );
        assert!(
            future_spark
                .info
                .reasoning_efforts
                .iter()
                .any(|option| option.value == ReasoningEffort::Max)
        );
    }

    #[test]
    fn wire_catalog_honors_live_limits_and_modalities() {
        let client = MetaModelsClient::with_base_url(META_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            MetaModelsResponse {
                data: vec![MetaWireModel {
                    id: "muse-wonder-1.0".to_owned(),
                    context_window: Some(2_097_152),
                    max_output_tokens: Some(65_536),
                    input_modalities: Some(vec!["TEXT".to_owned(), "Image".to_owned()]),
                    ..Default::default()
                }],
            },
            "live-key",
        );
        let wonder = &catalog.entries()["meta:muse-wonder-1.0"];
        assert_eq!(wonder.info.context_window.get(), 2_097_152);
        assert_eq!(wonder.info.max_completion_tokens, Some(65_536));
        assert_eq!(wonder.info.input_modalities, vec!["text", "image"]);
        assert_eq!(wonder.info.accepts_images, Some(true));
    }

    #[test]
    fn fallback_catalog_binds_credential_fingerprint_and_is_non_authoritative() {
        let fallback = MetaModelsCatalog::fallback(META_API_BASE_URL, "meta-key-a");
        assert!(!fallback.is_authoritative());
        assert_eq!(fallback.entries().len(), CURATED_META_MODELS.len());
        assert!(catalog_matches_key(&fallback, Some("meta-key-a")));
        assert!(!catalog_matches_key(&fallback, Some("meta-key-b")));
        assert!(!catalog_matches_key(&fallback, None));
    }

    #[test]
    fn error_excerpt_redacts_a_reflected_credential() {
        let excerpt =
            safe_error_excerpt("request rejected for meta-canary\ntry again", "meta-canary");
        assert_eq!(excerpt, "request rejected for [REDACTED] try again");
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
                "data": [{"id": "muse-spark-1.3"}, {"id": "muse-spark-1.2"}]
            }))
        }

        let capture = RequestCapture::default();
        let app = Router::new()
            .route("/models", get(models))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = MetaModelsClient::with_base_url(format!("http://{address}"));
        let catalog = client.query_with_key("meta-query-canary").await.unwrap();
        assert!(catalog.is_authoritative());
        assert!(catalog.entries().contains_key("meta:muse-spark-1.3"));
        assert!(catalog.entries().contains_key("meta:muse-spark-1.2"));
        assert!(catalog_matches_key(&catalog, Some("meta-query-canary")));
        assert_eq!(
            capture.0.lock().unwrap().as_deref(),
            Some("Bearer meta-query-canary")
        );
    }

    #[tokio::test]
    async fn model_query_falls_back_to_credentialed_curated_catalog_when_unavailable() {
        async fn unavailable() -> StatusCode {
            StatusCode::SERVICE_UNAVAILABLE
        }

        async fn non_chat_only() -> Json<serde_json::Value> {
            Json(serde_json::json!({
                "object": "list",
                "data": [{"id": "muse-image-1.0"}, {"id": "sam-3.1"}]
            }))
        }

        let failing_app = Router::new().route("/models", get(unavailable));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let failing_addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, failing_app).await.unwrap() });

        let client = MetaModelsClient::with_base_url(format!("http://{failing_addr}"));
        let fallback = client.query_with_fallback("meta-fallback-canary").await;
        assert!(!fallback.is_authoritative());
        assert_eq!(fallback.entries().len(), CURATED_META_MODELS.len());
        assert!(fallback.entries().contains_key("meta:muse-wonder-1.0"));
        assert!(fallback.entries().contains_key("meta:muse-ember-1.0"));
        assert!(catalog_matches_key(&fallback, Some("meta-fallback-canary")));
        assert!(!catalog_matches_key(&fallback, Some("other-key")));

        let non_chat_app = Router::new().route("/models", get(non_chat_only));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let non_chat_addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, non_chat_app).await.unwrap() });

        let client = MetaModelsClient::with_base_url(format!("http://{non_chat_addr}"));
        let fallback = client.query_with_fallback("meta-fallback-canary").await;
        assert!(!fallback.is_authoritative());
        assert_eq!(fallback.entries().len(), CURATED_META_MODELS.len());
        assert!(catalog_matches_key(&fallback, Some("meta-fallback-canary")));
    }
}
