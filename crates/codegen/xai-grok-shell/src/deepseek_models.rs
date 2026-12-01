//! Provider-isolated DeepSeek direct model discovery.
//!
//! DeepSeek serves stateless Responses, Chat Completions, and Anthropic
//! Messages endpoints on `api.deepseek.com`. The provider's `/models` endpoint
//! is authoritative for the direct-model partition and overlays live capability
//! metadata (`context_window`, `max_output_tokens`, `input_modalities`,
//! `effort`, `api_capabilities`) onto curated entries; unknown future model ids
//! fail closed until their limits and capabilities are reviewed here.

use crate::agent::config::{EnvKeys, ModelEntry, ModelInfo};
use anyhow::{Context, anyhow};
use indexmap::IndexMap;
use serde::Deserialize;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::time::Duration;
use url::Url;
use xai_grok_sampling_types::{
    ApiBackend, ModelProvider, ReasoningEffort, ReasoningEffortOption, ToolMode,
    ToolSearchCapability,
};

pub const DEEPSEEK_API_BASE_URL: &str = "https://api.deepseek.com";
pub const DEEPSEEK_API_BASE_URL_ENV: &str = "OPENGROK_DEEPSEEK_API_BASE_URL";
pub const DEEPSEEK_API_KEY_ENV: &str = "DEEPSEEK_API_KEY";
/// DeepSeek's documented HTTP request-body limit (48 MiB).
pub const DEEPSEEK_MAX_REQUEST_BYTES: u64 = 48 * 1024 * 1024;
const DEEPSEEK_MODELS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug)]
pub struct CuratedDeepSeekModel {
    pub key: &'static str,
    pub slug: &'static str,
    pub legacy_slugs: &'static [&'static str],
    pub name: &'static str,
    pub description: &'static str,
    pub context_window: u64,
    pub max_output_tokens: u32,
    pub max_request_bytes: u64,
    pub api_backend: ApiBackend,
    pub supports_backend_search: bool,
    pub input_modalities: &'static [&'static str],
    pub apply_patch_tool_type: Option<&'static str>,
    pub supports_reasoning_effort: bool,
    pub supports_non_thinking_effort: bool,
    pub tool_search: ToolSearchCapability,
}

pub const CURATED_DEEPSEEK_MODELS: [CuratedDeepSeekModel; 2] = [
    CuratedDeepSeekModel {
        key: "deepseek:deepseek-v4-pro",
        slug: "deepseek-v4-pro",
        legacy_slugs: &[],
        name: "DeepSeek V4 Pro",
        description: "DeepSeek-V4-Pro through the direct DeepSeek Responses API (text-only, native web search)",
        context_window: 1_048_576,
        max_output_tokens: 393_216,
        max_request_bytes: DEEPSEEK_MAX_REQUEST_BYTES,
        api_backend: ApiBackend::Responses,
        supports_backend_search: true,
        input_modalities: &["text"],
        apply_patch_tool_type: Some("freeform"),
        supports_reasoning_effort: true,
        supports_non_thinking_effort: true,
        tool_search: ToolSearchCapability::ClientSideOnly,
    },
    CuratedDeepSeekModel {
        key: "deepseek:deepseek-flash",
        slug: "deepseek-flash",
        legacy_slugs: &["deepseek-v4-flash", "deepseek-v4-flash-vision-exp"],
        name: "DeepSeek V4.1 Flash",
        description: "DeepSeek-V4.1-Flash through the direct DeepSeek Responses API (vision capable)",
        context_window: 1_048_576,
        max_output_tokens: 393_216,
        max_request_bytes: DEEPSEEK_MAX_REQUEST_BYTES,
        api_backend: ApiBackend::Responses,
        supports_backend_search: false,
        input_modalities: &["text", "image"],
        apply_patch_tool_type: Some("freeform"),
        supports_reasoning_effort: true,
        supports_non_thinking_effort: true,
        tool_search: ToolSearchCapability::OpenAiResponsesToolSearch,
    },
];

/// Legacy direct DeepSeek slugs discontinued on `api.deepseek.com` in July
/// 2026, retained only when an older proxy/deployment still advertises them in
/// `/models`. Unknown future slugs remain fail-closed.
const LEGACY_DEEPSEEK_MODELS: [CuratedDeepSeekModel; 2] = [
    CuratedDeepSeekModel {
        key: "deepseek:deepseek-chat",
        slug: "deepseek-chat",
        legacy_slugs: &[],
        name: "DeepSeek Chat",
        description: "Legacy DeepSeek Chat model through the direct DeepSeek Chat Completions API",
        context_window: 131_072,
        max_output_tokens: 8_192,
        max_request_bytes: DEEPSEEK_MAX_REQUEST_BYTES,
        api_backend: ApiBackend::ChatCompletions,
        supports_backend_search: false,
        input_modalities: &["text"],
        apply_patch_tool_type: None,
        supports_reasoning_effort: false,
        supports_non_thinking_effort: false,
        tool_search: ToolSearchCapability::ClientSideOnly,
    },
    CuratedDeepSeekModel {
        key: "deepseek:deepseek-reasoner",
        slug: "deepseek-reasoner",
        legacy_slugs: &[],
        name: "DeepSeek Reasoner",
        description: "Legacy DeepSeek Reasoner model through the direct DeepSeek Chat Completions API",
        context_window: 131_072,
        max_output_tokens: 65_536,
        max_request_bytes: DEEPSEEK_MAX_REQUEST_BYTES,
        api_backend: ApiBackend::ChatCompletions,
        supports_backend_search: false,
        input_modalities: &["text"],
        apply_patch_tool_type: None,
        supports_reasoning_effort: true,
        supports_non_thinking_effort: false,
        tool_search: ToolSearchCapability::ClientSideOnly,
    },
];

pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    url.scheme() == "https" && url.host_str() == Some("api.deepseek.com")
}

pub fn api_base_url() -> String {
    std::env::var(DEEPSEEK_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| DEEPSEEK_API_BASE_URL.to_owned())
}

fn environment_api_key() -> Option<String> {
    std::env::var(DEEPSEEK_API_KEY_ENV)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

pub fn environment_api_key_is_configured() -> bool {
    environment_api_key().is_some()
}

fn stored_api_key() -> Option<String> {
    crate::auth::read_provider_api_key(
        &crate::util::grok_home::grok_home(),
        ModelProvider::DeepSeek,
    )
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

fn model_entry_from_wire(
    curated: &CuratedDeepSeekModel,
    wire: &DeepSeekWireModel,
    base_url: &str,
) -> ModelEntry {
    let mut info = ModelInfo::fallback(curated.key);
    info.id = Some(curated.key.to_owned());
    info.model = wire.id.trim().to_owned();
    info.base_url = base_url.trim_end_matches('/').to_owned();
    info.name = wire
        .name
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .or_else(|| Some(curated.name.to_owned()));
    info.description = Some(curated.description.to_owned());
    info.context_window = wire
        .context_window
        .and_then(NonZeroU64::new)
        .unwrap_or_else(|| {
            NonZeroU64::new(curated.context_window).expect("non-zero DeepSeek context window")
        });
    info.max_completion_tokens = wire
        .max_output_tokens
        .filter(|&tokens| tokens > 0)
        .or(Some(curated.max_output_tokens));
    info.max_request_bytes = NonZeroU64::new(curated.max_request_bytes);
    info.api_backend = curated.api_backend;
    info.provider = ModelProvider::DeepSeek;
    info.tool_mode = Some(ToolMode::Direct);

    let input_modalities = resolve_input_modalities(curated, wire.input_modalities.as_deref());
    let accepts_images = input_modalities
        .iter()
        .any(|modality| modality.eq_ignore_ascii_case("image"));
    info.input_modalities = input_modalities.clone();
    info.accepts_images = Some(accepts_images);
    info.apply_patch_tool_type = curated.apply_patch_tool_type.map(str::to_owned);
    info.supports_backend_search = curated.supports_backend_search;
    info.supports_reasoning_summary_parameter = false;

    let (supports_reasoning_effort, reasoning_efforts, default_effort) =
        resolve_reasoning_efforts(curated, wire.effort.as_ref());
    info.supports_reasoning_effort = supports_reasoning_effort;
    info.reasoning_efforts = reasoning_efforts;
    info.reasoning_effort = default_effort;

    info.wire_capabilities.supports_encrypted_reasoning = Some(false);
    info.wire_capabilities.tool_search =
        Some(resolve_tool_search(curated, wire.api_capabilities.as_ref()));
    info.wire_capabilities.input_modalities = input_modalities;
    info.supported_in_api = true;

    ModelEntry {
        info,
        api_key: None,
        env_key: Some(EnvKeys::single(DEEPSEEK_API_KEY_ENV)),
        auth_provider: None,
        api_base_url: None,
    }
}

fn resolve_input_modalities(
    curated: &CuratedDeepSeekModel,
    wire_modalities: Option<&[String]>,
) -> Vec<String> {
    let mut normalized = Vec::new();
    if let Some(modalities) = wire_modalities {
        for modality in modalities {
            let token = modality.trim().to_ascii_lowercase();
            if !token.is_empty() && !normalized.contains(&token) {
                normalized.push(token);
            }
        }
    }
    if normalized.is_empty() {
        curated
            .input_modalities
            .iter()
            .map(|modality| (*modality).to_owned())
            .collect()
    } else {
        normalized
    }
}

fn resolve_tool_search(
    curated: &CuratedDeepSeekModel,
    api_capabilities: Option<&DeepSeekWireApiCapabilities>,
) -> ToolSearchCapability {
    if curated.api_backend != ApiBackend::Responses {
        return ToolSearchCapability::ClientSideOnly;
    }
    match api_capabilities
        .and_then(|caps| caps.anthropic_messages.as_ref())
        .and_then(|messages| messages.tool_update.as_deref())
        .map(str::trim)
    {
        Some(mode) if mode.eq_ignore_ascii_case("addition-only") => {
            ToolSearchCapability::OpenAiResponsesToolSearch
        }
        Some(mode) if mode.eq_ignore_ascii_case("leading-only") => {
            ToolSearchCapability::ClientSideOnly
        }
        _ => curated.tool_search,
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DeepSeekModelsCatalog {
    entries: IndexMap<String, ModelEntry>,
    credential_fingerprint: String,
}

impl DeepSeekModelsCatalog {
    pub(crate) fn entries(&self) -> IndexMap<String, ModelEntry> {
        self.entries.clone()
    }

    pub(crate) fn is_authoritative(&self) -> bool {
        !self.entries.is_empty()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DeepSeekModelsClient {
    http: crate::lazy_http::LazyHttpClient,
    base_url: String,
}

impl DeepSeekModelsClient {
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

    pub(crate) async fn query(&self) -> anyhow::Result<Option<DeepSeekModelsCatalog>> {
        let Some(api_key) = api_key_for_base_url(&self.base_url) else {
            return Ok(None);
        };
        self.query_with_key(&api_key).await.map(Some)
    }

    pub(crate) fn has_usable_api_key(&self) -> bool {
        api_key_for_base_url(&self.base_url).is_some()
    }

    pub(crate) fn catalog_matches_current_credential(
        &self,
        catalog: &DeepSeekModelsCatalog,
    ) -> bool {
        api_key_for_base_url(&self.base_url)
            .map(|key| credential_fingerprint(&key))
            .is_some_and(|fingerprint| fingerprint == catalog.credential_fingerprint)
    }

    async fn query_with_key(&self, api_key: &str) -> anyhow::Result<DeepSeekModelsCatalog> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let response = self
            .http
            .client()
            .get(&url)
            .timeout(DEEPSEEK_MODELS_REQUEST_TIMEOUT)
            .bearer_auth(api_key)
            .send()
            .await
            .with_context(|| format!("DeepSeek models request to {url} failed"))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "DeepSeek models request returned {status}: {}",
                safe_error_excerpt(&body, api_key)
            ));
        }
        let wire: DeepSeekModelsResponse = response
            .json()
            .await
            .context("DeepSeek models response was invalid")?;
        Ok(self.catalog_from_wire(wire, api_key))
    }

    fn catalog_from_wire(
        &self,
        wire: DeepSeekModelsResponse,
        api_key: &str,
    ) -> DeepSeekModelsCatalog {
        let mut available = HashMap::new();
        for model in wire.data {
            let trimmed = model.id.trim();
            if trimmed.is_empty() {
                continue;
            }
            available
                .entry(trimmed.to_ascii_lowercase())
                .or_insert(model);
        }

        let entries = CURATED_DEEPSEEK_MODELS
            .iter()
            .chain(LEGACY_DEEPSEEK_MODELS.iter())
            .filter_map(|curated| {
                let wire_model = available.get(curated.slug).or_else(|| {
                    curated
                        .legacy_slugs
                        .iter()
                        .find_map(|alias| available.get(*alias))
                })?;
                Some((
                    curated.key.to_owned(),
                    model_entry_from_wire(curated, wire_model, &self.base_url),
                ))
            })
            .collect();
        DeepSeekModelsCatalog {
            entries,
            credential_fingerprint: credential_fingerprint(api_key),
        }
    }
}

fn parse_deepseek_effort_level(raw: &str) -> Option<ReasoningEffort> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" => Some(ReasoningEffort::None),
        "minimal" | "low" => Some(ReasoningEffort::Low),
        "medium" | "high" | "xhigh" => Some(ReasoningEffort::High),
        "max" | "ultra" => Some(ReasoningEffort::Max),
        _ => None,
    }
}

fn deepseek_effort_option(value: ReasoningEffort, default: bool) -> ReasoningEffortOption {
    let (label, description) = match value {
        ReasoningEffort::None => ("None", "Disable thinking for faster responses"),
        ReasoningEffort::Low => ("Low", "Faster responses with lighter reasoning"),
        ReasoningEffort::High => ("High", "DeepSeek's default reasoning level"),
        ReasoningEffort::Max => ("Max", "Maximum reasoning depth for difficult tasks"),
        _ => unreachable!("DeepSeek exposes only none/low/high/max"),
    };
    ReasoningEffortOption {
        id: value.as_str().to_owned(),
        value,
        label: label.to_owned(),
        description: Some(description.to_owned()),
        default,
    }
}

fn resolve_reasoning_efforts(
    curated: &CuratedDeepSeekModel,
    wire_effort: Option<&DeepSeekWireEffort>,
) -> (bool, Vec<ReasoningEffortOption>, Option<ReasoningEffort>) {
    let mut levels = Vec::new();
    if let Some(supported) = wire_effort.and_then(|effort| effort.supported_levels.as_deref()) {
        for raw in supported {
            if let Some(level) = parse_deepseek_effort_level(raw)
                && !levels.contains(&level)
            {
                levels.push(level);
            }
        }
    }

    if levels.is_empty() {
        if !curated.supports_reasoning_effort {
            return (false, Vec::new(), None);
        }
        if curated.supports_non_thinking_effort {
            levels.push(ReasoningEffort::None);
        }
        levels.extend([
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Max,
        ]);
    } else if curated.supports_non_thinking_effort && !levels.contains(&ReasoningEffort::None) {
        levels.insert(0, ReasoningEffort::None);
    }

    let wire_default = wire_effort
        .and_then(|effort| effort.default_level.as_deref())
        .and_then(parse_deepseek_effort_level)
        .filter(|level| levels.contains(level));
    let default = wire_default
        .or_else(|| {
            levels
                .contains(&ReasoningEffort::High)
                .then_some(ReasoningEffort::High)
        })
        .or_else(|| {
            levels
                .iter()
                .copied()
                .find(|level| *level != ReasoningEffort::None)
        })
        .or_else(|| levels.first().copied());

    let options = levels
        .into_iter()
        .map(|level| deepseek_effort_option(level, default == Some(level)))
        .collect();
    (true, options, default)
}

fn safe_error_excerpt(body: &str, api_key: &str) -> String {
    let sanitized = body
        .replace(api_key, "[REDACTED]")
        .replace(['\r', '\n'], " ");
    sanitized.chars().take(512).collect()
}

#[derive(Debug, Deserialize)]
struct DeepSeekModelsResponse {
    #[serde(default)]
    data: Vec<DeepSeekWireModel>,
}

#[derive(Debug, Default, Deserialize)]
struct DeepSeekWireModel {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    context_window: Option<u64>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    input_modalities: Option<Vec<String>>,
    #[serde(default)]
    effort: Option<DeepSeekWireEffort>,
    #[serde(default)]
    api_capabilities: Option<DeepSeekWireApiCapabilities>,
}

#[derive(Debug, Default, Deserialize)]
struct DeepSeekWireEffort {
    #[serde(default)]
    supported_levels: Option<Vec<String>>,
    #[serde(default)]
    default_level: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct DeepSeekWireApiCapabilities {
    #[serde(default)]
    anthropic_messages: Option<DeepSeekWireAnthropicCapabilities>,
}

#[derive(Debug, Default, Deserialize)]
struct DeepSeekWireAnthropicCapabilities {
    #[serde(default)]
    tool_update: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::State, http::HeaderMap, routing::get};
    use std::sync::{Arc, Mutex};

    #[test]
    fn trusted_hosts_are_provider_scoped() {
        assert!(is_trusted_api_base_url(DEEPSEEK_API_BASE_URL));
        assert!(is_trusted_api_base_url("https://api.deepseek.com/v1"));
        assert!(!is_trusted_api_base_url("http://api.deepseek.com"));
        assert!(!is_trusted_api_base_url("https://api.x.ai/v1"));
        assert!(!is_trusted_api_base_url("https://deepseek.example/v1"));
    }

    #[test]
    fn stored_keys_never_leave_owned_hosts() {
        let stored = Some("deepseek-stored-secret".to_owned());
        assert_eq!(
            select_api_key(DEEPSEEK_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("deepseek-stored-secret")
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
    fn wire_catalog_discovers_deepseek_flash_and_v4_pro_with_live_metadata() {
        let wire: DeepSeekModelsResponse = serde_json::from_value(serde_json::json!({
            "object": "list",
            "data": [
                {
                    "id": "deepseek-flash",
                    "object": "model",
                    "owned_by": "deepseek",
                    "name": "DeepSeek-V4.1-Flash",
                    "context_window": 1048576,
                    "max_output_tokens": 393216,
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text"],
                    "effort": {
                        "supported_levels": ["low", "high", "max"],
                        "default_level": "high"
                    },
                    "api_capabilities": {
                        "anthropic_messages": {
                            "system_prompt_update": "in-history",
                            "tool_update": "addition-only"
                        }
                    }
                },
                {
                    "id": "deepseek-v4-pro",
                    "object": "model",
                    "owned_by": "deepseek",
                    "name": "DeepSeek-V4-Pro",
                    "context_window": 1048576,
                    "max_output_tokens": 393216,
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                    "effort": {
                        "supported_levels": ["low", "high", "max"],
                        "default_level": "high"
                    },
                    "api_capabilities": {
                        "anthropic_messages": {
                            "system_prompt_update": "leading-only",
                            "tool_update": "leading-only"
                        }
                    }
                },
                {
                    "id": "future-unknown",
                    "object": "model"
                }
            ]
        }))
        .expect("live /models payload deserializes");

        let client = DeepSeekModelsClient::with_base_url(DEEPSEEK_API_BASE_URL);
        let catalog = client.catalog_from_wire(wire, "catalog-key");
        let entries = catalog.entries();
        assert_eq!(entries.len(), 2);
        assert!(!entries.contains_key("deepseek:future-unknown"));

        let pro = &entries["deepseek:deepseek-v4-pro"];
        assert_eq!(pro.info.model, "deepseek-v4-pro");
        assert_eq!(pro.info.name.as_deref(), Some("DeepSeek-V4-Pro"));
        assert_eq!(pro.info.provider, ModelProvider::DeepSeek);
        assert_eq!(pro.info.api_backend, ApiBackend::Responses);
        assert_eq!(pro.info.tool_mode, Some(ToolMode::Direct));
        assert_eq!(pro.info.context_window.get(), 1_048_576);
        assert_eq!(pro.info.max_completion_tokens, Some(393_216));
        assert_eq!(
            pro.info.max_request_bytes.map(NonZeroU64::get),
            Some(DEEPSEEK_MAX_REQUEST_BYTES)
        );
        assert!(pro.info.supports_backend_search);
        assert_eq!(pro.info.apply_patch_tool_type.as_deref(), Some("freeform"));
        assert_eq!(pro.info.input_modalities, vec!["text"]);
        assert_eq!(pro.info.accepts_images, Some(false));
        assert!(!pro.info.accepts_images("deepseek:deepseek-v4-pro"));
        assert_eq!(
            pro.info.wire_capabilities.tool_search,
            Some(ToolSearchCapability::ClientSideOnly)
        );
        assert_eq!(
            pro.info.wire_capabilities.supports_encrypted_reasoning,
            Some(false)
        );
        assert!(!pro.info.supports_reasoning_summary_parameter);

        let flash = &entries["deepseek:deepseek-flash"];
        assert_eq!(flash.info.model, "deepseek-flash");
        assert_eq!(flash.info.name.as_deref(), Some("DeepSeek-V4.1-Flash"));
        assert_eq!(flash.info.provider, ModelProvider::DeepSeek);
        assert_eq!(flash.info.api_backend, ApiBackend::Responses);
        assert_eq!(flash.info.tool_mode, Some(ToolMode::Direct));
        assert_eq!(flash.info.context_window.get(), 1_048_576);
        assert_eq!(flash.info.max_completion_tokens, Some(393_216));
        assert_eq!(
            flash.info.max_request_bytes.map(NonZeroU64::get),
            Some(DEEPSEEK_MAX_REQUEST_BYTES)
        );
        assert!(!flash.info.supports_backend_search);
        assert_eq!(
            flash.info.apply_patch_tool_type.as_deref(),
            Some("freeform")
        );
        assert_eq!(flash.info.input_modalities, vec!["text", "image"]);
        assert_eq!(flash.info.accepts_images, Some(true));
        assert!(flash.info.accepts_images("deepseek:deepseek-flash"));
        assert_eq!(
            flash.info.wire_capabilities.tool_search,
            Some(ToolSearchCapability::OpenAiResponsesToolSearch)
        );
        assert!(flash.info.supports_reasoning_effort);
        assert_eq!(flash.info.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(
            flash
                .info
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::None,
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Max,
            ]
        );
        assert_eq!(
            flash.env_key.as_ref().and_then(EnvKeys::primary),
            Some(DEEPSEEK_API_KEY_ENV)
        );
    }

    #[test]
    fn wire_catalog_maps_legacy_flash_and_chat_reasoner_cleanly() {
        let client = DeepSeekModelsClient::with_base_url(DEEPSEEK_API_BASE_URL);

        // Older proxy advertising only legacy `deepseek-v4-flash` still maps
        // to the canonical `deepseek:deepseek-flash` key without dropping Flash.
        let legacy_flash = client.catalog_from_wire(
            DeepSeekModelsResponse {
                data: vec![DeepSeekWireModel {
                    id: "deepseek-v4-flash".to_owned(),
                    ..Default::default()
                }],
            },
            "catalog-key",
        );
        let legacy_entries = legacy_flash.entries();
        assert_eq!(legacy_entries.len(), 1);
        let flash = &legacy_entries["deepseek:deepseek-flash"];
        assert_eq!(flash.info.model, "deepseek-v4-flash");
        assert_eq!(flash.info.name.as_deref(), Some("DeepSeek V4.1 Flash"));
        assert_eq!(flash.info.api_backend, ApiBackend::Responses);
        assert!(!flash.info.supports_backend_search);
        assert_eq!(flash.info.input_modalities, vec!["text", "image"]);
        assert_eq!(flash.info.accepts_images, Some(true));

        // When both canonical and legacy aliases appear, canonical wins with
        // no duplicate picker entries.
        let both = client.catalog_from_wire(
            DeepSeekModelsResponse {
                data: vec![
                    DeepSeekWireModel {
                        id: "deepseek-v4-flash".to_owned(),
                        ..Default::default()
                    },
                    DeepSeekWireModel {
                        id: "deepseek-flash".to_owned(),
                        ..Default::default()
                    },
                ],
            },
            "catalog-key",
        );
        assert_eq!(both.entries().len(), 1);
        assert_eq!(
            both.entries()["deepseek:deepseek-flash"].info.model,
            "deepseek-flash"
        );

        // Legacy `deepseek-chat` and `deepseek-reasoner` stay ChatCompletions
        // and text-only when advertised by an older deployment.
        let legacy = client.catalog_from_wire(
            DeepSeekModelsResponse {
                data: vec![
                    DeepSeekWireModel {
                        id: "deepseek-chat".to_owned(),
                        ..Default::default()
                    },
                    DeepSeekWireModel {
                        id: "deepseek-reasoner".to_owned(),
                        ..Default::default()
                    },
                ],
            },
            "catalog-key",
        );
        let entries = legacy.entries();
        assert_eq!(entries.len(), 2);

        let chat = &entries["deepseek:deepseek-chat"];
        assert_eq!(chat.info.api_backend, ApiBackend::ChatCompletions);
        assert_eq!(chat.info.input_modalities, vec!["text"]);
        assert_eq!(chat.info.accepts_images, Some(false));
        assert!(!chat.info.supports_backend_search);
        assert_eq!(chat.info.apply_patch_tool_type, None);
        assert!(!chat.info.supports_reasoning_effort);

        let reasoner = &entries["deepseek:deepseek-reasoner"];
        assert_eq!(reasoner.info.api_backend, ApiBackend::ChatCompletions);
        assert_eq!(reasoner.info.input_modalities, vec!["text"]);
        assert_eq!(reasoner.info.accepts_images, Some(false));
        assert!(!reasoner.info.supports_backend_search);
        assert_eq!(reasoner.info.apply_patch_tool_type, None);
        assert!(reasoner.info.supports_reasoning_effort);
        assert_eq!(
            reasoner
                .info
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Max,
            ]
        );
    }

    #[test]
    fn wire_catalog_overlays_custom_live_effort_and_limits() {
        let client = DeepSeekModelsClient::with_base_url(DEEPSEEK_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            DeepSeekModelsResponse {
                data: vec![DeepSeekWireModel {
                    id: "deepseek-flash".to_owned(),
                    name: Some("DeepSeek V4.2 Flash".to_owned()),
                    context_window: Some(2_097_152),
                    max_output_tokens: Some(524_288),
                    input_modalities: Some(vec!["TEXT".to_owned(), "image".to_owned()]),
                    effort: Some(DeepSeekWireEffort {
                        supported_levels: Some(vec!["low".to_owned(), "max".to_owned()]),
                        default_level: Some("low".to_owned()),
                    }),
                    api_capabilities: None,
                }],
            },
            "catalog-key",
        );
        let flash = &catalog.entries()["deepseek:deepseek-flash"];
        assert_eq!(flash.info.name.as_deref(), Some("DeepSeek V4.2 Flash"));
        assert_eq!(flash.info.context_window.get(), 2_097_152);
        assert_eq!(flash.info.max_completion_tokens, Some(524_288));
        assert_eq!(flash.info.input_modalities, vec!["text", "image"]);
        assert_eq!(flash.info.reasoning_effort, Some(ReasoningEffort::Low));
        assert_eq!(
            flash
                .info
                .reasoning_efforts
                .iter()
                .map(|option| (option.value, option.default))
                .collect::<Vec<_>>(),
            vec![
                (ReasoningEffort::None, false),
                (ReasoningEffort::Low, true),
                (ReasoningEffort::Max, false),
            ]
        );
    }

    #[test]
    fn error_excerpt_redacts_a_reflected_credential() {
        let excerpt = safe_error_excerpt(
            "request rejected for model-query-canary\ntry again",
            "model-query-canary",
        );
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
                "data": [{"id": "deepseek-flash"}]
            }))
        }

        let capture = RequestCapture::default();
        let app = Router::new()
            .route("/models", get(models))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = DeepSeekModelsClient::with_base_url(format!("http://{address}"));
        let catalog = client.query_with_key("model-query-canary").await.unwrap();
        assert!(catalog.entries().contains_key("deepseek:deepseek-flash"));
        assert_eq!(
            capture.0.lock().unwrap().as_deref(),
            Some("Bearer model-query-canary")
        );
    }
}
