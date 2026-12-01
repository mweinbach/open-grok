//! Provider-isolated Z AI model discovery.
//!
//! Z AI exposes an OpenAI-compatible Chat Completions API (GLM models). The
//! default base URL targets the GLM Coding Plan endpoint; a standard API
//! endpoint and any other host may be selected via the
//! `OPENGROK_ZAI_API_BASE_URL` environment variable.
//!
//! The `/models` response is authoritative when available, so a successful
//! query replaces the catalog with only the ids Z AI returned. When `/models`
//! is unreachable or returns nothing, a curated static fallback list keeps
//! the model picker populated.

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

/// Models known to support Z AI's "thinking mode" / reasoning. The dynamic
/// `/models` response carries no capability flag, so reasoning exposure is
/// decided from this curated set by model id (case-insensitive prefix match).
const KNOWN_REASONING_MODEL_PREFIXES: &[&str] =
    &["glm-4.5", "glm-4.6", "glm-4.7", "glm-4-32b", "glm-5"];

/// Curated fallback model ids used when `/models` fails or returns nothing.
/// Kept current with Z AI's published GLM text model lineup; the dynamic
/// catalog overrides this once a query succeeds.
const FALLBACK_MODEL_IDS: &[&str] = &[
    "glm-5.4",
    "glm-5.3",
    "glm-5.3-flash",
    "glm-5.2",
    "glm-5-turbo",
    "glm-5.1",
    "glm-5",
    "glm-4.7",
    "glm-4.6",
    "glm-4.5",
    "glm-4-32b-0414-128k",
];

pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    // The Coding Plan (`/api/coding/paas/v4`) and standard API
    // (`/api/paas/v4`) both live on api.z.ai; both path prefixes are trusted.
    url.scheme() == "https" && url.host_str() == Some("api.z.ai")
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

/// Whether a model id is known to support reasoning ("thinking mode").
fn is_known_reasoning_model(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    KNOWN_REASONING_MODEL_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

/// Curated context window and optional max output. Prefix-matched
/// (case-insensitive), most-specific first. `/models` does not currently
/// return a window; these values come from Z.AI's published GLM docs.
fn curated_limits(model_id: &str) -> (u64, Option<u32>) {
    let lower = model_id.to_ascii_lowercase();
    if lower.starts_with("glm-5.4") || lower.starts_with("glm-5.3") || lower.starts_with("glm-5.2")
    {
        return (1_000_000, Some(131_072));
    }
    if lower.starts_with("glm-4-32b") || lower.contains("128k") {
        return (128_000, None);
    }
    if lower.starts_with("glm-5")
        || lower.starts_with("glm-4.7")
        || lower.starts_with("glm-4.6")
        || lower.starts_with("glm-4.5")
        || lower.starts_with("glm-4")
    {
        return (200_000, Some(131_072));
    }
    (200_000, None)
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

/// Effort menu for GLM reasoning models. Z AI documents low/medium/high/max
/// for `reasoning_effort`; high is the balanced default and max matches Z
/// AI's quickstart for the hardest tasks.
fn zai_reasoning_efforts_for(model_id: &str) -> Vec<ReasoningEffortOption> {
    let lower = model_id.to_ascii_lowercase();
    let glm53_family = lower.starts_with("glm-5.3");
    let rows: &[(ReasoningEffort, &str, &str, bool)] = if glm53_family {
        &[
            (
                ReasoningEffort::Low,
                "Low",
                "Faster responses with lighter reasoning",
                false,
            ),
            (
                ReasoningEffort::High,
                "High",
                "Z AI's recommended reasoning level for coding",
                false,
            ),
            (
                ReasoningEffort::Max,
                "Max",
                "Maximum thinking depth for difficult tasks",
                true,
            ),
        ]
    } else {
        &[
            (
                ReasoningEffort::Low,
                "Low",
                "Faster responses with lighter reasoning",
                false,
            ),
            (
                ReasoningEffort::Medium,
                "Medium",
                "Balanced reasoning for everyday coding",
                false,
            ),
            (
                ReasoningEffort::High,
                "High",
                "Z AI's recommended reasoning level for coding",
                true,
            ),
            (
                ReasoningEffort::Max,
                "Max",
                "Maximum thinking depth for difficult tasks",
                false,
            ),
        ]
    };
    rows.iter()
        .copied()
        .map(
            |(value, label, description, default)| ReasoningEffortOption {
                id: value.as_str().to_owned(),
                value,
                label: label.to_owned(),
                description: Some(description.to_owned()),
                default,
            },
        )
        .collect()
}

fn model_entry(model_id: &str, base_url: &str) -> ModelEntry {
    model_entry_with_context(model_id, base_url, None)
}

fn model_entry_with_context(
    model_id: &str,
    base_url: &str,
    wire_context: Option<u64>,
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
    let (_, max_completion_tokens) = curated_limits(model_id);
    info.max_completion_tokens = max_completion_tokens;
    if is_known_reasoning_model(model_id) {
        // The menu is authoritative (gate + default derive from it), so the
        // legacy fallback ladder without `max` never applies to GLM.
        info.reasoning_efforts = zai_reasoning_efforts_for(model_id);
        info.supports_reasoning_effort = true;
        info.reasoning_effort = info
            .reasoning_efforts
            .iter()
            .find(|option| option.default)
            .map(|option| option.value)
            .or(Some(ReasoningEffort::High));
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
    /// Fingerprint of the credential this catalog was resolved for. The
    /// curated fallback is bound too, so a refresh that fell back still
    /// passes the manager's credential check and keeps the picker populated.
    credential_fingerprint: String,
    /// True only for a non-empty live `/models` listing.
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
    /// catalog so the picker is never empty.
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

    pub(crate) fn catalog_matches_current_credential(&self, catalog: &ZaiModelsCatalog) -> bool {
        let fingerprint = &catalog.credential_fingerprint;
        api_key_for_base_url(&self.base_url)
            .map(|key| credential_fingerprint(&key))
            .is_some_and(|current| &current == fingerprint)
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
                let key = format!("zai:{id}");
                Some((
                    key,
                    model_entry_with_context(&id, &self.base_url, wire_context),
                ))
            })
            .collect();
        if entries.is_empty() {
            // Treat an empty but well-formed response as "no listing"; use the
            // fallback so the picker stays usable.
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
}

impl ZaiWireModel {
    #[cfg(test)]
    fn from_id(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            context_window: None,
            context_length: None,
            max_model_len: None,
        }
    }

    fn wire_context_window(&self) -> Option<u64> {
        first_positive_context(self.context_window, self.context_length, self.max_model_len)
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
        assert!(is_trusted_api_base_url(
            "https://api.z.ai/api/paas/v4/models"
        ));
        assert!(!is_trusted_api_base_url("http://api.z.ai/api/paas/v4"));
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
                    ZaiWireModel::from_id(" glm-5.2 "),
                    ZaiWireModel::from_id(""),
                    ZaiWireModel::from_id("glm-4.6"),
                ],
            },
            "catalog-key",
        );
        let entries = catalog.entries();
        assert_eq!(entries.len(), 2);
        assert!(catalog.is_authoritative());
        for (key, entry) in entries {
            assert!(key.starts_with("zai:"));
            assert_eq!(entry.info.provider, ModelProvider::Zai);
            assert_eq!(entry.info.api_backend, ApiBackend::ChatCompletions);
            assert_eq!(entry.info.tool_mode, Some(ToolMode::Direct));
            assert!(!entry.info.supports_backend_search);
            assert_eq!(entry.info.supports_standalone_web_search, Some(false));
            assert_eq!(
                entry.env_key.as_ref().and_then(EnvKeys::primary),
                Some(ZAI_API_KEY_ENV)
            );
        }
    }

    #[test]
    fn glm5_text_models_are_text_only() {
        for id in ["glm-5", "glm-5.1", "glm-5.2", "glm-5.3", "glm-5-turbo"] {
            assert!(
                crate::model_image_input::is_text_only_glm5_model(id),
                "{id}"
            );
        }
        let catalog = ZaiModelsCatalog::fallback(ZAI_API_BASE_URL);
        for key in ["zai:glm-5", "zai:glm-5.1", "zai:glm-5.2", "zai:glm-5.3"] {
            let entry = &catalog.entries()[key];
            assert!(
                !crate::model_image_input::acp_accepts_images(key, &entry.info.model),
                "{key} must advertise text-only image input"
            );
        }
        let flash = &catalog.entries()["zai:glm-5.3-flash"];
        assert!(crate::model_image_input::acp_accepts_images(
            "zai:glm-5.3-flash",
            &flash.info.model
        ));
        assert!(crate::model_image_input::acp_accepts_images(
            "zai:glm-5.4",
            &catalog.entries()["zai:glm-5.4"].info.model
        ));
    }

    #[test]
    fn fallback_catalog_marks_known_reasoning_models() {
        let catalog = ZaiModelsCatalog::fallback(ZAI_API_BASE_URL);
        assert!(!catalog.is_authoritative());
        let entries = catalog.entries();
        // Fallback list is populated.
        assert!(!entries.is_empty());
        assert!(entries.contains_key("zai:glm-5.2"));
        // Reasoning-capable models expose the effort control.
        let glm_5_2 = &entries["zai:glm-5.2"];
        assert!(glm_5_2.info.supports_reasoning_effort);
        // Non-reasoning models do not (none in the current fallback set, so
        // assert the predicate itself classifies an unknown id as non-reasoning).
        assert!(!is_known_reasoning_model("glm-ocr"));
    }

    #[test]
    fn reasoning_models_offer_zai_effort_menu_with_max() {
        let catalog = ZaiModelsCatalog::fallback(ZAI_API_BASE_URL);
        let entries = catalog.entries();
        let glm_5_2 = &entries["zai:glm-5.2"];
        // Menu is authoritative: low/medium/high/max, high default.
        let efforts: Vec<ReasoningEffort> = glm_5_2
            .info
            .reasoning_efforts
            .iter()
            .map(|option| option.value)
            .collect();
        assert_eq!(
            efforts,
            [
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
                ReasoningEffort::Max
            ]
        );
        assert_eq!(
            glm_5_2
                .info
                .reasoning_efforts
                .iter()
                .filter(|option| option.default)
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            [ReasoningEffort::High]
        );
        assert_eq!(glm_5_2.info.reasoning_effort, Some(ReasoningEffort::High));
        assert!(glm_5_2.info.supports_reasoning_effort);
        // The max option round-trips through its wire token.
        assert_eq!(ReasoningEffort::Max.as_str(), "max");
    }

    #[test]
    fn wire_catalog_marks_reasoning_for_known_models() {
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            ZaiModelsResponse {
                data: vec![
                    ZaiWireModel::from_id("glm-5.2"),
                    ZaiWireModel::from_id("glm-4.6"),
                    ZaiWireModel::from_id("glm-ocr"),
                ],
            },
            "catalog-key",
        );
        let entries = catalog.entries();
        assert!(entries["zai:glm-5.2"].info.supports_reasoning_effort);
        assert!(entries["zai:glm-4.6"].info.supports_reasoning_effort);
        // Non-reasoning models keep the gate off and an empty menu.
        let glm_ocr = &entries["zai:glm-ocr"];
        assert!(!glm_ocr.info.supports_reasoning_effort);
        assert!(glm_ocr.info.reasoning_efforts.is_empty());
        assert_eq!(glm_ocr.info.reasoning_effort, None);
    }

    #[test]
    fn empty_wire_response_falls_back_to_curated_catalog() {
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog =
            client.catalog_from_wire(ZaiModelsResponse { data: Vec::new() }, "catalog-key");
        // Fallback is non-authoritative but populated.
        assert!(!catalog.is_authoritative());
        assert!(!catalog.entries().is_empty());
    }

    #[test]
    fn errors_redact_credentials() {
        assert_eq!(
            safe_error_excerpt("invalid zai-secret\nretry", "zai-secret"),
            "invalid [REDACTED] retry"
        );
    }

    #[test]
    fn curated_windows_match_published_glm_docs() {
        let catalog = ZaiModelsCatalog::fallback(ZAI_API_BASE_URL);
        let entries = catalog.entries();
        let glm_5_2 = &entries["zai:glm-5.2"];
        assert_eq!(glm_5_2.info.context_window.get(), 1_000_000);
        assert_eq!(glm_5_2.info.max_completion_tokens, Some(131_072));
        assert!(glm_5_2.info.supports_reasoning_effort);
        assert_eq!(glm_5_2.info.reasoning_efforts.len(), 4);
        assert_eq!(glm_5_2.info.reasoning_effort, Some(ReasoningEffort::High));
        let glm_5_3 = &entries["zai:glm-5.3"];
        assert_eq!(glm_5_3.info.context_window.get(), 1_000_000);
        assert_eq!(glm_5_3.info.max_completion_tokens, Some(131_072));
        assert_eq!(
            glm_5_3
                .info
                .reasoning_efforts
                .iter()
                .map(|option| option.value)
                .collect::<Vec<_>>(),
            [
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Max
            ]
        );
        assert_eq!(glm_5_3.info.reasoning_effort, Some(ReasoningEffort::Max));
        let flash = &entries["zai:glm-5.3-flash"];
        assert_eq!(flash.info.context_window.get(), 1_000_000);
        assert_eq!(flash.info.max_completion_tokens, Some(131_072));
        assert_eq!(flash.info.reasoning_effort, Some(ReasoningEffort::Max));
        let glm_5_4 = &entries["zai:glm-5.4"];
        assert_eq!(glm_5_4.info.context_window.get(), 1_000_000);
        assert_eq!(glm_5_4.info.max_completion_tokens, Some(131_072));
        assert_eq!(entries["zai:glm-5.1"].info.context_window.get(), 200_000);
        assert_eq!(entries["zai:glm-4.6"].info.context_window.get(), 200_000);
        assert_eq!(
            entries["zai:glm-5-turbo"].info.context_window.get(),
            200_000
        );
        assert_eq!(
            entries["zai:glm-4-32b-0414-128k"].info.context_window.get(),
            128_000
        );
        assert_eq!(
            entries["zai:glm-5.1"].info.max_completion_tokens,
            Some(131_072)
        );
        assert_eq!(
            entries["zai:glm-4-32b-0414-128k"]
                .info
                .max_completion_tokens,
            None
        );
    }

    #[test]
    fn wire_context_length_wins_over_curated() {
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog = client.catalog_from_wire(
            ZaiModelsResponse {
                data: vec![
                    ZaiWireModel {
                        id: "glm-5.1".to_owned(),
                        context_window: None,
                        context_length: Some(400_000),
                        max_model_len: None,
                    },
                    ZaiWireModel {
                        id: "glm-5.2".to_owned(),
                        context_window: Some(0),
                        context_length: None,
                        max_model_len: Some(750_000),
                    },
                    ZaiWireModel {
                        id: "glm-4.6".to_owned(),
                        context_window: Some(333_000),
                        context_length: Some(111_000),
                        max_model_len: Some(222_000),
                    },
                ],
            },
            "catalog-key",
        );
        let entries = catalog.entries();
        assert_eq!(entries["zai:glm-5.1"].info.context_window.get(), 400_000);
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
                "id": "glm-5.2",
                "object": "model",
                "created": 0,
                "owned_by": "zhipu"
            }]
        }))
        .expect("live Z AI /models shape");
        let client = ZaiModelsClient::with_base_url(ZAI_API_BASE_URL);
        let catalog = client.catalog_from_wire(wire, "catalog-key");
        let glm_5_2 = &catalog.entries()["zai:glm-5.2"];
        assert_eq!(glm_5_2.info.context_window.get(), 1_000_000);
        assert_eq!(glm_5_2.info.max_completion_tokens, Some(131_072));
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
    }

    #[test]
    fn curated_prefix_match_is_case_insensitive_and_most_specific() {
        assert_eq!(
            curated_limits("GLM-5.2-preview"),
            (1_000_000, Some(131_072))
        );
        assert_eq!(curated_limits("GLM-5.3"), (1_000_000, Some(131_072)));
        assert_eq!(curated_limits("GLM-4-32B-0414-128K"), (128_000, None));
        assert_eq!(curated_limits("custom-128k-local"), (128_000, None));
        assert_eq!(curated_limits("glm-5.1"), (200_000, Some(131_072)));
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
                "data": [{"id": "glm-5.2"}]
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
        assert!(catalog.entries().contains_key("zai:glm-5.2"));
        assert!(catalog.is_authoritative());
    }

    #[tokio::test]
    async fn query_falls_back_when_models_endpoint_unavailable() {
        let client = ZaiModelsClient::with_base_url("http://127.0.0.1:1/v4");
        let catalog = client.query_with_fallback("test-key").await;
        // The fallback is bound to the credential that produced it, so the
        // manager's credential check installs it instead of discarding it.
        assert_eq!(
            catalog.credential_fingerprint,
            credential_fingerprint("test-key")
        );
        // Unreachable endpoint → curated fallback, non-authoritative.
        assert!(!catalog.is_authoritative());
        assert!(catalog.entries().contains_key("zai:glm-5.2"));
    }
}
