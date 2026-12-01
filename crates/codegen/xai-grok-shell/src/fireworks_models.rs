//! Provider-isolated Fireworks AI model discovery.
//!
//! Fireworks serves an OpenAI-compatible Chat Completions API (and Anthropic
//! Messages API). Open Grok shows a curated active serverless catalog for the
//! provider; the `/models` endpoint is queried to intersect live availability
//! and enrich curated entries (`context_length`, `supports_image_input`,
//! reasoning capability) without adding uncurated slugs. The Fireworks
//! credential must never pass through xAI's `/v1/models` client.

use crate::agent::config::{EnvKeys, ModelEntry, ModelInfo};
use anyhow::{Context, anyhow};
use indexmap::IndexMap;
use serde::Deserialize;
use std::num::NonZeroU64;
use std::time::Duration;
use url::Url;
use xai_grok_sampling_types::{
    ApiBackend, ModelProvider, ModelServiceTier, ReasoningEffort, ReasoningEffortOption,
    SERVICE_TIER_FAST_REQUEST_VALUE, ToolMode,
};

pub const FIREWORKS_API_BASE_URL: &str = "https://api.fireworks.ai/inference/v1";
pub const FIREWORKS_US_API_BASE_URL: &str = "https://us.api.fireworks.ai/inference/v1";
pub const FIREWORKS_API_BASE_URL_ENV: &str = "OPENGROK_FIREWORKS_API_BASE_URL";
pub const FIREWORKS_API_KEY_ENV: &str = "FIREWORKS_API_KEY";
const FIREWORKS_MODELS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Distinct Fireworks `reasoning_effort` tier menus by model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FireworksReasoningProfile {
    /// GLM 5.3 family: distinct wire tiers `none`, `high`, `max` (default `max`).
    Glm53,
    /// Kimi K3 / K3.1 Pro family: distinct wire tiers `none`, `low`, `high`, `max` (default `max`).
    KimiK3,
    /// DeepSeek V4.1 Flash family: distinct wire tiers `none`, `low`, `high`, `max` (default `high`).
    DeepSeekV41,
    /// Non-reasoning model.
    None,
}

/// One curated Fireworks catalog entry. The key is the stable catalog id shown
/// to users; the slug is the Fireworks routing path sent on the wire.
#[derive(Clone, Copy, Debug)]
pub struct CuratedFireworksModel {
    pub key: &'static str,
    pub slug: &'static str,
    /// Backing base model slug for Fireworks router endpoints
    /// (`accounts/fireworks/routers/*`). Used when `/inference/v1/models`
    /// returns only base models and omits router aliases.
    pub base_model_slug: Option<&'static str>,
    pub name: &'static str,
    pub description: &'static str,
    pub fallback_context_window: u64,
    pub accepts_images: bool,
    pub supports_priority_tier: bool,
    pub reasoning_profile: FireworksReasoningProfile,
    pub default_reasoning_effort: Option<ReasoningEffort>,
}

/// Active Fireworks public serverless models exposed by Open Grok.
///
/// A non-empty `/models` response intersects and enriches these entries
/// (`context_length`, `supports_image_input`, reasoning availability) so
/// decommissioned slugs drop cleanly while uncurated models are never added.
pub const CURATED_FIREWORKS_MODELS: [CuratedFireworksModel; 9] = [
    CuratedFireworksModel {
        key: "fireworks:glm-5.3",
        slug: "accounts/fireworks/models/glm-5p3",
        base_model_slug: None,
        name: "GLM 5.3",
        description: "Zhipu's GLM 5.3 frontier model on Fireworks AI",
        fallback_context_window: 1_040_000,
        accepts_images: false,
        supports_priority_tier: true,
        reasoning_profile: FireworksReasoningProfile::Glm53,
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedFireworksModel {
        key: "fireworks:glm-5.3-fast",
        slug: "accounts/fireworks/routers/glm-5p3-fast",
        base_model_slug: Some("accounts/fireworks/models/glm-5p3"),
        name: "GLM 5.3 Fast",
        description: "GLM 5.3 on Fireworks AI's low-latency Fast router",
        fallback_context_window: 1_040_000,
        accepts_images: false,
        supports_priority_tier: false,
        reasoning_profile: FireworksReasoningProfile::Glm53,
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedFireworksModel {
        key: "fireworks:glm-5.3-flash",
        slug: "accounts/fireworks/models/glm-5p3-flash",
        base_model_slug: None,
        name: "GLM 5.3 Flash",
        description: "Zhipu's multimodal GLM 5.3 Flash model on Fireworks AI",
        fallback_context_window: 1_040_000,
        accepts_images: true,
        supports_priority_tier: true,
        reasoning_profile: FireworksReasoningProfile::Glm53,
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedFireworksModel {
        key: "fireworks:deepseek-v4.1-flash",
        slug: "accounts/fireworks/models/deepseek-v4p1-flash-1017",
        base_model_slug: None,
        name: "DeepSeek V4.1 Flash",
        description: "DeepSeek V4.1 Flash (1017) multimodal model on Fireworks AI",
        fallback_context_window: 1_040_000,
        accepts_images: true,
        supports_priority_tier: true,
        reasoning_profile: FireworksReasoningProfile::DeepSeekV41,
        default_reasoning_effort: Some(ReasoningEffort::High),
    },
    CuratedFireworksModel {
        key: "fireworks:deepseek-v4.1-flash-ultrafast",
        slug: "accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast",
        base_model_slug: Some("accounts/fireworks/models/deepseek-v4p1-flash-1017"),
        name: "DeepSeek V4.1 Flash Ultra-Fast",
        description: "DeepSeek V4.1 Flash (1017) on Fireworks AI's Ultra-fast router",
        fallback_context_window: 1_040_000,
        accepts_images: true,
        supports_priority_tier: false,
        reasoning_profile: FireworksReasoningProfile::DeepSeekV41,
        default_reasoning_effort: Some(ReasoningEffort::High),
    },
    CuratedFireworksModel {
        key: "fireworks:kimi-k3",
        slug: "accounts/fireworks/models/kimi-k3",
        base_model_slug: None,
        name: "Kimi K3",
        description: "Moonshot's Kimi K3 flagship model on Fireworks AI",
        fallback_context_window: 1_040_000,
        accepts_images: true,
        supports_priority_tier: true,
        reasoning_profile: FireworksReasoningProfile::KimiK3,
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedFireworksModel {
        key: "fireworks:kimi-k3-fast",
        slug: "accounts/fireworks/routers/kimi-k3-fast",
        base_model_slug: Some("accounts/fireworks/models/kimi-k3"),
        name: "Kimi K3 Fast",
        description: "Kimi K3 on Fireworks AI's low-latency Fast router",
        fallback_context_window: 1_040_000,
        accepts_images: true,
        supports_priority_tier: false,
        reasoning_profile: FireworksReasoningProfile::KimiK3,
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedFireworksModel {
        key: "fireworks:kimi-k3.1-pro",
        slug: "accounts/fireworks/models/kimi-k3p1-pro",
        base_model_slug: None,
        name: "Kimi K3.1 Pro",
        description: "Moonshot's Kimi K3.1 Pro frontier model on Fireworks AI",
        fallback_context_window: 1_040_000,
        accepts_images: true,
        supports_priority_tier: true,
        reasoning_profile: FireworksReasoningProfile::KimiK3,
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
    CuratedFireworksModel {
        key: "fireworks:kimi-k3.1-pro-ultrafast",
        slug: "accounts/fireworks/routers/kimi-k3p1-pro-ultrafast",
        base_model_slug: Some("accounts/fireworks/models/kimi-k3p1-pro"),
        name: "Kimi K3.1 Pro Ultra-Fast",
        description: "Kimi K3.1 Pro on Fireworks AI's Ultra-fast router",
        fallback_context_window: 1_040_000,
        accepts_images: true,
        supports_priority_tier: false,
        reasoning_profile: FireworksReasoningProfile::KimiK3,
        default_reasoning_effort: Some(ReasoningEffort::Max),
    },
];

/// Only official Fireworks serverless hosts may receive the application-stored
/// Fireworks key (`api.fireworks.ai` and US-only `us.api.fireworks.ai`).
/// User-configured proxy endpoints remain possible with an explicit per-model
/// `api_key`/`env_key`, whose disclosure is then an intentional BYOK choice.
pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    url.scheme() == "https"
        && url.username().is_empty()
        && url.password().is_none()
        && matches!(
            url.host_str(),
            Some("api.fireworks.ai" | "us.api.fireworks.ai")
        )
}

pub fn api_base_url() -> String {
    std::env::var(FIREWORKS_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| FIREWORKS_API_BASE_URL.to_owned())
}

fn environment_api_key() -> Option<String> {
    std::env::var(FIREWORKS_API_KEY_ENV)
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
        ModelProvider::Fireworks,
    )
}

/// Resolve the credential that may be sent to `base_url`.
///
/// An environment key is an explicit process-level BYOK choice and may be
/// used with the process's explicit endpoint override. The key saved through
/// the UI is provider-owned, so it fails closed unless the destination is an
/// official Fireworks host.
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

fn curated_model_entry(
    curated: &CuratedFireworksModel,
    base_url: &str,
    wire: Option<&FireworksWireModel>,
) -> ModelEntry {
    let mut info = ModelInfo::fallback(curated.key);
    info.id = Some(curated.key.to_owned());
    info.model = curated.slug.to_owned();
    info.base_url = base_url.trim_end_matches('/').to_owned();
    info.name = Some(curated.name.to_owned());
    info.description = Some(curated.description.to_owned());
    info.api_backend = ApiBackend::ChatCompletions;
    info.provider = ModelProvider::Fireworks;
    info.tool_mode = Some(ToolMode::Direct);
    info.context_window = wire
        .and_then(|model| model.context_length)
        .filter(|&value| value > 0)
        .and_then(NonZeroU64::new)
        .or_else(|| NonZeroU64::new(curated.fallback_context_window))
        .expect("non-zero Fireworks fallback context window");

    let accepts_images = wire
        .and_then(|model| model.supports_image_input)
        .unwrap_or(curated.accepts_images);
    info.accepts_images = Some(accepts_images);
    info.input_modalities = if accepts_images {
        vec!["text".to_owned(), "image".to_owned()]
    } else {
        vec!["text".to_owned()]
    };

    let supports_reasoning = wire
        .and_then(|model| model.supports_reasoning)
        .unwrap_or(curated.reasoning_profile != FireworksReasoningProfile::None);
    if supports_reasoning && curated.reasoning_profile != FireworksReasoningProfile::None {
        info.supports_reasoning_effort = true;
        info.reasoning_efforts = fireworks_reasoning_efforts(
            curated.reasoning_profile,
            curated.default_reasoning_effort,
        );
        info.reasoning_effort = curated.default_reasoning_effort;
    } else {
        info.supports_reasoning_effort = false;
        info.reasoning_efforts = Vec::new();
        info.reasoning_effort = None;
    }

    info.service_tiers = if curated.supports_priority_tier {
        vec![ModelServiceTier {
            id: SERVICE_TIER_FAST_REQUEST_VALUE.to_owned(),
            name: "Fast".to_owned(),
            description: Some("Fireworks priority processing".to_owned()),
        }]
    } else {
        Vec::new()
    };
    info.supported_in_api = true;
    ModelEntry {
        info,
        api_key: None,
        env_key: Some(EnvKeys::single(FIREWORKS_API_KEY_ENV)),
        auth_provider: None,
        api_base_url: None,
    }
}

fn fireworks_reasoning_efforts(
    profile: FireworksReasoningProfile,
    default_effort: Option<ReasoningEffort>,
) -> Vec<ReasoningEffortOption> {
    let entries: &[(ReasoningEffort, &str, &str)] = match profile {
        FireworksReasoningProfile::Glm53 => &[
            (ReasoningEffort::None, "None", "Disable extended thinking"),
            (ReasoningEffort::High, "High", "Standard reasoning depth"),
            (
                ReasoningEffort::Max,
                "Max",
                "Maximum reasoning depth (Fireworks default)",
            ),
        ],
        FireworksReasoningProfile::KimiK3 => &[
            (ReasoningEffort::None, "None", "Disable extended thinking"),
            (
                ReasoningEffort::Low,
                "Low",
                "Faster responses with lighter reasoning",
            ),
            (
                ReasoningEffort::High,
                "High",
                "Deep reasoning for coding and analysis",
            ),
            (
                ReasoningEffort::Max,
                "Max",
                "Maximum reasoning depth (Fireworks default)",
            ),
        ],
        FireworksReasoningProfile::DeepSeekV41 => &[
            (ReasoningEffort::None, "None", "Disable extended thinking"),
            (
                ReasoningEffort::Low,
                "Low",
                "Faster responses with lighter reasoning",
            ),
            (
                ReasoningEffort::High,
                "High",
                "DeepSeek V4.1 default reasoning depth",
            ),
            (
                ReasoningEffort::Max,
                "Max",
                "Maximum reasoning depth for difficult tasks",
            ),
        ],
        FireworksReasoningProfile::None => &[],
    };

    entries
        .iter()
        .map(|&(value, label, description)| ReasoningEffortOption {
            id: value.as_str().to_owned(),
            value,
            label: label.to_owned(),
            description: Some(description.to_owned()),
            default: default_effort == Some(value),
        })
        .collect()
}

#[derive(Clone, Debug)]
pub(crate) struct FireworksModelsCatalog {
    entries: IndexMap<String, ModelEntry>,
    credential_fingerprint: String,
}

impl FireworksModelsCatalog {
    pub(crate) fn entries(&self) -> IndexMap<String, ModelEntry> {
        self.entries.clone()
    }

    pub(crate) fn is_authoritative(&self) -> bool {
        !self.entries.is_empty()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FireworksModelsClient {
    http: crate::lazy_http::LazyHttpClient,
    base_url: String,
}

impl FireworksModelsClient {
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

    pub(crate) async fn query(&self) -> anyhow::Result<Option<FireworksModelsCatalog>> {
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
        catalog: &FireworksModelsCatalog,
    ) -> bool {
        api_key_for_base_url(&self.base_url)
            .map(|key| credential_fingerprint(&key))
            .is_some_and(|fingerprint| fingerprint == catalog.credential_fingerprint)
    }

    async fn query_with_key(&self, api_key: &str) -> anyhow::Result<FireworksModelsCatalog> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let response = self
            .http
            .client()
            .get(&url)
            .timeout(FIREWORKS_MODELS_REQUEST_TIMEOUT)
            .bearer_auth(api_key)
            .send()
            .await
            .with_context(|| format!("Fireworks models request to {url} failed"))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "Fireworks models request returned {status}: {}",
                safe_error_excerpt(&body, api_key)
            ));
        }
        let wire: FireworksModelsResponse = response
            .json()
            .await
            .context("Fireworks models response was invalid")?;
        Ok(self.catalog_from_wire(wire, api_key))
    }

    /// Intersect and enrich the curated Fireworks list against the live
    /// `/models` response:
    /// - When `/models` returns an empty list, fall back to the full curated
    ///   catalog with documented defaults.
    /// - When `/models` returns a non-empty list, retain only curated entries
    ///   present (and not marked `serverless: false`) in the live response and
    ///   enrich `context_length`, `supports_image_input`, and reasoning support.
    /// - If `/models` omits `accounts/fireworks/routers/*` aliases entirely,
    ///   curated routers inherit availability and metadata from their backing
    ///   base model slug so active routers stay selectable while routers for
    ///   decommissioned models still drop cleanly.
    fn catalog_from_wire(
        &self,
        wire: FireworksModelsResponse,
        api_key: &str,
    ) -> FireworksModelsCatalog {
        let entries = if wire.data.is_empty() {
            CURATED_FIREWORKS_MODELS
                .iter()
                .map(|curated| {
                    (
                        curated.key.to_owned(),
                        curated_model_entry(curated, &self.base_url, None),
                    )
                })
                .collect()
        } else {
            let live_models: IndexMap<String, FireworksWireModel> = wire
                .data
                .into_iter()
                .filter_map(|model| {
                    if model.serverless == Some(false) {
                        return None;
                    }
                    let id = model.id.trim().to_owned();
                    (!id.is_empty()).then_some((id, model))
                })
                .collect();
            let wire_has_routers = live_models.keys().any(|id| id.contains("/routers/"));
            CURATED_FIREWORKS_MODELS
                .iter()
                .filter_map(|curated| {
                    let matched = live_models.get(curated.slug).or_else(|| {
                        (!wire_has_routers)
                            .then_some(curated.base_model_slug)
                            .flatten()
                            .and_then(|base| live_models.get(base))
                    })?;
                    Some((
                        curated.key.to_owned(),
                        curated_model_entry(curated, &self.base_url, Some(matched)),
                    ))
                })
                .collect()
        };
        FireworksModelsCatalog {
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
struct FireworksModelsResponse {
    #[serde(default)]
    data: Vec<FireworksWireModel>,
}

#[derive(Debug, Default, Deserialize)]
struct FireworksWireModel {
    id: String,
    #[serde(default, alias = "contextLength")]
    context_length: Option<u64>,
    #[serde(default, alias = "supportsImageInput")]
    supports_image_input: Option<bool>,
    #[serde(default, alias = "supportsServerless")]
    serverless: Option<bool>,
    #[serde(default, alias = "supportsReasoning")]
    supports_reasoning: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::State, http::HeaderMap, routing::get};
    use std::sync::{Arc, Mutex};

    #[test]
    fn trusted_hosts_accept_global_and_us_only_fireworks_only() {
        assert!(is_trusted_api_base_url(FIREWORKS_API_BASE_URL));
        assert!(is_trusted_api_base_url(FIREWORKS_US_API_BASE_URL));
        assert!(is_trusted_api_base_url(
            "https://api.fireworks.ai/inference/v1/models"
        ));
        assert!(is_trusted_api_base_url(
            "https://us.api.fireworks.ai/inference/v1/models"
        ));
        assert!(!is_trusted_api_base_url(
            "http://api.fireworks.ai/inference/v1"
        ));
        assert!(!is_trusted_api_base_url(
            "http://us.api.fireworks.ai/inference/v1"
        ));
        assert!(!is_trusted_api_base_url(
            "https://evil.fireworks.ai/inference/v1"
        ));
        assert!(!is_trusted_api_base_url(
            "https://user:pass@api.fireworks.ai/inference/v1"
        ));
        assert!(!is_trusted_api_base_url("https://api.x.ai/v1"));
        assert!(!is_trusted_api_base_url(
            "https://fireworks.example/inference/v1"
        ));
        assert!(!is_trusted_api_base_url("https://api.moonshot.ai/v1"));
    }

    #[test]
    fn stored_keys_never_leave_owned_hosts() {
        let stored = Some("fireworks-stored-secret".to_owned());
        assert_eq!(
            select_api_key(FIREWORKS_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("fireworks-stored-secret")
        );
        assert_eq!(
            select_api_key(FIREWORKS_US_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("fireworks-stored-secret"),
            "official US-only serverless host must accept the stored Fireworks key"
        );
        assert_eq!(
            select_api_key("https://proxy.example/v1", None, stored),
            None,
            "a UI-stored key must not authenticate an unrecognized proxy"
        );
        assert_eq!(
            select_api_key(
                "https://proxy.example/v1",
                Some("explicit-environment-secret".to_owned()),
                None,
            )
            .as_deref(),
            Some("explicit-environment-secret"),
            "an environment key is an explicit process-level BYOK choice"
        );
    }

    #[test]
    fn curated_catalog_uses_active_serverless_models_with_accurate_efforts_priority_and_vision() {
        let client = FireworksModelsClient::with_base_url(FIREWORKS_API_BASE_URL);
        let catalog =
            client.catalog_from_wire(FireworksModelsResponse { data: Vec::new() }, "catalog-key");
        let entries = catalog.entries();
        assert_eq!(entries.len(), CURATED_FIREWORKS_MODELS.len());

        // Decommissioned Sep 25, 2026 serverless slugs must not appear.
        for removed in [
            "accounts/fireworks/models/glm-5p2",
            "accounts/fireworks/routers/glm-5p2-fast",
            "accounts/fireworks/models/deepseek-v4-pro",
            "accounts/fireworks/models/kimi-k2p7-code",
        ] {
            assert!(
                entries.values().all(|entry| entry.info.model != removed),
                "decommissioned slug {removed} must not remain in CURATED_FIREWORKS_MODELS"
            );
        }

        for curated in &CURATED_FIREWORKS_MODELS {
            let entry = entries.get(curated.key).expect("curated Fireworks entry");
            assert_eq!(entry.info.provider, ModelProvider::Fireworks);
            assert_eq!(entry.info.api_backend, ApiBackend::ChatCompletions);
            assert_eq!(entry.info.tool_mode, Some(ToolMode::Direct));
            assert_eq!(entry.info.model, curated.slug);
            assert_eq!(entry.info.name.as_deref(), Some(curated.name));
            assert_eq!(
                entry.info.context_window.get(),
                curated.fallback_context_window
            );
            assert!(entry.info.supports_reasoning_effort);
            assert_eq!(
                entry.info.reasoning_effort,
                curated.default_reasoning_effort
            );
            assert_eq!(entry.info.accepts_images, Some(curated.accepts_images));
            assert_eq!(
                entry.info.accepts_images(curated.key),
                curated.accepts_images
            );
            if curated.accepts_images {
                assert_eq!(entry.info.input_modalities, vec!["text", "image"]);
            } else {
                assert_eq!(entry.info.input_modalities, vec!["text"]);
            }
            if curated.supports_priority_tier {
                assert_eq!(entry.info.service_tiers.len(), 1);
                assert!(entry.info.service_tiers[0].is_fast());
            } else {
                assert!(
                    entry.info.service_tiers.is_empty(),
                    "Fast/Ultra-fast router {} must not advertise priority service_tier",
                    curated.key
                );
            }
            assert_eq!(
                entry.env_key.as_ref().and_then(EnvKeys::primary),
                Some(FIREWORKS_API_KEY_ENV)
            );
        }

        // Verify per-family reasoning effort menus and defaults.
        for key in [
            "fireworks:glm-5.3",
            "fireworks:glm-5.3-fast",
            "fireworks:glm-5.3-flash",
        ] {
            let info = &entries[key].info;
            assert_eq!(info.reasoning_effort, Some(ReasoningEffort::Max));
            assert_eq!(
                info.reasoning_efforts
                    .iter()
                    .map(|option| (option.value, option.default))
                    .collect::<Vec<_>>(),
                vec![
                    (ReasoningEffort::None, false),
                    (ReasoningEffort::High, false),
                    (ReasoningEffort::Max, true),
                ]
            );
        }

        for key in [
            "fireworks:deepseek-v4.1-flash",
            "fireworks:deepseek-v4.1-flash-ultrafast",
        ] {
            let info = &entries[key].info;
            assert_eq!(info.reasoning_effort, Some(ReasoningEffort::High));
            assert_eq!(
                info.reasoning_efforts
                    .iter()
                    .map(|option| (option.value, option.default))
                    .collect::<Vec<_>>(),
                vec![
                    (ReasoningEffort::None, false),
                    (ReasoningEffort::Low, false),
                    (ReasoningEffort::High, true),
                    (ReasoningEffort::Max, false),
                ]
            );
        }

        for key in [
            "fireworks:kimi-k3",
            "fireworks:kimi-k3-fast",
            "fireworks:kimi-k3.1-pro",
            "fireworks:kimi-k3.1-pro-ultrafast",
        ] {
            let info = &entries[key].info;
            assert_eq!(info.reasoning_effort, Some(ReasoningEffort::Max));
            assert_eq!(
                info.reasoning_efforts
                    .iter()
                    .map(|option| (option.value, option.default))
                    .collect::<Vec<_>>(),
                vec![
                    (ReasoningEffort::None, false),
                    (ReasoningEffort::Low, false),
                    (ReasoningEffort::High, false),
                    (ReasoningEffort::Max, true),
                ]
            );
        }

        assert!(fireworks_reasoning_efforts(FireworksReasoningProfile::None, None).is_empty());
    }

    #[test]
    fn fast_and_ultrafast_routers_have_distinct_paths_and_accurate_vision_flags() {
        let client = FireworksModelsClient::with_base_url(FIREWORKS_API_BASE_URL);
        let entries = client
            .catalog_from_wire(FireworksModelsResponse { data: Vec::new() }, "catalog-key")
            .entries();

        assert_eq!(
            entries["fireworks:glm-5.3-fast"].info.model,
            "accounts/fireworks/routers/glm-5p3-fast"
        );
        assert_eq!(
            entries["fireworks:deepseek-v4.1-flash-ultrafast"]
                .info
                .model,
            "accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast"
        );
        assert_eq!(
            entries["fireworks:kimi-k3-fast"].info.model,
            "accounts/fireworks/routers/kimi-k3-fast"
        );
        assert_eq!(
            entries["fireworks:kimi-k3.1-pro-ultrafast"].info.model,
            "accounts/fireworks/routers/kimi-k3p1-pro-ultrafast"
        );

        for router_key in [
            "fireworks:glm-5.3-fast",
            "fireworks:deepseek-v4.1-flash-ultrafast",
            "fireworks:kimi-k3-fast",
            "fireworks:kimi-k3.1-pro-ultrafast",
        ] {
            assert!(
                entries[router_key].info.service_tiers.is_empty(),
                "{router_key} must not expose priority service_tier"
            );
        }

        for text_only_key in ["fireworks:glm-5.3", "fireworks:glm-5.3-fast"] {
            assert!(!entries[text_only_key].info.accepts_images(text_only_key));
            assert!(
                !crate::model_image_input::acp_accepts_images(
                    text_only_key,
                    &entries[text_only_key].info.model
                ),
                "{text_only_key} must remain text-only"
            );
        }

        for vision_key in [
            "fireworks:glm-5.3-flash",
            "fireworks:deepseek-v4.1-flash",
            "fireworks:deepseek-v4.1-flash-ultrafast",
            "fireworks:kimi-k3",
            "fireworks:kimi-k3-fast",
            "fireworks:kimi-k3.1-pro",
            "fireworks:kimi-k3.1-pro-ultrafast",
        ] {
            assert!(
                entries[vision_key].info.accepts_images(vision_key),
                "{vision_key} must advertise vision input"
            );
            assert!(
                crate::model_image_input::acp_accepts_images(
                    vision_key,
                    &entries[vision_key].info.model
                ),
                "{vision_key} slug fallback must also accept images"
            );
        }
    }

    #[test]
    fn catalog_from_wire_intersects_live_models_and_enriches_capabilities() {
        let client = FireworksModelsClient::with_base_url(FIREWORKS_API_BASE_URL);

        // When `/models` includes explicit router entries, match both models
        // and routers strictly, drop unavailable/non-serverless entries, never
        // add uncurated slugs, and apply live context/vision/reasoning flags.
        let catalog = client.catalog_from_wire(
            FireworksModelsResponse {
                data: vec![
                    FireworksWireModel {
                        id: "accounts/fireworks/models/glm-5p3".to_owned(),
                        context_length: Some(524_288),
                        supports_image_input: Some(false),
                        serverless: Some(true),
                        supports_reasoning: None,
                    },
                    FireworksWireModel {
                        id: "accounts/fireworks/routers/glm-5p3-fast".to_owned(),
                        context_length: Some(524_288),
                        supports_image_input: Some(false),
                        serverless: Some(true),
                        supports_reasoning: None,
                    },
                    FireworksWireModel {
                        id: "accounts/fireworks/models/glm-5p3-flash".to_owned(),
                        context_length: Some(1_048_576),
                        supports_image_input: Some(true),
                        serverless: Some(true),
                        supports_reasoning: Some(true),
                    },
                    FireworksWireModel {
                        id: "accounts/fireworks/models/deepseek-v4p1-flash-1017".to_owned(),
                        context_length: Some(1_048_576),
                        supports_image_input: Some(true),
                        serverless: Some(false),
                        supports_reasoning: Some(true),
                    },
                    FireworksWireModel {
                        id: "accounts/fireworks/models/kimi-k3".to_owned(),
                        context_length: Some(262_144),
                        supports_image_input: Some(false),
                        serverless: Some(true),
                        supports_reasoning: Some(false),
                    },
                    FireworksWireModel {
                        id: "accounts/fireworks/models/uncurated-model".to_owned(),
                        context_length: Some(8_192),
                        supports_image_input: Some(true),
                        serverless: Some(true),
                        supports_reasoning: None,
                    },
                ],
            },
            "catalog-key",
        );
        let entries = catalog.entries();
        assert!(catalog.is_authoritative());
        assert_eq!(entries.len(), 4);
        assert_eq!(
            entries["fireworks:glm-5.3"].info.context_window.get(),
            524_288
        );
        assert_eq!(
            entries["fireworks:glm-5.3-fast"].info.context_window.get(),
            524_288
        );
        assert_eq!(
            entries["fireworks:glm-5.3-flash"].info.context_window.get(),
            1_048_576
        );
        assert_eq!(
            entries["fireworks:glm-5.3-flash"].info.accepts_images,
            Some(true)
        );
        assert_eq!(
            entries["fireworks:glm-5.3-flash"].info.input_modalities,
            vec!["text", "image"]
        );
        // Live wire overrides on `kimi-k3`: vision false and reasoning disabled.
        assert_eq!(
            entries["fireworks:kimi-k3"].info.context_window.get(),
            262_144
        );
        assert_eq!(
            entries["fireworks:kimi-k3"].info.accepts_images,
            Some(false)
        );
        assert_eq!(
            entries["fireworks:kimi-k3"].info.input_modalities,
            vec!["text"]
        );
        assert!(!entries["fireworks:kimi-k3"].info.supports_reasoning_effort);
        assert!(
            entries["fireworks:kimi-k3"]
                .info
                .reasoning_efforts
                .is_empty()
        );
        assert_eq!(entries["fireworks:kimi-k3"].info.reasoning_effort, None);
        // Filtered out: serverless=false, missing curated routers/models, uncurated.
        assert!(!entries.contains_key("fireworks:deepseek-v4.1-flash"));
        assert!(!entries.contains_key("fireworks:kimi-k3-fast"));
        assert!(!entries.contains_key("fireworks:kimi-k3.1-pro"));
        assert!(!entries.contains_key("accounts/fireworks/models/uncurated-model"));

        // When `/models` omits router entries altogether, curated routers match
        // their live backing model while missing models still drop cleanly.
        let base_only = client.catalog_from_wire(
            FireworksModelsResponse {
                data: vec![FireworksWireModel {
                    id: "accounts/fireworks/models/glm-5p3".to_owned(),
                    context_length: Some(524_288),
                    supports_image_input: Some(false),
                    serverless: None,
                    supports_reasoning: None,
                }],
            },
            "catalog-key",
        );
        let base_only_entries = base_only.entries();
        assert_eq!(base_only_entries.len(), 2);
        assert_eq!(
            base_only_entries["fireworks:glm-5.3"]
                .info
                .context_window
                .get(),
            524_288
        );
        assert_eq!(
            base_only_entries["fireworks:glm-5.3-fast"]
                .info
                .context_window
                .get(),
            524_288
        );
        assert!(!base_only_entries.contains_key("fireworks:kimi-k3"));

        // Non-empty `/models` with zero curated overlap stays non-authoritative
        // so embedded fallback and user TOML deployments are not wiped.
        let uncurated_only = client.catalog_from_wire(
            FireworksModelsResponse {
                data: vec![FireworksWireModel {
                    id: "accounts/my-org/deployments/private-model".to_owned(),
                    context_length: Some(32_768),
                    ..Default::default()
                }],
            },
            "catalog-key",
        );
        assert!(uncurated_only.entries().is_empty());
        assert!(!uncurated_only.is_authoritative());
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
    async fn model_query_uses_bearer_auth_and_preserves_live_metadata() {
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
                        "id": "accounts/fireworks/models/deepseek-v4p1-flash-1017",
                        "context_length": 1_048_576,
                        "supports_image_input": true
                    },
                    {
                        "id": "accounts/fireworks/models/glm-5p3-flash",
                        "contextLength": 524_288,
                        "supportsImageInput": true
                    }
                ]
            }))
        }

        let capture = RequestCapture::default();
        let app = Router::new()
            .route("/inference/v1/models", get(models))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = FireworksModelsClient::with_base_url(format!("http://{address}/inference/v1"));
        let catalog = client.query_with_key("model-query-canary").await.unwrap();
        let entries = catalog.entries();
        assert_eq!(
            entries["fireworks:deepseek-v4.1-flash"]
                .info
                .context_window
                .get(),
            1_048_576
        );
        assert_eq!(
            entries["fireworks:deepseek-v4.1-flash"].info.accepts_images,
            Some(true)
        );
        assert_eq!(
            entries["fireworks:deepseek-v4.1-flash"].info.provider,
            ModelProvider::Fireworks
        );
        assert_eq!(
            entries["fireworks:glm-5.3-flash"].info.context_window.get(),
            524_288
        );
        assert_eq!(
            entries["fireworks:glm-5.3-flash"].info.accepts_images,
            Some(true)
        );
        // Backing model `deepseek-v4p1-flash-1017` also enables its ultra-fast
        // router when `/models` omits router aliases; other missing models drop.
        assert!(entries.contains_key("fireworks:deepseek-v4.1-flash-ultrafast"));
        assert!(!entries.contains_key("fireworks:kimi-k3"));
        assert_eq!(entries.len(), 3);
        assert_eq!(
            capture.0.lock().unwrap().as_deref(),
            Some("Bearer model-query-canary")
        );
    }
}
