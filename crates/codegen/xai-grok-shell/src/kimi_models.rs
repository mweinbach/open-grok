//! Provider-isolated Kimi model discovery.
//!
//! Kimi Platform (`api.moonshot.{ai,cn}`) and Kimi Code
//! (`api.kimi.{com,ai}/coding`) expose OpenAI-compatible `/models`, Chat
//! Completions, Responses, and Anthropic-compatible Messages endpoints with
//! non-interchangeable credentials and catalogs that must never pass through
//! xAI's `/v1/models` client.

use crate::agent::config::{EnvKeys, ModelEntry, ModelInfo};
use anyhow::{Context, anyhow};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU64;
use std::time::Duration;
use url::Url;
use xai_grok_sampling_types::{
    ApiBackend, ModelProvider, ReasoningEffort, ReasoningEffortOption, ToolMode,
};

pub const KIMI_PLATFORM_API_BASE_URL: &str = "https://api.moonshot.ai/v1";
pub const KIMI_PLATFORM_CN_API_BASE_URL: &str = "https://api.moonshot.cn/v1";
pub const KIMI_PLATFORM_MESSAGES_API_BASE_URL: &str = "https://api.moonshot.ai/anthropic";
pub const KIMI_PLATFORM_CN_MESSAGES_API_BASE_URL: &str = "https://api.moonshot.cn/anthropic";
pub const KIMI_CODE_API_BASE_URL: &str = "https://api.kimi.com/coding/v1";
pub const KIMI_CODE_GLOBAL_API_BASE_URL: &str = "https://api.kimi.ai/coding/v1";
pub const KIMI_CODE_MESSAGES_API_BASE_URL: &str = "https://api.kimi.com/coding";
pub const KIMI_CODE_GLOBAL_MESSAGES_API_BASE_URL: &str = "https://api.kimi.ai/coding";
/// Backward-compatible name for the original Kimi Platform endpoint.
pub const KIMI_API_BASE_URL: &str = KIMI_PLATFORM_API_BASE_URL;
pub const KIMI_API_BASE_URL_ENV: &str = "OPENGROK_KIMI_API_BASE_URL";
pub const KIMI_PLATFORM_API_KEY_ENV: &str = "MOONSHOT_API_KEY";
pub const KIMI_CODE_API_KEY_ENV: &str = "KIMI_CODE_API_KEY";
/// Backward-compatible name for the original Kimi Platform environment key.
pub const KIMI_API_KEY_ENV: &str = KIMI_PLATFORM_API_KEY_ENV;
/// Strict 2 MiB (2,097,152 bytes) total message payload cap enforced by Kimi Code.
pub const KIMI_CODE_MAX_REQUEST_BYTES: u64 = 2_097_152;
const KIMI_DEFAULT_CONTEXT_WINDOW: u64 = 262_144;
const KIMI_MODELS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Curated capabilities for known Kimi Platform and Kimi Code models.
///
/// Live `/models` responses always win for `context_length`, `supports_image_in`,
/// and `supports_video_in`; this table supplies documented display names,
/// default limits, and `reasoning_effort` menus (`low | high | max`) without
/// inventing effort support for unknown future models.
#[derive(Clone, Copy, Debug)]
pub struct CuratedKimiModel {
    pub slug: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub context_window: u64,
    pub max_completion_tokens: Option<u32>,
    pub default_reasoning_effort: Option<ReasoningEffort>,
    pub accepts_images: Option<bool>,
    pub supports_video: bool,
    pub supports_encrypted_reasoning: bool,
}

pub const CURATED_KIMI_PLATFORM_MODELS: [CuratedKimiModel; 3] = [
    CuratedKimiModel {
        slug: "kimi-k3.1-pro",
        name: "Kimi K3.1 Pro",
        description: "Kimi's flagship reasoning, coding, and multimodal agent model (1M context)",
        context_window: 1_048_576,
        max_completion_tokens: Some(131_072),
        default_reasoning_effort: Some(ReasoningEffort::Max),
        accepts_images: Some(true),
        supports_video: true,
        supports_encrypted_reasoning: true,
    },
    CuratedKimiModel {
        slug: "kimi-k3.1-pro-highspeed",
        name: "Kimi K3.1 Pro Highspeed",
        description: "Low-latency Kimi K3.1 Pro reasoning and coding model (1M context)",
        context_window: 1_048_576,
        max_completion_tokens: Some(131_072),
        default_reasoning_effort: Some(ReasoningEffort::Max),
        accepts_images: Some(true),
        supports_video: true,
        supports_encrypted_reasoning: true,
    },
    CuratedKimiModel {
        slug: "kimi-k3",
        name: "Kimi K3",
        description: "Kimi's frontier open-source coding and agent model (1M context)",
        context_window: 1_048_576,
        max_completion_tokens: Some(131_072),
        default_reasoning_effort: Some(ReasoningEffort::Max),
        accepts_images: Some(true),
        supports_video: true,
        supports_encrypted_reasoning: true,
    },
];

pub const CURATED_KIMI_CODE_MODELS: [CuratedKimiModel; 6] = [
    CuratedKimiModel {
        slug: "k3.1-pro",
        name: "Kimi K3.1 Pro",
        description: "Kimi Code's flagship reasoning and coding model (up to 1M context)",
        context_window: 1_048_576,
        max_completion_tokens: Some(131_072),
        default_reasoning_effort: Some(ReasoningEffort::High),
        accepts_images: Some(true),
        supports_video: true,
        supports_encrypted_reasoning: true,
    },
    CuratedKimiModel {
        slug: "k3.1-pro-highspeed",
        name: "Kimi K3.1 Pro Highspeed",
        description: "Kimi Code's low-latency K3.1 Pro coding model (up to 1M context)",
        context_window: 1_048_576,
        max_completion_tokens: Some(131_072),
        default_reasoning_effort: Some(ReasoningEffort::High),
        accepts_images: Some(true),
        supports_video: true,
        supports_encrypted_reasoning: true,
    },
    CuratedKimiModel {
        slug: "k3",
        name: "Kimi K3",
        description: "Kimi Code's K3 coding and agent model (up to 1M context)",
        context_window: 1_048_576,
        max_completion_tokens: Some(131_072),
        default_reasoning_effort: Some(ReasoningEffort::High),
        accepts_images: Some(true),
        supports_video: true,
        supports_encrypted_reasoning: true,
    },
    CuratedKimiModel {
        slug: "k3-256k",
        name: "Kimi K3 256K",
        description: "Kimi Code's K3 model with a fixed 256K context window",
        context_window: 262_144,
        max_completion_tokens: Some(131_072),
        default_reasoning_effort: Some(ReasoningEffort::High),
        accepts_images: Some(true),
        supports_video: false,
        supports_encrypted_reasoning: true,
    },
    CuratedKimiModel {
        slug: "kimi-for-coding",
        name: "Kimi for Coding",
        description: "Kimi Code's K2.8 Preview coding and agent model (1M context)",
        context_window: 1_048_576,
        max_completion_tokens: Some(131_072),
        default_reasoning_effort: Some(ReasoningEffort::Max),
        accepts_images: Some(true),
        supports_video: true,
        supports_encrypted_reasoning: true,
    },
    CuratedKimiModel {
        slug: "kimi-for-coding-highspeed",
        name: "Kimi for Coding Highspeed",
        description: "Kimi Code's low-latency K2.7 Code coding model (256K context)",
        context_window: 262_144,
        max_completion_tokens: Some(131_072),
        default_reasoning_effort: None,
        accepts_images: Some(true),
        supports_video: true,
        supports_encrypted_reasoning: false,
    },
];

/// Look up curated metadata strictly within `endpoint`'s catalog partition so
/// Platform and Code slugs never cross-contaminate.
pub fn curated_kimi_model(
    endpoint: KimiApiEndpoint,
    model_id: &str,
) -> Option<&'static CuratedKimiModel> {
    let models: &[CuratedKimiModel] = match endpoint {
        KimiApiEndpoint::Platform => &CURATED_KIMI_PLATFORM_MODELS,
        KimiApiEndpoint::Code => &CURATED_KIMI_CODE_MODELS,
    };
    models.iter().find(|spec| spec.slug == model_id)
}

/// Regional host cluster within a [`KimiApiEndpoint`] service lane.
///
/// Switching regions preserves the service credential scope (`kimi::api_key`
/// for Platform; `kimi_code::api_key` for Code) while targeting the selected
/// global or China cluster.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KimiRegion {
    #[default]
    Global,
    China,
}

impl KimiRegion {
    pub const fn as_canonical(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::China => "china",
        }
    }

    pub fn from_canonical(value: &str) -> Option<Self> {
        match value.trim() {
            "global" | "overseas" => Some(Self::Global),
            "china" | "cn" => Some(Self::China),
            _ => None,
        }
    }
}

impl std::fmt::Display for KimiRegion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_canonical())
    }
}

/// Kimi exposes separate Platform and Coding services with non-interchangeable
/// credentials and model catalogs.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KimiApiEndpoint {
    #[default]
    Platform,
    Code,
}

impl KimiApiEndpoint {
    pub const fn as_canonical(self) -> &'static str {
        match self {
            Self::Platform => "platform",
            Self::Code => "code",
        }
    }

    pub fn from_canonical(value: &str) -> Option<Self> {
        match value.trim() {
            "platform" => Some(Self::Platform),
            "code" => Some(Self::Code),
            _ => None,
        }
    }

    pub const fn base_url(self) -> &'static str {
        match self {
            Self::Platform => KIMI_PLATFORM_API_BASE_URL,
            Self::Code => KIMI_CODE_API_BASE_URL,
        }
    }

    /// OpenAI-compatible (`/v1`) base URL for a specific regional cluster.
    pub const fn base_url_for_region(self, region: KimiRegion) -> &'static str {
        match (self, region) {
            (Self::Platform, KimiRegion::Global) => KIMI_PLATFORM_API_BASE_URL,
            (Self::Platform, KimiRegion::China) => KIMI_PLATFORM_CN_API_BASE_URL,
            (Self::Code, KimiRegion::Global) => KIMI_CODE_GLOBAL_API_BASE_URL,
            (Self::Code, KimiRegion::China) => KIMI_CODE_API_BASE_URL,
        }
    }

    /// Anthropic Messages API base URL for a specific regional cluster.
    pub const fn messages_base_url_for_region(self, region: KimiRegion) -> &'static str {
        match (self, region) {
            (Self::Platform, KimiRegion::Global) => KIMI_PLATFORM_MESSAGES_API_BASE_URL,
            (Self::Platform, KimiRegion::China) => KIMI_PLATFORM_CN_MESSAGES_API_BASE_URL,
            (Self::Code, KimiRegion::Global) => KIMI_CODE_GLOBAL_MESSAGES_API_BASE_URL,
            (Self::Code, KimiRegion::China) => KIMI_CODE_MESSAGES_API_BASE_URL,
        }
    }

    pub const fn api_key_env(self) -> &'static str {
        match self {
            Self::Platform => KIMI_PLATFORM_API_KEY_ENV,
            Self::Code => KIMI_CODE_API_KEY_ENV,
        }
    }
}

impl std::fmt::Display for KimiApiEndpoint {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_canonical())
    }
}

/// Only provider-owned hosts may receive the application-stored Kimi key.
/// User-configured proxy endpoints remain possible with an explicit per-model
/// `api_key`/`env_key`, whose disclosure is then an intentional BYOK choice.
///
/// Platform covers both global (`api.moonshot.ai`) and China (`api.moonshot.cn`)
/// across `/v1` (Chat/Responses) and `/anthropic` (Messages). Code covers both
/// China (`api.kimi.com`) and Overseas (`api.kimi.ai`) strictly under `/coding`
/// (`/coding` for Messages, `/coding/v1` for Chat/Responses/Models) and fails
/// closed on non-`/coding` paths such as `api.kimi.com/v1`.
pub fn endpoint_for_base_url(base_url: &str) -> Option<KimiApiEndpoint> {
    let Ok(url) = Url::parse(base_url) else {
        return None;
    };
    if url.scheme() != "https" {
        return None;
    }
    match url.host_str() {
        Some("api.moonshot.ai" | "api.moonshot.cn") => Some(KimiApiEndpoint::Platform),
        Some("api.kimi.com" | "api.kimi.ai")
            if url.path() == "/coding" || url.path().starts_with("/coding/") =>
        {
            Some(KimiApiEndpoint::Code)
        }
        _ => None,
    }
}

pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    endpoint_for_base_url(base_url).is_some()
}

fn endpoint_for_effective_base_url(configured: KimiApiEndpoint, base_url: &str) -> KimiApiEndpoint {
    endpoint_for_base_url(base_url).unwrap_or(configured)
}

pub fn effective_endpoint(configured: KimiApiEndpoint) -> KimiApiEndpoint {
    endpoint_for_effective_base_url(configured, &api_base_url(configured))
}

pub fn api_base_url(endpoint: KimiApiEndpoint) -> String {
    std::env::var(KIMI_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| endpoint.base_url().to_owned())
}

pub fn api_base_url_for_region(endpoint: KimiApiEndpoint, region: KimiRegion) -> String {
    std::env::var(KIMI_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| endpoint.base_url_for_region(region).to_owned())
}

fn environment_api_key(endpoint: KimiApiEndpoint) -> Option<String> {
    std::env::var(endpoint.api_key_env())
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

pub fn environment_api_key_is_configured(endpoint: KimiApiEndpoint) -> bool {
    environment_api_key(endpoint).is_some()
}

/// Whether `model_id` is a Kimi Code membership API slug (not Platform).
///
/// Platform uses `kimi-k3*` (e.g. `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed`,
/// `kimi-k3`) on Moonshot; Code uses `k3.1-pro*` / `k3` / `k3-256k` plus the
/// `kimi-for-coding*` family. Keep this slug-based for ACP rebind paths that
/// only see model ids after the service partition is already selected.
pub fn is_code_model_slug(model_id: &str) -> bool {
    let model_id = model_id.trim();
    matches!(
        model_id,
        "k3.1-pro" | "k3.1-pro-highspeed" | "k3" | "k3-256k"
    ) || model_id.starts_with("k3.1-pro-")
        || model_id.starts_with("kimi-for-coding")
}

fn stored_api_key(endpoint: KimiApiEndpoint) -> Option<String> {
    crate::auth::read_kimi_api_key(&crate::util::grok_home::grok_home(), endpoint)
}

fn select_api_key(
    base_url: &str,
    endpoint: KimiApiEndpoint,
    environment_key: Option<String>,
    stored_key: Option<String>,
) -> Option<String> {
    environment_key.or_else(|| {
        (endpoint_for_base_url(base_url) == Some(endpoint))
            .then_some(stored_key)
            .flatten()
    })
}

/// Resolve the credential that may be sent to `base_url`.
///
/// An environment key is an explicit process-level BYOK choice and may be used
/// with the process's explicit endpoint override. The key saved through the UI
/// is provider-owned, so it fails closed unless the destination is an official
/// Kimi/Moonshot host matching the exact service partition.
fn api_key_for_base_url(base_url: &str, endpoint: KimiApiEndpoint) -> Option<String> {
    select_api_key(
        base_url,
        endpoint,
        environment_api_key(endpoint),
        stored_api_key(endpoint),
    )
}

fn credential_fingerprint(api_key: &str) -> String {
    blake3::hash(api_key.as_bytes()).to_hex().to_string()
}

fn kimi_reasoning_efforts(default_effort: ReasoningEffort) -> Vec<ReasoningEffortOption> {
    [
        (
            ReasoningEffort::Low,
            "Low",
            "Faster responses with lighter reasoning",
        ),
        (
            ReasoningEffort::High,
            "High",
            "Balanced reasoning depth for everyday coding",
        ),
        (
            ReasoningEffort::Max,
            "Max",
            "Maximum reasoning depth for hard problems",
        ),
    ]
    .into_iter()
    .map(|(value, label, description)| ReasoningEffortOption {
        id: value.as_str().to_owned(),
        value,
        label: label.to_owned(),
        description: Some(description.to_owned()),
        default: value == default_effort,
    })
    .collect()
}

fn resolve_kimi_modalities(
    wire: &KimiWireModel,
    curated: Option<&CuratedKimiModel>,
) -> (Vec<String>, Option<bool>) {
    if !wire.input_modalities.is_empty() {
        let mut modalities = Vec::new();
        for raw in &wire.input_modalities {
            let normalized = raw.trim().to_ascii_lowercase();
            if !normalized.is_empty() && !modalities.contains(&normalized) {
                modalities.push(normalized);
            }
        }
        match wire.supports_image_in {
            Some(true) if !modalities.iter().any(|m| m == "image") => {
                modalities.push("image".to_owned());
            }
            Some(false) => {
                modalities.retain(|m| m != "image");
            }
            _ => {}
        }
        match wire.supports_video_in {
            Some(true) if !modalities.iter().any(|m| m == "video") => {
                modalities.push("video".to_owned());
            }
            Some(false) => {
                modalities.retain(|m| m != "video");
            }
            _ => {}
        }
        let accepts_images = wire
            .supports_image_in
            .or_else(|| Some(modalities.iter().any(|m| m == "image")));
        return (modalities, accepts_images);
    }

    if wire.supports_image_in.is_some() || wire.supports_video_in.is_some() {
        let accepts_images = wire
            .supports_image_in
            .or_else(|| curated.and_then(|spec| spec.accepts_images));
        let accepts_video = wire
            .supports_video_in
            .or_else(|| curated.map(|spec| spec.supports_video));
        let mut modalities = vec!["text".to_owned()];
        if accepts_images == Some(true) {
            modalities.push("image".to_owned());
        }
        if accepts_video == Some(true) {
            modalities.push("video".to_owned());
        }
        return (modalities, accepts_images);
    }

    if let Some(spec) = curated {
        let mut modalities = vec!["text".to_owned()];
        if spec.accepts_images == Some(true) {
            modalities.push("image".to_owned());
        }
        if spec.supports_video {
            modalities.push("video".to_owned());
        }
        return (modalities, spec.accepts_images);
    }

    (Vec::new(), None)
}

#[derive(Clone, Debug)]
pub(crate) struct KimiModelsCatalog {
    entries: IndexMap<String, ModelEntry>,
    endpoint: KimiApiEndpoint,
    credential_fingerprint: String,
}

impl KimiModelsCatalog {
    pub(crate) fn entries(&self) -> IndexMap<String, ModelEntry> {
        self.entries.clone()
    }

    pub(crate) fn is_authoritative(&self) -> bool {
        !self.entries.is_empty()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct KimiModelsClient {
    /// Built on first use; see `CodexModelsClient::http` for why the OS
    /// trust-store load must stay off the construction path.
    http: crate::lazy_http::LazyHttpClient,
    base_url: String,
    endpoint: KimiApiEndpoint,
}

impl KimiModelsClient {
    pub(crate) fn new(configured_endpoint: KimiApiEndpoint) -> Self {
        let base_url = api_base_url(configured_endpoint);
        Self {
            http: crate::lazy_http::LazyHttpClient::new(),
            endpoint: endpoint_for_effective_base_url(configured_endpoint, &base_url),
            base_url,
        }
    }

    #[cfg(test)]
    fn with_base_url(base_url: impl Into<String>, endpoint: KimiApiEndpoint) -> Self {
        Self {
            http: crate::lazy_http::LazyHttpClient::new(),
            base_url: base_url.into(),
            endpoint,
        }
    }

    pub(crate) async fn query(&self) -> anyhow::Result<Option<KimiModelsCatalog>> {
        if !self.supports_models_query() {
            return Ok(None);
        }
        let Some(api_key) = api_key_for_base_url(&self.base_url, self.endpoint) else {
            return Ok(None);
        };
        self.query_with_key(&api_key).await.map(Some)
    }

    pub(crate) fn has_usable_api_key(&self) -> bool {
        api_key_for_base_url(&self.base_url, self.endpoint).is_some()
    }

    pub(crate) fn endpoint(&self) -> KimiApiEndpoint {
        self.endpoint
    }

    pub(crate) fn supports_models_query(&self) -> bool {
        // Platform and Code both expose OpenAI-compatible `/models`. Live
        // discovery is optional enrichment over the embedded partition; query
        // failures keep the offline catalog for the selected service.
        true
    }

    pub(crate) fn catalog_matches_current_credential(&self, catalog: &KimiModelsCatalog) -> bool {
        catalog.endpoint == self.endpoint
            && api_key_for_base_url(&self.base_url, self.endpoint)
                .map(|key| credential_fingerprint(&key))
                .is_some_and(|fingerprint| fingerprint == catalog.credential_fingerprint)
    }

    async fn query_with_key(&self, api_key: &str) -> anyhow::Result<KimiModelsCatalog> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let response = self
            .http
            .client()
            .get(&url)
            .timeout(KIMI_MODELS_REQUEST_TIMEOUT)
            .bearer_auth(api_key)
            .send()
            .await
            .with_context(|| format!("Kimi models request to {url} failed"))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "Kimi models request returned {status}: {}",
                safe_error_excerpt(&body, api_key)
            ));
        }
        let wire: KimiModelsResponse = response
            .json()
            .await
            .context("Kimi models response was invalid")?;
        let entries = wire
            .data
            .into_iter()
            .filter_map(|model| self.convert_model(model))
            .collect();
        Ok(KimiModelsCatalog {
            entries,
            endpoint: self.endpoint,
            credential_fingerprint: credential_fingerprint(api_key),
        })
    }

    fn convert_model(&self, wire: KimiWireModel) -> Option<(String, ModelEntry)> {
        let id = wire.id.trim();
        if id.is_empty() {
            tracing::warn!("Kimi models response contained an empty id; skipping entry");
            return None;
        }
        let curated = curated_kimi_model(self.endpoint, id);
        let mut info = ModelInfo::fallback(id);
        info.id = Some(id.to_owned());
        info.model = id.to_owned();
        info.base_url = self.base_url.trim_end_matches('/').to_owned();
        info.name = Some(curated.map_or_else(|| id.to_owned(), |spec| spec.name.to_owned()));
        info.description = curated.map(|spec| spec.description.to_owned()).or_else(|| {
            (wire.supports_reasoning == Some(true)).then(|| "Kimi reasoning model".to_owned())
        });
        info.api_backend = ApiBackend::ChatCompletions;
        info.provider = ModelProvider::Kimi;
        info.tool_mode = Some(ToolMode::Direct);
        // Live wire `context_length` always wins (e.g. Kimi Code Plus tier
        // returns 262,144 for `k3.1-pro` instead of 1,048,576).
        let wire_context = [wire.context_length, wire.context_window]
            .into_iter()
            .flatten()
            .find(|&value| value > 0);
        info.context_window = wire_context
            .or_else(|| curated.map(|spec| spec.context_window))
            .and_then(NonZeroU64::new)
            .unwrap_or_else(|| {
                NonZeroU64::new(KIMI_DEFAULT_CONTEXT_WINDOW).expect("non-zero Kimi fallback")
            });
        info.max_completion_tokens = wire
            .max_completion_tokens
            .filter(|&value| value > 0)
            .or_else(|| curated.and_then(|spec| spec.max_completion_tokens));
        // Kimi Code enforces a strict 2 MiB (2,097,152 bytes) total message cap.
        info.max_request_bytes = (self.endpoint == KimiApiEndpoint::Code).then(|| {
            NonZeroU64::new(KIMI_CODE_MAX_REQUEST_BYTES).expect("non-zero Kimi Code 2 MiB cap")
        });

        let (input_modalities, accepts_images) = resolve_kimi_modalities(&wire, curated);
        info.input_modalities = input_modalities.clone();
        info.accepts_images = accepts_images;
        info.supports_temperature = Some(false);
        info.wire_capabilities.use_max_completion_tokens = Some(true);
        info.wire_capabilities.supports_stream_options = Some(true);
        info.wire_capabilities.supports_temperature = Some(false);
        info.wire_capabilities.supports_encrypted_reasoning = curated
            .map(|spec| spec.supports_encrypted_reasoning)
            .or(wire.supports_reasoning);
        info.wire_capabilities.input_modalities = input_modalities;

        // `supports_reasoning` alone does not guarantee adjustable
        // `reasoning_effort` support (e.g. `kimi-for-coding-highspeed` and
        // legacy K2.6/K2.7 have fixed thinking). Expose effort levels only for
        // curated models documented to accept `low | high | max`.
        if let Some(default_effort) = curated.and_then(|spec| spec.default_reasoning_effort) {
            info.reasoning_efforts = kimi_reasoning_efforts(default_effort);
            info.supports_reasoning_effort = true;
            info.reasoning_effort = Some(default_effort);
        } else {
            info.supports_reasoning_effort = false;
            info.reasoning_efforts.clear();
            info.reasoning_effort = None;
        }
        info.supported_in_api = true;
        Some((
            id.to_owned(),
            ModelEntry {
                info,
                api_key: None,
                env_key: Some(EnvKeys::single(self.endpoint.api_key_env())),
                auth_provider: None,
                api_base_url: None,
            },
        ))
    }
}

fn safe_error_excerpt(body: &str, api_key: &str) -> String {
    let sanitized = body
        .replace(api_key, "[REDACTED]")
        .replace(['\r', '\n'], " ");
    sanitized.chars().take(512).collect()
}

#[derive(Debug, Deserialize)]
struct KimiModelsResponse {
    #[serde(default)]
    data: Vec<KimiWireModel>,
}

#[derive(Debug, Default, Deserialize)]
struct KimiWireModel {
    id: String,
    #[serde(default)]
    context_length: Option<u64>,
    #[serde(default)]
    context_window: Option<u64>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    supports_reasoning: Option<bool>,
    #[serde(default)]
    supports_image_in: Option<bool>,
    #[serde(default)]
    supports_video_in: Option<bool>,
    #[serde(default)]
    input_modalities: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::State, http::HeaderMap, routing::get};
    use std::sync::{Arc, Mutex};

    #[test]
    fn trusted_hosts_are_provider_scoped() {
        assert_eq!(
            endpoint_for_base_url("https://api.moonshot.ai/v1"),
            Some(KimiApiEndpoint::Platform)
        );
        assert_eq!(
            endpoint_for_base_url("https://api.moonshot.cn/v1"),
            Some(KimiApiEndpoint::Platform)
        );
        assert_eq!(
            endpoint_for_base_url("https://api.moonshot.ai/anthropic"),
            Some(KimiApiEndpoint::Platform)
        );
        assert_eq!(
            endpoint_for_base_url("https://api.moonshot.cn/anthropic/v1/messages"),
            Some(KimiApiEndpoint::Platform)
        );
        assert_eq!(
            endpoint_for_base_url("https://api.kimi.com/coding/v1"),
            Some(KimiApiEndpoint::Code)
        );
        assert_eq!(
            endpoint_for_base_url("https://api.kimi.ai/coding/v1"),
            Some(KimiApiEndpoint::Code)
        );
        assert_eq!(
            endpoint_for_base_url("https://api.kimi.ai/coding/v1/models"),
            Some(KimiApiEndpoint::Code)
        );
        assert_eq!(
            endpoint_for_base_url("https://api.kimi.com/coding"),
            Some(KimiApiEndpoint::Code)
        );
        assert_eq!(
            endpoint_for_base_url("https://api.kimi.ai/coding"),
            Some(KimiApiEndpoint::Code)
        );
        assert_eq!(
            endpoint_for_base_url("https://api.kimi.ai/coding/v1/messages"),
            Some(KimiApiEndpoint::Code)
        );
        assert!(!is_trusted_api_base_url("https://api.kimi.com/v1"));
        assert!(!is_trusted_api_base_url("https://api.kimi.ai/v1"));
        assert!(!is_trusted_api_base_url("https://api.kimi.com/coding2/v1"));
        assert!(!is_trusted_api_base_url("https://api.x.ai/v1"));
        assert!(!is_trusted_api_base_url("https://moonshot.example/v1"));
        assert!(!is_trusted_api_base_url("http://api.moonshot.ai/v1"));
        assert!(!is_trusted_api_base_url("http://api.kimi.ai/coding/v1"));
    }

    #[test]
    fn endpoint_canonical_values_and_regions_are_stable() {
        assert_eq!(KimiApiEndpoint::default(), KimiApiEndpoint::Platform);
        assert_eq!(KimiApiEndpoint::Platform.as_canonical(), "platform");
        assert_eq!(KimiApiEndpoint::Code.as_canonical(), "code");
        assert_eq!(
            KimiApiEndpoint::from_canonical("platform"),
            Some(KimiApiEndpoint::Platform)
        );
        assert_eq!(
            KimiApiEndpoint::from_canonical("code"),
            Some(KimiApiEndpoint::Code)
        );
        assert_eq!(KimiApiEndpoint::from_canonical("coding"), None);
        assert_eq!(
            serde_json::to_string(&KimiApiEndpoint::Code).unwrap(),
            r#""code""#
        );

        assert_eq!(
            KimiApiEndpoint::Platform.base_url_for_region(KimiRegion::Global),
            KIMI_PLATFORM_API_BASE_URL
        );
        assert_eq!(
            KimiApiEndpoint::Platform.base_url_for_region(KimiRegion::China),
            KIMI_PLATFORM_CN_API_BASE_URL
        );
        assert_eq!(
            KimiApiEndpoint::Code.base_url_for_region(KimiRegion::China),
            KIMI_CODE_API_BASE_URL
        );
        assert_eq!(
            KimiApiEndpoint::Code.base_url_for_region(KimiRegion::Global),
            KIMI_CODE_GLOBAL_API_BASE_URL
        );
        assert_eq!(
            KimiApiEndpoint::Platform.messages_base_url_for_region(KimiRegion::Global),
            KIMI_PLATFORM_MESSAGES_API_BASE_URL
        );
        assert_eq!(
            KimiApiEndpoint::Code.messages_base_url_for_region(KimiRegion::Global),
            KIMI_CODE_GLOBAL_MESSAGES_API_BASE_URL
        );
        assert_eq!(
            KimiRegion::from_canonical("overseas"),
            Some(KimiRegion::Global)
        );
        assert_eq!(KimiRegion::from_canonical("cn"), Some(KimiRegion::China));
        assert_eq!(KimiRegion::from_canonical("mars"), None);
    }

    #[test]
    fn recognized_base_url_override_has_priority_over_configured_service() {
        assert_eq!(
            endpoint_for_effective_base_url(KimiApiEndpoint::Platform, KIMI_CODE_API_BASE_URL),
            KimiApiEndpoint::Code
        );
        assert_eq!(
            endpoint_for_effective_base_url(
                KimiApiEndpoint::Platform,
                KIMI_CODE_GLOBAL_API_BASE_URL
            ),
            KimiApiEndpoint::Code
        );
        assert_eq!(
            endpoint_for_effective_base_url(KimiApiEndpoint::Code, KIMI_PLATFORM_API_BASE_URL),
            KimiApiEndpoint::Platform
        );
        assert_eq!(
            endpoint_for_effective_base_url(KimiApiEndpoint::Code, KIMI_PLATFORM_CN_API_BASE_URL),
            KimiApiEndpoint::Platform
        );
        assert_eq!(
            endpoint_for_effective_base_url(
                KimiApiEndpoint::Code,
                "https://explicit-proxy.example/v1"
            ),
            KimiApiEndpoint::Code,
            "an unclassified explicit proxy keeps the configured credential family"
        );
    }

    #[test]
    fn model_conversion_populates_curated_k31_pro_and_does_not_invent_effort_for_unknown() {
        let platform_client =
            KimiModelsClient::with_base_url(KIMI_PLATFORM_API_BASE_URL, KimiApiEndpoint::Platform);
        let (id, entry) = platform_client
            .convert_model(KimiWireModel {
                id: "kimi-k3.1-pro".to_owned(),
                context_length: Some(1_048_576),
                supports_reasoning: Some(true),
                supports_image_in: Some(true),
                supports_video_in: Some(true),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(id, "kimi-k3.1-pro");
        assert_eq!(entry.info.name.as_deref(), Some("Kimi K3.1 Pro"));
        assert_eq!(entry.info.provider, ModelProvider::Kimi);
        assert_eq!(entry.info.api_backend, ApiBackend::ChatCompletions);
        assert_eq!(entry.info.tool_mode, Some(ToolMode::Direct));
        assert_eq!(entry.info.context_window.get(), 1_048_576);
        assert_eq!(entry.info.max_completion_tokens, Some(131_072));
        assert_eq!(entry.info.max_request_bytes, None);
        assert_eq!(entry.info.supports_temperature, Some(false));
        assert_eq!(entry.info.accepts_images, Some(true));
        assert_eq!(entry.info.input_modalities, vec!["text", "image", "video"]);
        assert!(entry.info.supports_reasoning_effort);
        assert_eq!(entry.info.reasoning_effort, Some(ReasoningEffort::Max));
        assert_eq!(
            entry
                .info
                .reasoning_efforts
                .iter()
                .map(|opt| opt.value)
                .collect::<Vec<_>>(),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Max
            ]
        );
        assert_eq!(
            entry.env_key.unwrap().primary(),
            Some(KIMI_PLATFORM_API_KEY_ENV)
        );

        // Unknown reasoning models must NOT invent adjustable `reasoning_effort` support.
        let (_, unknown) = platform_client
            .convert_model(KimiWireModel {
                id: "kimi-k2-thinking".to_owned(),
                context_length: Some(262_144),
                supports_reasoning: Some(true),
                supports_image_in: Some(false),
                supports_video_in: Some(false),
                ..Default::default()
            })
            .unwrap();
        assert!(!unknown.info.supports_reasoning_effort);
        assert!(unknown.info.reasoning_efforts.is_empty());
        assert_eq!(unknown.info.reasoning_effort, None);
        assert_eq!(unknown.info.accepts_images, Some(false));
        assert_eq!(unknown.info.input_modalities, vec!["text"]);
        assert!(!unknown.info.accepts_images("kimi-k2-thinking"));
    }

    #[test]
    fn code_model_conversion_sets_2mb_cap_respects_wire_context_and_isolates_partitions() {
        let code_client =
            KimiModelsClient::with_base_url(KIMI_CODE_GLOBAL_API_BASE_URL, KimiApiEndpoint::Code);

        // Kimi Code Plus tier returning 262,144 context for `k3.1-pro` overrides curated 1M.
        let (_, k31_plus) = code_client
            .convert_model(KimiWireModel {
                id: "k3.1-pro".to_owned(),
                context_length: Some(262_144),
                supports_reasoning: Some(true),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(k31_plus.info.name.as_deref(), Some("Kimi K3.1 Pro"));
        assert_eq!(k31_plus.info.context_window.get(), 262_144);
        assert_eq!(
            k31_plus.info.max_request_bytes.map(NonZeroU64::get),
            Some(KIMI_CODE_MAX_REQUEST_BYTES)
        );
        assert!(k31_plus.info.supports_reasoning_effort);
        assert_eq!(k31_plus.info.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(k31_plus.info.accepts_images, Some(true));
        assert_eq!(
            k31_plus.info.input_modalities,
            vec!["text", "image", "video"]
        );
        assert_eq!(
            k31_plus.env_key.unwrap().primary(),
            Some(KIMI_CODE_API_KEY_ENV)
        );

        // `k3-256k` supports image but not video; `kimi-for-coding-highspeed` has no effort control.
        let (_, k3_256k) = code_client
            .convert_model(KimiWireModel {
                id: "k3-256k".to_owned(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(k3_256k.info.context_window.get(), 262_144);
        assert_eq!(k3_256k.info.input_modalities, vec!["text", "image"]);

        let (_, k27_fast) = code_client
            .convert_model(KimiWireModel {
                id: "kimi-for-coding-highspeed".to_owned(),
                supports_reasoning: Some(true),
                ..Default::default()
            })
            .unwrap();
        assert!(!k27_fast.info.supports_reasoning_effort);
        assert!(k27_fast.info.reasoning_efforts.is_empty());
        assert_eq!(
            k27_fast.info.max_request_bytes.map(NonZeroU64::get),
            Some(KIMI_CODE_MAX_REQUEST_BYTES)
        );

        // Platform slugs do not inherit curated Platform metadata inside the Code partition.
        assert!(curated_kimi_model(KimiApiEndpoint::Code, "kimi-k3.1-pro").is_none());
        assert!(curated_kimi_model(KimiApiEndpoint::Platform, "k3.1-pro").is_none());
    }

    #[test]
    fn stored_keys_are_isolated_by_service_and_never_leave_owned_hosts() {
        let platform_stored = Some("platform-stored-secret".to_owned());
        assert_eq!(
            select_api_key(
                KIMI_PLATFORM_API_BASE_URL,
                KimiApiEndpoint::Platform,
                None,
                platform_stored.clone()
            )
            .as_deref(),
            Some("platform-stored-secret")
        );
        assert_eq!(
            select_api_key(
                KIMI_PLATFORM_CN_API_BASE_URL,
                KimiApiEndpoint::Platform,
                None,
                platform_stored.clone()
            )
            .as_deref(),
            Some("platform-stored-secret")
        );
        assert_eq!(
            select_api_key(
                KIMI_CODE_API_BASE_URL,
                KimiApiEndpoint::Platform,
                None,
                platform_stored.clone()
            ),
            None,
            "a Platform key must not authenticate the Code service"
        );
        assert_eq!(
            select_api_key(
                KIMI_CODE_GLOBAL_API_BASE_URL,
                KimiApiEndpoint::Platform,
                None,
                platform_stored.clone()
            ),
            None,
            "a Platform key must not authenticate Overseas Kimi Code"
        );
        assert_eq!(
            select_api_key(
                "https://proxy.example/v1",
                KimiApiEndpoint::Platform,
                None,
                platform_stored
            ),
            None
        );
        assert_eq!(
            select_api_key(
                "https://proxy.example/v1",
                KimiApiEndpoint::Code,
                Some("explicit-environment-secret".to_owned()),
                None,
            )
            .as_deref(),
            Some("explicit-environment-secret")
        );
        assert_eq!(
            select_api_key(
                KIMI_CODE_API_BASE_URL,
                KimiApiEndpoint::Code,
                None,
                Some("code-stored-secret".to_owned())
            )
            .as_deref(),
            Some("code-stored-secret")
        );
        assert_eq!(
            select_api_key(
                KIMI_CODE_GLOBAL_API_BASE_URL,
                KimiApiEndpoint::Code,
                None,
                Some("code-stored-secret".to_owned())
            )
            .as_deref(),
            Some("code-stored-secret")
        );
        assert_eq!(
            select_api_key(
                KIMI_PLATFORM_CN_API_BASE_URL,
                KimiApiEndpoint::Code,
                None,
                Some("code-stored-secret".to_owned())
            ),
            None,
            "a Code key must not authenticate CN Platform"
        );
    }

    #[tokio::test]
    async fn code_catalog_query_skips_without_usable_key() {
        let client =
            KimiModelsClient::with_base_url("http://127.0.0.1:1/coding/v1", KimiApiEndpoint::Code);
        assert!(client.supports_models_query());
        assert!(
            client.query().await.unwrap().is_none(),
            "without a Code credential the live query must not attempt the network"
        );
    }

    #[test]
    fn code_model_slug_classifier_covers_k31_k3_and_coding_family() {
        assert!(is_code_model_slug("k3.1-pro"));
        assert!(is_code_model_slug("k3.1-pro-highspeed"));
        assert!(is_code_model_slug("k3"));
        assert!(is_code_model_slug("k3-256k"));
        assert!(is_code_model_slug("kimi-for-coding"));
        assert!(is_code_model_slug("kimi-for-coding-highspeed"));
        assert!(!is_code_model_slug("kimi-k3.1-pro"));
        assert!(!is_code_model_slug("kimi-k3.1-pro-highspeed"));
        assert!(!is_code_model_slug("kimi-k3"));
        assert!(!is_code_model_slug("grok-4.5"));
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
    async fn model_query_uses_bearer_auth_and_preserves_context_and_modalities() {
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
                        "id": "kimi-k3.1-pro",
                        "context_length": 1_048_576,
                        "supports_image_in": true,
                        "supports_video_in": true,
                        "supports_reasoning": true
                    },
                    {
                        "id": "kimi-k3",
                        "context_length": 1_048_576,
                        "supports_image_in": true,
                        "supports_video_in": false,
                        "supports_reasoning": true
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

        let client = KimiModelsClient::with_base_url(
            format!("http://{address}/v1"),
            KimiApiEndpoint::Platform,
        );
        let catalog = client.query_with_key("model-query-canary").await.unwrap();
        let entries = catalog.entries();
        assert_eq!(
            entries["kimi-k3.1-pro"].info.context_window.get(),
            1_048_576
        );
        assert_eq!(entries["kimi-k3.1-pro"].info.accepts_images, Some(true));
        assert_eq!(
            entries["kimi-k3.1-pro"].info.input_modalities,
            vec!["text", "image", "video"]
        );
        assert_eq!(entries["kimi-k3"].info.context_window.get(), 1_048_576);
        assert_eq!(entries["kimi-k3"].info.provider, ModelProvider::Kimi);
        assert_eq!(
            entries["kimi-k3"].info.input_modalities,
            vec!["text", "image"]
        );
        assert_eq!(
            capture.0.lock().unwrap().as_deref(),
            Some("Bearer model-query-canary")
        );

        // Explicit `input_modalities` array from `/models` deduplicates and sets `accepts_images`.
        let (_, array_model) = client
            .convert_model(KimiWireModel {
                id: "kimi-future-vision".to_owned(),
                input_modalities: vec!["Text".to_owned(), "Image".to_owned(), "image".to_owned()],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(array_model.info.input_modalities, vec!["text", "image"]);
        assert_eq!(array_model.info.accepts_images, Some(true));
    }
}
