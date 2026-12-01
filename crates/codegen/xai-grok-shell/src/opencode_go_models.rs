//! Provider-isolated OpenCode Go model discovery.
//!
//! OpenCode Go's `/inference/go/v1/models` endpoint is authoritative for
//! workspace availability and embeds `models.dev` v2 metadata (protocol routing,
//! limits, modalities, capabilities, and `canonical_id`). When an item omits
//! embedded protocol metadata (degraded mode), discovery lazily falls back to
//! `models.dev/api.json`. Unknown models or unsupported SDKs fail closed.

use crate::agent::config::{EnvKeys, ModelEntry, ModelInfo};
use anyhow::{Context, anyhow};
use indexmap::IndexMap;
use reqwest::header::USER_AGENT;
use serde::Deserialize;
use std::num::NonZeroU64;
use std::time::Duration;
use url::Url;
use xai_grok_sampler::AuthScheme;
use xai_grok_sampling_types::{
    ApiBackend, ModelProvider, ModelWireCapabilities, ReasoningEffort, ReasoningEffortOption,
    ToolMode, ToolSearchCapability,
};

pub const OPENCODE_GO_INFERENCE_ROOT: &str = "https://opencode.ai/inference/go";
pub const OPENCODE_GO_API_BASE_URL: &str = "https://opencode.ai/inference/go/v1";
pub const OPENCODE_GO_API_BASE_URL_ENV: &str = "OPENGROK_OPENCODE_GO_API_BASE_URL";
pub const OPENCODE_GO_MODELS_DEV_URL: &str = "https://models.dev/api.json";
pub const OPENCODE_GO_MODELS_DEV_URL_ENV: &str = "OPENGROK_OPENCODE_GO_MODELS_DEV_URL";
pub const OPENCODE_GO_API_KEY_ENV: &str = "OPENCODE_API_KEY";
const OPENCODE_GO_MODELS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const OPENCODE_GO_MODELS_DEV_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OpenCodeGoModelDescriptor {
    pub key: String,
    pub id: String,
    pub name: String,
    pub api_backend: ApiBackend,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OpenCodeGoUsageWindow {
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub percent: Option<u8>,
    #[serde(default, rename = "resetsAt")]
    pub resets_at: Option<String>,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OpenCodeGoUsageMeters {
    #[serde(default)]
    pub rolling: Option<OpenCodeGoUsageWindow>,
    #[serde(default)]
    pub weekly: Option<OpenCodeGoUsageWindow>,
    #[serde(default)]
    pub monthly: Option<OpenCodeGoUsageWindow>,
}

#[allow(dead_code)]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OpenCodeGoUsageResponse {
    #[serde(default)]
    pub usage: OpenCodeGoUsageMeters,
}

pub fn is_trusted_api_base_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    url.scheme() == "https" && url.host_str() == Some("opencode.ai")
}

pub fn api_base_url() -> String {
    std::env::var(OPENCODE_GO_API_BASE_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| OPENCODE_GO_API_BASE_URL.to_owned())
}

fn models_dev_url() -> String {
    std::env::var(OPENCODE_GO_MODELS_DEV_URL_ENV)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| OPENCODE_GO_MODELS_DEV_URL.to_owned())
}

fn opencode_go_user_agent() -> String {
    format!("open-grok/{}", xai_grok_version::version())
}

fn inference_root(base_url: &str) -> Option<&str> {
    let trimmed = base_url.trim().trim_end_matches('/');
    for suffix in [
        "/v1/models",
        "/v1/usage",
        "/openai/v1",
        "/anthropic/v1",
        "/google/v1beta",
        "/v1",
    ] {
        if let Some(root) = trimmed.strip_suffix(suffix)
            && root.ends_with("/inference/go")
        {
            return Some(root);
        }
    }
    trimmed.ends_with("/inference/go").then_some(trimmed)
}

fn models_inventory_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/models") {
        return trimmed.to_owned();
    }
    if let Some(root) = inference_root(trimmed) {
        return format!("{root}/v1/models");
    }
    format!("{trimmed}/models")
}

#[allow(dead_code)]
fn usage_endpoint_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/usage") {
        return trimmed.to_owned();
    }
    if let Some(root) = inference_root(trimmed) {
        return format!("{root}/v1/usage");
    }
    format!("{trimmed}/usage")
}

fn same_origin(left: &str, right: &str) -> bool {
    let (Ok(left), Ok(right)) = (Url::parse(left), Url::parse(right)) else {
        return false;
    };
    left.scheme() == right.scheme()
        && left.host_str() == right.host_str()
        && left.port_or_known_default() == right.port_or_known_default()
}

/// Resolve the per-protocol inference base URL for one OpenCode Go model.
///
/// Wire-supplied `api.<proto>.base_url` is accepted only when it targets the
/// trusted `https://opencode.ai` host or shares the caller's configured origin,
/// preventing untrusted redirects from capturing OpenCode Go credentials.
fn resolve_protocol_base_url(
    client_base_url: &str,
    api_backend: ApiBackend,
    wire_base_url: Option<&str>,
) -> String {
    if let Some(candidate) = wire_base_url
        .map(|url| url.trim().trim_end_matches('/'))
        .filter(|url| !url.is_empty())
        && (is_trusted_api_base_url(candidate) || same_origin(client_base_url, candidate))
    {
        return candidate.to_owned();
    }
    let trimmed = client_base_url.trim().trim_end_matches('/');
    if let Some(root) = inference_root(trimmed) {
        return match api_backend {
            ApiBackend::ChatCompletions | ApiBackend::Responses => format!("{root}/openai/v1"),
            ApiBackend::Messages => format!("{root}/anthropic/v1"),
            ApiBackend::GoogleAiStudio => format!("{root}/google/v1beta"),
        };
    }
    // Legacy `/zen/go/v1` returns HTTP 404 for Gemini generate-content (`senpi#3377`).
    if is_trusted_api_base_url(trimmed) && api_backend == ApiBackend::GoogleAiStudio {
        return format!("{OPENCODE_GO_INFERENCE_ROOT}/google/v1beta");
    }
    trimmed.to_owned()
}

fn environment_api_key() -> Option<String> {
    std::env::var(OPENCODE_GO_API_KEY_ENV)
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
        ModelProvider::OpenCodeGo,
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

#[derive(Clone, Debug)]
pub(crate) struct OpenCodeGoModelsCatalog {
    entries: IndexMap<String, ModelEntry>,
    descriptors: Vec<OpenCodeGoModelDescriptor>,
    credential_fingerprint: String,
    warnings: Vec<String>,
}

impl OpenCodeGoModelsCatalog {
    pub(crate) fn entries(&self) -> IndexMap<String, ModelEntry> {
        self.entries.clone()
    }

    pub(crate) fn descriptors(&self) -> Vec<OpenCodeGoModelDescriptor> {
        self.descriptors.clone()
    }

    pub(crate) fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub(crate) fn is_authoritative(&self) -> bool {
        true
    }
}

#[derive(Clone, Debug)]
pub(crate) struct OpenCodeGoModelsClient {
    http: crate::lazy_http::LazyHttpClient,
    base_url: String,
    models_dev_url: String,
}

impl OpenCodeGoModelsClient {
    pub(crate) fn new() -> Self {
        Self {
            http: crate::lazy_http::LazyHttpClient::new(),
            base_url: api_base_url(),
            models_dev_url: models_dev_url(),
        }
    }

    #[cfg(test)]
    fn with_urls(base_url: impl Into<String>, models_dev_url: impl Into<String>) -> Self {
        Self {
            http: crate::lazy_http::LazyHttpClient::new(),
            base_url: base_url.into(),
            models_dev_url: models_dev_url.into(),
        }
    }

    pub(crate) async fn query(&self) -> anyhow::Result<Option<OpenCodeGoModelsCatalog>> {
        let Some(api_key) = api_key_for_base_url(&self.base_url) else {
            return Ok(None);
        };
        self.query_with_key(&api_key).await.map(Some)
    }

    #[allow(dead_code)]
    pub(crate) async fn query_usage(&self) -> anyhow::Result<Option<OpenCodeGoUsageResponse>> {
        let Some(api_key) = api_key_for_base_url(&self.base_url) else {
            return Ok(None);
        };
        self.query_usage_with_key(&api_key).await.map(Some)
    }

    pub(crate) fn has_usable_api_key(&self) -> bool {
        api_key_for_base_url(&self.base_url).is_some()
    }

    pub(crate) fn catalog_matches_current_credential(
        &self,
        catalog: &OpenCodeGoModelsCatalog,
    ) -> bool {
        api_key_for_base_url(&self.base_url)
            .map(|key| credential_fingerprint(&key))
            .is_some_and(|fingerprint| fingerprint == catalog.credential_fingerprint)
    }

    async fn fetch_models_dev(&self) -> anyhow::Result<ModelsDevProvider> {
        let metadata_response = self
            .http
            .client()
            .get(&self.models_dev_url)
            .timeout(OPENCODE_GO_MODELS_DEV_REQUEST_TIMEOUT)
            .header(USER_AGENT, opencode_go_user_agent())
            .send()
            .await
            .with_context(|| "OpenCode Go metadata request failed")?;
        let metadata_status = metadata_response.status();
        if !metadata_status.is_success() {
            return Err(anyhow!(
                "OpenCode Go metadata request returned {metadata_status}"
            ));
        }
        // Isolate to the `opencode-go` object. models.dev is a global catalog;
        // sibling providers can carry schema the rest of this file does not
        // model (null effort tokens, unexpected types) and must not fail
        // OpenCode Go discovery.
        let metadata: ModelsDevCatalog = metadata_response
            .json()
            .await
            .context("OpenCode Go models.dev response was invalid")?;
        metadata
            .opencode_go
            .ok_or_else(|| anyhow!("models.dev did not contain the opencode-go provider"))
    }

    async fn query_with_key(&self, api_key: &str) -> anyhow::Result<OpenCodeGoModelsCatalog> {
        let models_url = models_inventory_url(&self.base_url);
        let models_response = self
            .http
            .client()
            .get(&models_url)
            .timeout(OPENCODE_GO_MODELS_REQUEST_TIMEOUT)
            .header(USER_AGENT, opencode_go_user_agent())
            .bearer_auth(api_key)
            .send()
            .await
            .with_context(|| "OpenCode Go model discovery request failed")?;

        let models_status = models_response.status();
        if !models_status.is_success() {
            let body = models_response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "OpenCode Go models request returned {models_status}: {}",
                safe_error_excerpt(&body, api_key)
            ));
        }

        let available: OpenCodeGoModelsResponse = models_response
            .json()
            .await
            .context("OpenCode Go models response was invalid")?;

        // `/inference/go/v1/models` embeds models.dev v2 metadata directly.
        // Only fetch `models.dev/api.json` lazily when at least one chat model
        // lacks embedded protocol metadata (degraded mode or legacy endpoint).
        let needs_models_dev = available.data.iter().any(|wire| {
            let id = wire.id.trim();
            !id.is_empty()
                && is_chat_model_type(wire.model_type.as_deref())
                && resolve_wire_protocol(wire).is_none()
        });
        let has_any_v2_protocol = available.data.iter().any(|wire| {
            let id = wire.id.trim();
            !id.is_empty()
                && is_chat_model_type(wire.model_type.as_deref())
                && resolve_wire_protocol(wire).is_some()
        });

        let mut extra_warnings = Vec::new();
        let fallback_provider = if needs_models_dev {
            match self.fetch_models_dev().await {
                Ok(provider) => Some(provider),
                Err(err) if !has_any_v2_protocol => return Err(err),
                Err(err) => {
                    extra_warnings.push(format!(
                        "OpenCode Go models.dev fallback unavailable ({err}); using embedded v2 metadata only"
                    ));
                    None
                }
            }
        } else {
            None
        };

        let mut catalog = self.catalog_from_wire(available, fallback_provider.as_ref(), api_key);
        catalog.warnings.extend(extra_warnings);
        Ok(catalog)
    }

    #[allow(dead_code)]
    async fn query_usage_with_key(&self, api_key: &str) -> anyhow::Result<OpenCodeGoUsageResponse> {
        let url = usage_endpoint_url(&self.base_url);
        let response = self
            .http
            .client()
            .get(&url)
            .timeout(OPENCODE_GO_MODELS_REQUEST_TIMEOUT)
            .header(USER_AGENT, opencode_go_user_agent())
            .bearer_auth(api_key)
            .send()
            .await
            .with_context(|| "OpenCode Go usage request failed")?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "OpenCode Go usage request returned {status}: {}",
                safe_error_excerpt(&body, api_key)
            ));
        }
        response
            .json()
            .await
            .context("OpenCode Go usage response was invalid")
    }

    fn catalog_from_wire(
        &self,
        available: OpenCodeGoModelsResponse,
        fallback_provider: Option<&ModelsDevProvider>,
        api_key: &str,
    ) -> OpenCodeGoModelsCatalog {
        let mut entries = IndexMap::new();
        let mut descriptors = Vec::new();
        let mut warnings = Vec::new();

        for wire in available.data {
            let id = wire.id.trim().to_owned();
            if id.is_empty() {
                continue;
            }
            let fallback_metadata = fallback_provider.and_then(|p| p.models.get(&id));

            // Exclude non-chat models (embeddings, decision, image, audio, etc.).
            let effective_type = wire
                .model_type
                .as_deref()
                .or_else(|| fallback_metadata.and_then(|m| m.model_type.as_deref()));
            if !is_chat_model_type(effective_type) {
                continue;
            }

            // Exclude non-tool-capable models when capability is explicitly false.
            let supports_tools = wire
                .capabilities
                .as_ref()
                .and_then(|c| c.tools.as_ref())
                .and_then(OpenCodeGoToolsCapability::is_supported)
                .or(wire.tool_call)
                .or_else(|| fallback_metadata.and_then(|m| m.tool_call));
            if supports_tools == Some(false) {
                continue;
            }

            // Normalize input/output modalities and exclude non-text models.
            let raw_modalities = wire
                .modalities
                .as_ref()
                .or_else(|| fallback_metadata.and_then(|m| m.modalities.as_ref()));
            let input_modalities = raw_modalities
                .map(|m| normalize_modalities(&m.input))
                .unwrap_or_default();
            let output_modalities = raw_modalities
                .map(|m| normalize_modalities(&m.output))
                .unwrap_or_default();
            if !input_modalities.is_empty() && !input_modalities.iter().any(|m| m == "text") {
                continue;
            }
            if !output_modalities.is_empty() && !output_modalities.iter().any(|m| m == "text") {
                continue;
            }

            let (api_backend, auth_scheme, wire_base_url) =
                if let Some(resolved) = resolve_wire_protocol(&wire) {
                    resolved
                } else if let Some(provider) = fallback_provider {
                    let Some(metadata) = fallback_metadata else {
                        warnings.push(format!(
                            "OpenCode Go model `{id}` has no models.dev metadata"
                        ));
                        continue;
                    };
                    let sdk = metadata
                        .provider
                        .as_ref()
                        .and_then(|provider| provider.npm.as_deref())
                        .unwrap_or(provider.npm.as_str());
                    let Some((api_backend, auth_scheme)) = protocol_for_sdk(sdk) else {
                        warnings.push(format!(
                            "OpenCode Go model `{id}` uses unsupported SDK metadata `{sdk}`"
                        ));
                        continue;
                    };
                    (api_backend, auth_scheme, None)
                } else {
                    warnings.push(format!(
                        "OpenCode Go model `{id}` has no supported protocol metadata"
                    ));
                    continue;
                };

            let key = format!("opencode-go:{id}");
            let name = wire
                .name
                .as_deref()
                .map(str::trim)
                .filter(|n| !n.is_empty())
                .map(str::to_owned)
                .or_else(|| {
                    fallback_metadata
                        .and_then(|m| m.name.as_deref())
                        .map(str::trim)
                        .filter(|n| !n.is_empty())
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| id.clone());
            let description = wire
                .description
                .clone()
                .or_else(|| fallback_metadata.and_then(|m| m.description.clone()));

            let context_window = wire
                .limit
                .as_ref()
                .and_then(|limit| limit.context.or(limit.input))
                .or_else(|| {
                    fallback_metadata
                        .and_then(|m| m.limit.as_ref())
                        .and_then(|limit| limit.context.or(limit.input))
                })
                .and_then(NonZeroU64::new)
                .unwrap_or_else(|| NonZeroU64::new(200_000).expect("non-zero fallback"));

            let max_completion_tokens = wire
                .limit
                .as_ref()
                .and_then(|limit| limit.output)
                .or_else(|| {
                    fallback_metadata
                        .and_then(|m| m.limit.as_ref())
                        .and_then(|limit| limit.output)
                })
                .filter(|&output| output > 0)
                .and_then(|output| u32::try_from(output).ok());

            let accepts_images = (!input_modalities.is_empty())
                .then(|| input_modalities.iter().any(|m| m == "image"));

            let supports_temperature = wire
                .capabilities
                .as_ref()
                .and_then(|c| c.temperature)
                .or(wire.temperature)
                .or_else(|| fallback_metadata.and_then(|m| m.temperature));

            let supports_structured_outputs = wire
                .capabilities
                .as_ref()
                .and_then(|c| c.structured_output)
                .or(wire.structured_output)
                .or_else(|| fallback_metadata.and_then(|m| m.structured_output));

            let canonical_model_id = wire
                .canonical_id
                .as_deref()
                .or_else(|| fallback_metadata.and_then(|m| m.canonical_id.as_deref()))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);

            let tool_search = if api_backend == ApiBackend::Messages
                && canonical_model_id
                    .as_deref()
                    .is_some_and(is_anthropic_claude_canonical_id)
            {
                ToolSearchCapability::AnthropicMessagesToolSearch
            } else {
                ToolSearchCapability::ClientSideOnly
            };

            let mut info = ModelInfo::fallback(&key);
            info.id = Some(key.clone());
            info.model = id.clone();
            info.base_url =
                resolve_protocol_base_url(&self.base_url, api_backend, wire_base_url.as_deref());
            info.name = Some(name.clone());
            info.description = description;
            info.api_backend = api_backend;
            info.auth_scheme = auth_scheme;
            info.provider = ModelProvider::OpenCodeGo;
            info.tool_mode = Some(ToolMode::Direct);
            info.context_window = context_window;
            info.max_completion_tokens = max_completion_tokens;
            info.input_modalities = input_modalities.clone();
            info.accepts_images = accepts_images;
            info.supports_temperature = supports_temperature;
            info.wire_capabilities = ModelWireCapabilities {
                supports_temperature,
                supports_structured_outputs,
                supports_prompt_cache_key: Some(api_backend == ApiBackend::Responses),
                supports_encrypted_reasoning: Some(api_backend == ApiBackend::Responses),
                tool_search: Some(tool_search),
                canonical_model_id,
                input_modalities,
                ..Default::default()
            };
            info.supported_in_api = true;

            let efforts = reasoning_efforts_from_wire(&wire, fallback_metadata);
            info.supports_reasoning_effort = !efforts.is_empty();
            info.reasoning_effort = efforts
                .iter()
                .find(|option| option.default)
                .map(|option| option.value);
            info.reasoning_efforts = efforts;

            entries.insert(
                key.clone(),
                ModelEntry {
                    info,
                    api_key: None,
                    env_key: Some(EnvKeys::single(OPENCODE_GO_API_KEY_ENV)),
                    auth_provider: None,
                    api_base_url: None,
                },
            );
            descriptors.push(OpenCodeGoModelDescriptor {
                key,
                id,
                name,
                api_backend,
            });
        }
        descriptors.sort_by(|left, right| left.name.cmp(&right.name).then(left.id.cmp(&right.id)));
        OpenCodeGoModelsCatalog {
            entries,
            descriptors,
            credential_fingerprint: credential_fingerprint(api_key),
            warnings,
        }
    }
}

fn is_chat_model_type(model_type: Option<&str>) -> bool {
    model_type
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .is_none_or(|value| value.eq_ignore_ascii_case("chat"))
}

fn is_anthropic_claude_canonical_id(canonical_id: &str) -> bool {
    let lower = canonical_id.trim().to_ascii_lowercase();
    lower.starts_with("anthropic/claude-") || lower.starts_with("anthropic/claude_")
}

fn normalize_modality_token(raw: &str) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    if lower == "text" || lower.starts_with("text/") {
        Some("text".to_owned())
    } else if lower == "image" || lower.starts_with("image/") {
        Some("image".to_owned())
    } else if lower == "pdf" || lower == "application/pdf" {
        Some("pdf".to_owned())
    } else if lower == "audio" || lower.starts_with("audio/") {
        Some("audio".to_owned())
    } else if lower == "video" || lower.starts_with("video/") {
        Some("video".to_owned())
    } else {
        Some(lower)
    }
}

fn normalize_modalities(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for token in raw {
        let Some(normalized) = normalize_modality_token(token) else {
            continue;
        };
        if !out.contains(&normalized) {
            out.push(normalized);
        }
    }
    out
}

fn protocol_for_sdk(sdk: &str) -> Option<(ApiBackend, AuthScheme)> {
    match sdk.trim() {
        "@ai-sdk/anthropic" | "@opencode/ai/providers/anthropic" => {
            Some((ApiBackend::Messages, AuthScheme::Bearer))
        }
        "@ai-sdk/openai" | "@opencode/ai/providers/openai" => {
            Some((ApiBackend::Responses, AuthScheme::Bearer))
        }
        "@ai-sdk/openai-compatible" | "@opencode/ai/providers/openai-compatible" => {
            Some((ApiBackend::ChatCompletions, AuthScheme::Bearer))
        }
        "@ai-sdk/google" | "@opencode/ai/providers/google" => {
            Some((ApiBackend::GoogleAiStudio, AuthScheme::Bearer))
        }
        _ => None,
    }
}

fn protocol_for_api_key(key: &str) -> Option<(ApiBackend, AuthScheme)> {
    match key.trim().to_ascii_lowercase().as_str() {
        "messages" => Some((ApiBackend::Messages, AuthScheme::Bearer)),
        "responses" => Some((ApiBackend::Responses, AuthScheme::Bearer)),
        "chat-completions" | "chat_completions" => {
            Some((ApiBackend::ChatCompletions, AuthScheme::Bearer))
        }
        "generate-content" | "generate_content" => {
            Some((ApiBackend::GoogleAiStudio, AuthScheme::Bearer))
        }
        _ => None,
    }
}

fn resolve_wire_protocol(
    wire: &OpenCodeGoWireModel,
) -> Option<(ApiBackend, AuthScheme, Option<String>)> {
    let api = wire.api.as_ref()?;
    for preferred in [
        "messages",
        "responses",
        "generate-content",
        "generate_content",
        "chat-completions",
        "chat_completions",
    ] {
        if let Some(entry) = api.get(preferred)
            && let Some((backend, auth_scheme)) = protocol_for_api_key(preferred)
        {
            return Some((backend, auth_scheme, entry.base_url.clone()));
        }
    }
    for (key, entry) in api {
        let lower = key.trim().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "embeddings"
                | "embedding"
                | "decisions"
                | "decision"
                | "systemone"
                | "images"
                | "image"
        ) {
            continue;
        }
        let sdk = entry
            .sdk
            .as_ref()
            .and_then(|sdk| sdk.aisdk.as_deref().or(sdk.opencodeai.as_deref()));
        if let Some((backend, auth_scheme)) = sdk.and_then(protocol_for_sdk) {
            return Some((backend, auth_scheme, entry.base_url.clone()));
        }
    }
    None
}

fn effort_options_from_tokens(tokens: &[Option<String>]) -> Vec<ReasoningEffortOption> {
    let mut seen = Vec::new();
    for token in tokens {
        let Some(token) = token.as_deref() else {
            continue;
        };
        let Ok(effort) = token.parse::<ReasoningEffort>() else {
            continue;
        };
        if !seen.contains(&effort) {
            seen.push(effort);
        }
    }
    seen.into_iter()
        .map(|value| ReasoningEffortOption {
            id: value.as_str().to_owned(),
            value,
            label: effort_label(value).to_owned(),
            description: None,
            default: false,
        })
        .collect()
}

fn reasoning_efforts_from_wire(
    wire: &OpenCodeGoWireModel,
    fallback: Option<&ModelsDevModel>,
) -> Vec<ReasoningEffortOption> {
    if let Some(reasoning) = wire
        .capabilities
        .as_ref()
        .and_then(|c| c.reasoning.as_ref())
    {
        return match reasoning {
            OpenCodeGoReasoningCapability::Bool(false) => Vec::new(),
            OpenCodeGoReasoningCapability::Bool(true) => fallback
                .map(reasoning_efforts_from_metadata)
                .unwrap_or_default(),
            OpenCodeGoReasoningCapability::Object { supported, effort } => {
                if *supported == Some(false) {
                    return Vec::new();
                }
                match effort.as_deref() {
                    Some(tokens) => effort_options_from_tokens(tokens),
                    None => fallback
                        .map(reasoning_efforts_from_metadata)
                        .unwrap_or_default(),
                }
            }
        };
    }
    if wire.reasoning.is_some() || wire.reasoning_options.is_some() {
        return reasoning_efforts_from_v1_fields(wire.reasoning, wire.reasoning_options.as_deref());
    }
    fallback
        .map(reasoning_efforts_from_metadata)
        .unwrap_or_default()
}

/// Effort menu from models.dev `reasoning_options`.
///
/// Only `type: "effort"` entries map onto Open Grok's `reasoning_effort`
/// control. `toggle` / `budget_tokens` entries describe a different wire
/// shape Open Grok does not send, so they are ignored. An absent, null, or
/// empty effort list stays fail-closed (no menu), matching OpenRouter's
/// `supported_efforts` contract. models.dev carries no default, so no option
/// is marked default and `reasoning_effort` stays unset (gateway default).
fn reasoning_efforts_from_metadata(metadata: &ModelsDevModel) -> Vec<ReasoningEffortOption> {
    reasoning_efforts_from_v1_fields(metadata.reasoning, metadata.reasoning_options.as_deref())
}

fn reasoning_efforts_from_v1_fields(
    reasoning: Option<bool>,
    reasoning_options: Option<&[ModelsDevReasoningOption]>,
) -> Vec<ReasoningEffortOption> {
    if reasoning == Some(false) {
        return Vec::new();
    }
    let mut tokens = Vec::new();
    for option in reasoning_options.unwrap_or(&[]) {
        let is_effort = option
            .option_type
            .as_deref()
            .is_some_and(|kind| kind.eq_ignore_ascii_case("effort"));
        if !is_effort {
            continue;
        }
        tokens.extend(option.values.as_deref().unwrap_or(&[]).iter().cloned());
    }
    effort_options_from_tokens(&tokens)
}

fn effort_label(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::None => "None",
        ReasoningEffort::Minimal => "Minimal",
        ReasoningEffort::Low => "Low",
        ReasoningEffort::Medium => "Medium",
        ReasoningEffort::High => "High",
        ReasoningEffort::Xhigh => "Xhigh",
        ReasoningEffort::Max => "Max",
        ReasoningEffort::Ultra => "Ultra",
    }
}

fn safe_error_excerpt(body: &str, api_key: &str) -> String {
    let sanitized = body
        .replace(api_key, "[REDACTED]")
        .replace(['\r', '\n'], " ");
    sanitized.chars().take(512).collect()
}

#[derive(Debug, Deserialize)]
struct OpenCodeGoModelsResponse {
    #[serde(default)]
    data: Vec<OpenCodeGoWireModel>,
}

#[derive(Debug, Default, Deserialize)]
struct OpenCodeGoWireModel {
    id: String,
    #[serde(default, rename = "type")]
    model_type: Option<String>,
    #[serde(default)]
    canonical_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    limit: Option<OpenCodeGoLimit>,
    #[serde(default)]
    modalities: Option<OpenCodeGoModalities>,
    #[serde(default)]
    capabilities: Option<OpenCodeGoCapabilities>,
    #[serde(default)]
    api: Option<IndexMap<String, OpenCodeGoApiProtocol>>,
    #[serde(default)]
    tool_call: Option<bool>,
    #[serde(default)]
    temperature: Option<bool>,
    #[serde(default)]
    structured_output: Option<bool>,
    #[serde(default)]
    reasoning: Option<bool>,
    #[serde(default)]
    reasoning_options: Option<Vec<ModelsDevReasoningOption>>,
}

#[derive(Debug, Default, Deserialize)]
struct OpenCodeGoLimit {
    #[serde(default)]
    context: Option<u64>,
    #[serde(default)]
    input: Option<u64>,
    #[serde(default)]
    output: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
struct OpenCodeGoModalities {
    #[serde(default)]
    input: Vec<String>,
    #[serde(default)]
    output: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct OpenCodeGoCapabilities {
    #[serde(default)]
    tools: Option<OpenCodeGoToolsCapability>,
    #[serde(default)]
    temperature: Option<bool>,
    #[serde(default)]
    structured_output: Option<bool>,
    #[serde(default)]
    reasoning: Option<OpenCodeGoReasoningCapability>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenCodeGoToolsCapability {
    Bool(bool),
    Object {
        #[serde(default)]
        supported: Option<bool>,
    },
}

impl OpenCodeGoToolsCapability {
    fn is_supported(&self) -> Option<bool> {
        match self {
            Self::Bool(supported) => Some(*supported),
            Self::Object { supported } => *supported,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenCodeGoReasoningCapability {
    Bool(bool),
    Object {
        #[serde(default)]
        supported: Option<bool>,
        /// models.dev-backed effort lists may include `null` entries; skip them.
        #[serde(default)]
        effort: Option<Vec<Option<String>>>,
    },
}

#[derive(Debug, Default, Deserialize)]
struct OpenCodeGoApiProtocol {
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    sdk: Option<OpenCodeGoApiSdk>,
}

#[derive(Debug, Default, Deserialize)]
struct OpenCodeGoApiSdk {
    #[serde(default)]
    aisdk: Option<String>,
    #[serde(default)]
    opencodeai: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ModelsDevCatalog {
    #[serde(rename = "opencode-go", default)]
    opencode_go: Option<ModelsDevProvider>,
}

#[derive(Debug, Deserialize)]
struct ModelsDevProvider {
    npm: String,
    #[serde(default)]
    models: IndexMap<String, ModelsDevModel>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelsDevModel {
    #[serde(default, rename = "type")]
    model_type: Option<String>,
    #[serde(default)]
    canonical_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    provider: Option<ModelsDevModelProvider>,
    #[serde(default)]
    limit: Option<OpenCodeGoLimit>,
    #[serde(default)]
    modalities: Option<OpenCodeGoModalities>,
    #[serde(default)]
    tool_call: Option<bool>,
    #[serde(default)]
    temperature: Option<bool>,
    #[serde(default)]
    structured_output: Option<bool>,
    #[serde(default)]
    reasoning: Option<bool>,
    #[serde(default)]
    reasoning_options: Option<Vec<ModelsDevReasoningOption>>,
}

#[derive(Debug, Clone, Deserialize)]
struct ModelsDevReasoningOption {
    #[serde(default, rename = "type")]
    option_type: Option<String>,
    /// models.dev has used `null` entries in effort lists (a sibling-provider
    /// shape that previously failed the whole catalog parse). Skip them.
    #[serde(default)]
    values: Option<Vec<Option<String>>>,
}

#[derive(Debug, Deserialize)]
struct ModelsDevModelProvider {
    #[serde(default)]
    npm: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::State, http::HeaderMap, routing::get};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[test]
    fn protocol_metadata_maps_all_four_sdks_with_bearer() {
        assert_eq!(
            protocol_for_sdk("@ai-sdk/anthropic"),
            Some((ApiBackend::Messages, AuthScheme::Bearer))
        );
        assert_eq!(
            protocol_for_sdk("@ai-sdk/openai"),
            Some((ApiBackend::Responses, AuthScheme::Bearer))
        );
        assert_eq!(
            protocol_for_sdk("@ai-sdk/openai-compatible"),
            Some((ApiBackend::ChatCompletions, AuthScheme::Bearer))
        );
        assert_eq!(
            protocol_for_sdk("@ai-sdk/google"),
            Some((ApiBackend::GoogleAiStudio, AuthScheme::Bearer))
        );
        assert_eq!(protocol_for_sdk("@ai-sdk/unknown"), None);
    }

    #[test]
    fn url_normalization_and_trusted_host_isolation() {
        assert!(is_trusted_api_base_url(OPENCODE_GO_API_BASE_URL));
        assert!(is_trusted_api_base_url(
            "https://opencode.ai/inference/go/anthropic/v1"
        ));
        assert!(is_trusted_api_base_url("https://opencode.ai/zen/go/v1"));
        assert!(!is_trusted_api_base_url(
            "http://opencode.ai/inference/go/v1"
        ));
        assert!(!is_trusted_api_base_url("https://opencode.ai.evil.test/v1"));
        assert!(!is_trusted_api_base_url("https://api.x.ai/v1"));

        assert_eq!(
            models_inventory_url(OPENCODE_GO_API_BASE_URL),
            "https://opencode.ai/inference/go/v1/models"
        );
        assert_eq!(
            models_inventory_url(OPENCODE_GO_INFERENCE_ROOT),
            "https://opencode.ai/inference/go/v1/models"
        );
        assert_eq!(
            models_inventory_url("https://opencode.ai/inference/go/openai/v1"),
            "https://opencode.ai/inference/go/v1/models"
        );
        assert_eq!(
            models_inventory_url("https://opencode.ai/zen/go/v1"),
            "https://opencode.ai/zen/go/v1/models"
        );

        assert_eq!(
            resolve_protocol_base_url(OPENCODE_GO_API_BASE_URL, ApiBackend::ChatCompletions, None),
            "https://opencode.ai/inference/go/openai/v1"
        );
        assert_eq!(
            resolve_protocol_base_url(OPENCODE_GO_API_BASE_URL, ApiBackend::Responses, None),
            "https://opencode.ai/inference/go/openai/v1"
        );
        assert_eq!(
            resolve_protocol_base_url(OPENCODE_GO_API_BASE_URL, ApiBackend::Messages, None),
            "https://opencode.ai/inference/go/anthropic/v1"
        );
        assert_eq!(
            resolve_protocol_base_url(OPENCODE_GO_API_BASE_URL, ApiBackend::GoogleAiStudio, None),
            "https://opencode.ai/inference/go/google/v1beta"
        );
        // Untrusted third-party wire base_url must be ignored to protect credentials.
        assert_eq!(
            resolve_protocol_base_url(
                OPENCODE_GO_API_BASE_URL,
                ApiBackend::Messages,
                Some("https://evil.example/anthropic/v1"),
            ),
            "https://opencode.ai/inference/go/anthropic/v1"
        );
        // Legacy `/zen/go/v1` upgrades Gemini to `/inference/go/google/v1beta`.
        assert_eq!(
            resolve_protocol_base_url(
                "https://opencode.ai/zen/go/v1",
                ApiBackend::GoogleAiStudio,
                None,
            ),
            "https://opencode.ai/inference/go/google/v1beta"
        );

        let stored = Some("stored-opencode-key".to_owned());
        assert_eq!(
            select_api_key(OPENCODE_GO_API_BASE_URL, None, stored.clone()).as_deref(),
            Some("stored-opencode-key")
        );
        assert_eq!(
            select_api_key("https://untrusted.example/v1", None, stored),
            None
        );
        assert_eq!(
            select_api_key(
                "https://untrusted.example/v1",
                Some("env-key".to_owned()),
                None,
            )
            .as_deref(),
            Some("env-key")
        );
    }

    #[test]
    fn catalog_intersects_availability_and_fails_closed() {
        let client = OpenCodeGoModelsClient::with_urls(OPENCODE_GO_API_BASE_URL, "unused");
        let provider = ModelsDevProvider {
            npm: "@ai-sdk/openai-compatible".to_owned(),
            models: IndexMap::from([
                (
                    "chat-model".to_owned(),
                    ModelsDevModel {
                        name: Some("Chat Model".to_owned()),
                        limit: Some(OpenCodeGoLimit {
                            context: Some(256_000),
                            input: None,
                            output: Some(65_536),
                        }),
                        modalities: Some(OpenCodeGoModalities {
                            input: vec!["text".to_owned()],
                            output: vec!["text".to_owned()],
                        }),
                        ..Default::default()
                    },
                ),
                (
                    "messages-model".to_owned(),
                    ModelsDevModel {
                        name: Some("Messages Model".to_owned()),
                        provider: Some(ModelsDevModelProvider {
                            npm: Some("@ai-sdk/anthropic".to_owned()),
                        }),
                        limit: Some(OpenCodeGoLimit {
                            context: Some(200_000),
                            input: None,
                            output: Some(128_000),
                        }),
                        modalities: Some(OpenCodeGoModalities {
                            input: vec!["text".to_owned(), "image".to_owned()],
                            output: vec!["text".to_owned()],
                        }),
                        temperature: Some(false),
                        ..Default::default()
                    },
                ),
            ]),
        };
        let catalog = client.catalog_from_wire(
            OpenCodeGoModelsResponse {
                data: vec![
                    OpenCodeGoWireModel {
                        id: "chat-model".to_owned(),
                        ..Default::default()
                    },
                    OpenCodeGoWireModel {
                        id: "messages-model".to_owned(),
                        ..Default::default()
                    },
                    OpenCodeGoWireModel {
                        id: "unknown".to_owned(),
                        ..Default::default()
                    },
                ],
            },
            Some(&provider),
            "secret",
        );
        let entries = catalog.entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries["opencode-go:chat-model"].info.api_backend,
            ApiBackend::ChatCompletions
        );
        assert_eq!(
            entries["opencode-go:chat-model"].info.base_url,
            "https://opencode.ai/inference/go/openai/v1"
        );
        assert_eq!(
            entries["opencode-go:chat-model"].info.max_completion_tokens,
            Some(65_536)
        );
        assert_eq!(
            entries["opencode-go:chat-model"].info.accepts_images,
            Some(false)
        );
        assert_eq!(
            entries["opencode-go:messages-model"].info.api_backend,
            ApiBackend::Messages
        );
        assert_eq!(
            entries["opencode-go:messages-model"].info.auth_scheme,
            AuthScheme::Bearer
        );
        assert_eq!(
            entries["opencode-go:messages-model"].info.base_url,
            "https://opencode.ai/inference/go/anthropic/v1"
        );
        assert_eq!(
            entries["opencode-go:messages-model"]
                .info
                .max_completion_tokens,
            Some(128_000)
        );
        assert_eq!(
            entries["opencode-go:messages-model"].info.accepts_images,
            Some(true)
        );
        assert_eq!(
            entries["opencode-go:messages-model"]
                .info
                .supports_temperature,
            Some(false)
        );
        assert_eq!(catalog.warnings().len(), 1);
        assert!(
            !entries["opencode-go:chat-model"]
                .info
                .supports_reasoning_effort
        );
        assert!(
            entries["opencode-go:chat-model"]
                .info
                .reasoning_efforts
                .is_empty()
        );

        let mut cfg = crate::agent::config::Config::default();
        let disabled = crate::agent::models::resolve_model_catalog_with_provider_catalogs(
            &cfg,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&catalog),
        );
        assert!(
            disabled
                .values()
                .all(|entry| entry.info.provider != ModelProvider::OpenCodeGo),
            "OpenCode Go must default to no enabled models",
        );

        cfg.models.opencode_go_enabled_models = vec!["messages-model".to_owned()];
        let enabled = crate::agent::models::resolve_model_catalog_with_provider_catalogs(
            &cfg,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&catalog),
        );
        assert!(enabled.contains_key("opencode-go:messages-model"));
        assert!(!enabled.contains_key("opencode-go:chat-model"));
    }

    #[tokio::test]
    async fn v2_models_endpoint_routes_all_four_protocols_without_models_dev_fetch() {
        #[derive(Clone, Default)]
        struct Capture {
            auth: Arc<Mutex<Option<String>>>,
            user_agent: Arc<Mutex<Option<String>>>,
            models_dev_hits: Arc<AtomicUsize>,
        }

        async fn models(
            State(capture): State<Capture>,
            headers: HeaderMap,
        ) -> Json<serde_json::Value> {
            *capture.auth.lock().expect("auth lock") = headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            *capture.user_agent.lock().expect("ua lock") = headers
                .get("user-agent")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            Json(serde_json::json!({
                "object": "list",
                "data": [
                    {
                        "id": "claude-haiku-5-5",
                        "type": "chat",
                        "canonical_id": "anthropic/claude-haiku-5-5",
                        "name": "Claude Haiku 5.5",
                        "limit": { "context": 1000000, "output": 128000 },
                        "modalities": {
                            "input": ["text", "image/jpeg", "image/png", "application/pdf"],
                            "output": ["text"]
                        },
                        "capabilities": {
                            "tools": { "supported": true },
                            "temperature": false,
                            "reasoning": {
                                "supported": true,
                                "effort": ["low", "medium", "high", "xhigh", "max"]
                            }
                        },
                        "api": {
                            "messages": {
                                "base_url": "https://opencode.ai/inference/go/anthropic/v1",
                                "sdk": { "aisdk": "@ai-sdk/anthropic" }
                            }
                        }
                    },
                    {
                        "id": "qwen3.7-plus",
                        "type": "chat",
                        "canonical_id": "alibaba/qwen3.7-plus",
                        "name": "Qwen 3.7 Plus",
                        "limit": { "context": 262144, "output": 65536 },
                        "modalities": { "input": ["text"], "output": ["text"] },
                        "capabilities": { "tools": { "supported": true } },
                        "api": {
                            "messages": {
                                "base_url": "https://opencode.ai/inference/go/anthropic/v1",
                                "sdk": { "aisdk": "@ai-sdk/anthropic" }
                            }
                        }
                    },
                    {
                        "id": "gpt-6-luna",
                        "type": "chat",
                        "canonical_id": "openai/gpt-6-luna",
                        "name": "GPT-6 Luna",
                        "limit": { "context": 1050000, "output": 128000 },
                        "modalities": { "input": ["text", "image/png"], "output": ["text"] },
                        "capabilities": {
                            "tools": { "supported": true },
                            "reasoning": { "supported": true, "effort": ["low", "medium", "high", "xhigh"] }
                        },
                        "api": {
                            "responses": {
                                "base_url": "https://opencode.ai/inference/go/openai/v1",
                                "sdk": { "aisdk": "@ai-sdk/openai" }
                            }
                        }
                    },
                    {
                        "id": "deepseek-v4.1-flash",
                        "type": "chat",
                        "canonical_id": "deepseek/deepseek-v4.1-flash",
                        "name": "DeepSeek V4.1 Flash",
                        "limit": { "context": 262144, "output": 65536 },
                        "modalities": { "input": ["text"], "output": ["text"] },
                        "capabilities": { "tools": { "supported": true }, "temperature": true },
                        "api": {
                            "chat-completions": {
                                "base_url": "https://opencode.ai/inference/go/openai/v1",
                                "sdk": { "aisdk": "@ai-sdk/openai-compatible" }
                            }
                        }
                    },
                    {
                        "id": "gemini-4-argon",
                        "type": "chat",
                        "canonical_id": "google/gemini-4-argon",
                        "name": "Gemini 4 Argon",
                        "limit": { "context": 1048576, "output": 65536 },
                        "modalities": { "input": ["text", "image/png"], "output": ["text"] },
                        "capabilities": {
                            "tools": { "supported": true },
                            "temperature": false,
                            "reasoning": { "supported": true, "effort": ["low", "medium", "high"] }
                        },
                        "api": {
                            "generate-content": {
                                "base_url": "https://opencode.ai/inference/go/google/v1beta",
                                "sdk": { "aisdk": "@ai-sdk/google" }
                            }
                        }
                    },
                    {
                        "id": "text-embedding-3-small",
                        "type": "embedding",
                        "api": {
                            "embeddings": {
                                "base_url": "https://opencode.ai/inference/go/openai/v1"
                            }
                        }
                    },
                    {
                        "id": "jev-1.14",
                        "type": "decision"
                    },
                    {
                        "id": "no-tools-chat",
                        "type": "chat",
                        "capabilities": { "tools": { "supported": false } },
                        "api": {
                            "chat-completions": {
                                "base_url": "https://opencode.ai/inference/go/openai/v1"
                            }
                        }
                    }
                ]
            }))
        }

        async fn models_dev(State(capture): State<Capture>) -> Json<serde_json::Value> {
            capture.models_dev_hits.fetch_add(1, Ordering::SeqCst);
            Json(serde_json::json!({}))
        }

        let capture = Capture::default();
        let app = Router::new()
            .route("/inference/go/v1/models", get(models))
            .route("/models-dev", get(models_dev))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = OpenCodeGoModelsClient::with_urls(
            format!("http://{address}/inference/go/v1"),
            format!("http://{address}/models-dev"),
        );
        let catalog = client
            .query_with_key("test-go-key")
            .await
            .expect("v2 discovery succeeds");

        assert_eq!(
            capture.auth.lock().expect("auth").as_deref(),
            Some("Bearer test-go-key")
        );
        assert!(
            capture
                .user_agent
                .lock()
                .expect("ua")
                .as_deref()
                .is_some_and(|ua| ua.starts_with("open-grok/")),
            "custom User-Agent must be sent"
        );
        assert_eq!(
            capture.models_dev_hits.load(Ordering::SeqCst),
            0,
            "models.dev must not be fetched when v2 embedded metadata is complete"
        );

        let entries = catalog.entries();
        assert_eq!(entries.len(), 5);
        assert!(!entries.contains_key("opencode-go:text-embedding-3-small"));
        assert!(!entries.contains_key("opencode-go:jev-1.14"));
        assert!(!entries.contains_key("opencode-go:no-tools-chat"));

        let claude = &entries["opencode-go:claude-haiku-5-5"].info;
        assert_eq!(claude.api_backend, ApiBackend::Messages);
        assert_eq!(claude.auth_scheme, AuthScheme::Bearer);
        assert_eq!(
            claude.base_url,
            "https://opencode.ai/inference/go/anthropic/v1"
        );
        assert_eq!(claude.context_window.get(), 1_000_000);
        assert_eq!(claude.max_completion_tokens, Some(128_000));
        assert_eq!(claude.input_modalities, vec!["text", "image", "pdf"]);
        assert_eq!(claude.accepts_images, Some(true));
        assert_eq!(claude.supports_temperature, Some(false));
        assert_eq!(
            claude.wire_capabilities.canonical_model_id.as_deref(),
            Some("anthropic/claude-haiku-5-5")
        );
        assert_eq!(
            claude.wire_capabilities.tool_search,
            Some(ToolSearchCapability::AnthropicMessagesToolSearch)
        );
        assert_eq!(
            effort_values(&claude.reasoning_efforts),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
                ReasoningEffort::Xhigh,
                ReasoningEffort::Max
            ]
        );

        let qwen = &entries["opencode-go:qwen3.7-plus"].info;
        assert_eq!(qwen.api_backend, ApiBackend::Messages);
        assert_eq!(qwen.max_completion_tokens, Some(65_536));
        assert_eq!(qwen.accepts_images, Some(false));
        assert_eq!(
            qwen.wire_capabilities.tool_search,
            Some(ToolSearchCapability::ClientSideOnly),
            "non-Anthropic Messages models must never enable Anthropic tool search"
        );

        let gpt = &entries["opencode-go:gpt-6-luna"].info;
        assert_eq!(gpt.api_backend, ApiBackend::Responses);
        assert_eq!(gpt.base_url, "https://opencode.ai/inference/go/openai/v1");
        assert_eq!(gpt.max_completion_tokens, Some(128_000));
        assert_eq!(
            gpt.wire_capabilities.canonical_model_id.as_deref(),
            Some("openai/gpt-6-luna")
        );

        let deepseek = &entries["opencode-go:deepseek-v4.1-flash"].info;
        assert_eq!(deepseek.api_backend, ApiBackend::ChatCompletions);
        assert_eq!(
            deepseek.base_url,
            "https://opencode.ai/inference/go/openai/v1"
        );
        assert_eq!(deepseek.max_completion_tokens, Some(65_536));
        assert_eq!(deepseek.accepts_images, Some(false));
        assert_eq!(deepseek.supports_temperature, Some(true));

        let gemini = &entries["opencode-go:gemini-4-argon"].info;
        assert_eq!(gemini.api_backend, ApiBackend::GoogleAiStudio);
        assert_eq!(
            gemini.base_url,
            "https://opencode.ai/inference/go/google/v1beta"
        );
        assert_eq!(gemini.max_completion_tokens, Some(65_536));
        assert_eq!(gemini.accepts_images, Some(true));
        assert_eq!(gemini.supports_temperature, Some(false));
        assert_eq!(
            effort_values(&gemini.reasoning_efforts),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High
            ]
        );
    }

    #[tokio::test]
    async fn degraded_id_only_models_falls_back_to_models_dev_across_all_four_protocols() {
        async fn models() -> Json<serde_json::Value> {
            Json(serde_json::json!({
                "object": "list",
                "data": [
                    { "id": "claude-haiku-5-5" },
                    { "id": "gpt-6-luna" },
                    { "id": "gemini-4-argon" },
                    { "id": "glm-5.3" },
                    { "id": "unknown-model" }
                ]
            }))
        }

        async fn models_dev() -> Json<serde_json::Value> {
            Json(serde_json::json!({
                "opencode-go": {
                    "npm": "@ai-sdk/openai-compatible",
                    "models": {
                        "claude-haiku-5-5": {
                            "name": "Claude Haiku 5.5",
                            "provider": { "npm": "@ai-sdk/anthropic" },
                            "limit": { "context": 1000000, "output": 128000 },
                            "modalities": { "input": ["text", "image", "pdf"], "output": ["text"] },
                            "temperature": false
                        },
                        "gpt-6-luna": {
                            "name": "GPT-6 Luna",
                            "provider": { "npm": "@ai-sdk/openai" },
                            "limit": { "context": 1050000, "output": 128000 }
                        },
                        "gemini-4-argon": {
                            "name": "Gemini 4 Argon",
                            "provider": { "npm": "@ai-sdk/google" },
                            "limit": { "context": 1048576, "output": 65536 },
                            "temperature": false
                        },
                        "glm-5.3": {
                            "name": "GLM-5.3",
                            "limit": { "context": 200000, "output": 65536 },
                            "modalities": { "input": ["text"], "output": ["text"] }
                        }
                    }
                }
            }))
        }

        let app = Router::new()
            .route("/inference/go/v1/models", get(models))
            .route("/models-dev", get(models_dev));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = OpenCodeGoModelsClient::with_urls(
            format!("http://{address}/inference/go/v1"),
            format!("http://{address}/models-dev"),
        );
        let catalog = client
            .query_with_key("test-go-key")
            .await
            .expect("degraded fallback succeeds");

        let entries = catalog.entries();
        assert_eq!(entries.len(), 4);
        assert_eq!(catalog.warnings().len(), 1);
        assert_eq!(
            entries["opencode-go:claude-haiku-5-5"].info.api_backend,
            ApiBackend::Messages
        );
        assert_eq!(
            entries["opencode-go:claude-haiku-5-5"].info.base_url,
            format!("http://{address}/inference/go/anthropic/v1")
        );
        assert_eq!(
            entries["opencode-go:gpt-6-luna"].info.api_backend,
            ApiBackend::Responses
        );
        assert_eq!(
            entries["opencode-go:gpt-6-luna"].info.base_url,
            format!("http://{address}/inference/go/openai/v1")
        );
        assert_eq!(
            entries["opencode-go:gemini-4-argon"].info.api_backend,
            ApiBackend::GoogleAiStudio
        );
        assert_eq!(
            entries["opencode-go:gemini-4-argon"].info.base_url,
            format!("http://{address}/inference/go/google/v1beta")
        );
        assert_eq!(
            entries["opencode-go:glm-5.3"].info.api_backend,
            ApiBackend::ChatCompletions
        );
        assert_eq!(
            entries["opencode-go:glm-5.3"].info.max_completion_tokens,
            Some(65_536)
        );
    }

    #[tokio::test]
    async fn usage_endpoint_parses_rolling_weekly_monthly_meters() {
        async fn usage() -> Json<serde_json::Value> {
            Json(serde_json::json!({
                "usage": {
                    "rolling": { "status": "ok", "percent": 30, "resetsAt": "2026-11-21T15:00:00.000Z" },
                    "weekly":  { "status": "rate-limited", "percent": 100, "resetsAt": "2026-11-23T00:00:00.000Z" },
                    "monthly": { "status": "ok", "percent": 50, "resetsAt": "2026-12-01T00:00:00.000Z" }
                }
            }))
        }

        let app = Router::new().route("/inference/go/v1/usage", get(usage));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = OpenCodeGoModelsClient::with_urls(
            format!("http://{address}/inference/go/v1"),
            "unused",
        );
        let response = client
            .query_usage_with_key("test-go-key")
            .await
            .expect("usage parse");
        assert_eq!(
            response.usage.rolling.as_ref().and_then(|w| w.percent),
            Some(30)
        );
        assert_eq!(
            response
                .usage
                .weekly
                .as_ref()
                .and_then(|w| w.status.as_deref()),
            Some("rate-limited")
        );
        assert_eq!(
            response.usage.monthly.as_ref().and_then(|w| w.percent),
            Some(50)
        );
    }

    fn models_dev_model(
        reasoning: Option<bool>,
        reasoning_options: Option<Vec<ModelsDevReasoningOption>>,
    ) -> ModelsDevModel {
        ModelsDevModel {
            reasoning,
            reasoning_options,
            ..Default::default()
        }
    }

    fn effort_option(option_type: &str, values: &[&str]) -> ModelsDevReasoningOption {
        ModelsDevReasoningOption {
            option_type: Some(option_type.to_owned()),
            values: Some(
                values
                    .iter()
                    .map(|value| Some((*value).to_owned()))
                    .collect(),
            ),
        }
    }

    fn effort_values(options: &[ReasoningEffortOption]) -> Vec<ReasoningEffort> {
        options.iter().map(|option| option.value).collect()
    }

    #[test]
    fn reasoning_efforts_parse_effort_values_in_order() {
        let metadata = models_dev_model(
            Some(true),
            Some(vec![effort_option("effort", &["low", "high", "max"])]),
        );
        let efforts = reasoning_efforts_from_metadata(&metadata);
        assert_eq!(
            effort_values(&efforts),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Max
            ]
        );
        assert!(efforts.iter().all(|option| !option.default));
    }

    #[test]
    fn reasoning_efforts_ignore_toggle_and_budget_tokens() {
        let metadata = models_dev_model(
            Some(true),
            Some(vec![
                effort_option("toggle", &[]),
                effort_option("effort", &["low", "medium", "xhigh"]),
                ModelsDevReasoningOption {
                    option_type: Some("budget_tokens".to_owned()),
                    values: None,
                },
            ]),
        );
        let efforts = reasoning_efforts_from_metadata(&metadata);
        assert_eq!(
            effort_values(&efforts),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::Xhigh
            ]
        );
    }

    #[test]
    fn reasoning_efforts_stay_fail_closed_without_effort_list() {
        for metadata in [
            models_dev_model(None, None),
            models_dev_model(Some(true), None),
            models_dev_model(Some(true), Some(vec![])),
            models_dev_model(Some(true), Some(vec![effort_option("toggle", &[])])),
            models_dev_model(
                Some(true),
                Some(vec![ModelsDevReasoningOption {
                    option_type: None,
                    values: Some(vec![Some("high".to_owned())]),
                }]),
            ),
            models_dev_model(Some(false), Some(vec![effort_option("effort", &["high"])])),
        ] {
            assert!(
                reasoning_efforts_from_metadata(&metadata).is_empty(),
                "{metadata:?}"
            );
        }
    }

    #[test]
    fn reasoning_efforts_skip_invalid_tokens_and_dedupe() {
        let metadata = models_dev_model(
            Some(true),
            Some(vec![
                effort_option("effort", &["high", "HIGH", "future", "max"]),
                effort_option("effort", &["max", "low"]),
            ]),
        );
        let efforts = reasoning_efforts_from_metadata(&metadata);
        assert_eq!(
            effort_values(&efforts),
            vec![
                ReasoningEffort::High,
                ReasoningEffort::Max,
                ReasoningEffort::Low
            ]
        );
    }

    #[test]
    fn reasoning_efforts_deserialize_live_models_dev_shape() {
        let metadata: ModelsDevModel = serde_json::from_value(serde_json::json!({
            "id": "glm-5.2",
            "name": "GLM-5.2",
            "reasoning": true,
            "reasoning_options": [{"type": "effort", "values": ["high", "max"]}],
            "limit": {"context": 1000000, "output": 131072}
        }))
        .expect("live models.dev model shape");
        let efforts = reasoning_efforts_from_metadata(&metadata);
        assert_eq!(
            effort_values(&efforts),
            vec![ReasoningEffort::High, ReasoningEffort::Max]
        );

        let toggle_only: ModelsDevModel = serde_json::from_value(serde_json::json!({
            "reasoning": true,
            "reasoning_options": [{"type": "toggle"}, {"type": "budget_tokens", "max": 262144}]
        }))
        .expect("toggle-only models.dev shape");
        assert!(reasoning_efforts_from_metadata(&toggle_only).is_empty());

        let null_tokens: ModelsDevModel = serde_json::from_value(serde_json::json!({
            "reasoning": true,
            "reasoning_options": [{"type": "effort", "values": [null, "low", "medium", "high"]}]
        }))
        .expect("models.dev null effort tokens");
        assert_eq!(
            effort_values(&reasoning_efforts_from_metadata(&null_tokens)),
            vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High
            ]
        );
    }

    #[test]
    fn models_dev_catalog_ignores_sibling_provider_schema_drift() {
        let json = serde_json::json!({
            "sarvam": {
                "npm": "@ai-sdk/openai-compatible",
                "models": {
                    "sarvam-105b": {
                        "reasoning": true,
                        "reasoning_options": [{
                            "type": "effort",
                            "values": [null, "low", "medium", "high"]
                        }]
                    }
                }
            },
            "opencode-go": {
                "npm": "@ai-sdk/openai-compatible",
                "models": {
                    "glm-5.2": {
                        "name": "GLM-5.2",
                        "reasoning": true,
                        "reasoning_options": [{"type": "effort", "values": ["high", "max"]}]
                    }
                }
            }
        });
        let catalog: ModelsDevCatalog =
            serde_json::from_value(json).expect("sibling drift must not fail opencode-go parse");
        let provider = catalog
            .opencode_go
            .expect("opencode-go provider")
            .models
            .shift_remove("glm-5.2")
            .expect("glm-5.2");
        assert_eq!(provider.name.as_deref(), Some("GLM-5.2"));
        assert_eq!(
            effort_values(&reasoning_efforts_from_metadata(&provider)),
            vec![ReasoningEffort::High, ReasoningEffort::Max]
        );
    }

    #[test]
    fn catalog_exposes_models_dev_effort_menu() {
        let client = OpenCodeGoModelsClient::with_urls(OPENCODE_GO_API_BASE_URL, "unused");
        let provider = ModelsDevProvider {
            npm: "@ai-sdk/openai-compatible".to_owned(),
            models: IndexMap::from([(
                "reasoning-model".to_owned(),
                ModelsDevModel {
                    name: Some("Reasoning Model".to_owned()),
                    reasoning: Some(true),
                    reasoning_options: Some(vec![effort_option("effort", &["high", "max"])]),
                    ..Default::default()
                },
            )]),
        };
        let catalog = client.catalog_from_wire(
            OpenCodeGoModelsResponse {
                data: vec![OpenCodeGoWireModel {
                    id: "reasoning-model".to_owned(),
                    ..Default::default()
                }],
            },
            Some(&provider),
            "secret",
        );
        let info = &catalog.entries()["opencode-go:reasoning-model"].info;
        assert!(info.supports_reasoning_effort);
        assert_eq!(
            effort_values(&info.reasoning_efforts),
            vec![ReasoningEffort::High, ReasoningEffort::Max]
        );
        assert_eq!(info.reasoning_effort, None);
    }
}
